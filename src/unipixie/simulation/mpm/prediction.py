"""Render predicted voxel materials on the object's Gaussian reconstruction."""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from unipixie import CONFIG_DIR

from .materials import write_material_point_cloud

SCENES = CONFIG_DIR / "simulation"
PATCH_SHA256 = "ae44949cdd3cf0380039e95a459e4fddc36d2eae56ceca80fece6eb4a2a47b28"
SETUP = "python tools/setup_physgaussian.py --build"
SNOW_DENSITY_LIMIT = 1000.0
FIELDS = ("mpm_density", "mpm_youngs_modulus", "mpm_poisson_ratio", "mpm_material_id")
MAX_COURANT = 0.75
SAND_MAX_COURANT = 0.45


def _geometry(features: Path) -> tuple[np.ndarray, np.ndarray]:
    """Recover the occupied voxel positions in the same order as NumPy mask indexing."""
    mask = np.load(features / "mask.npy", allow_pickle=False)
    with np.load(features / "grid.npz", allow_pickle=False) as grid:
        lower, upper = (grid[key].astype(np.float32) for key in ("min_bounds", "max_bounds"))
        shape = tuple(grid["grid_shape"])
    if mask.dtype != np.bool_ or mask.shape != shape or mask.ndim != 3 or not mask.any():
        raise ValueError(f"Expected a nonempty boolean mask matching the voxel grid in {features}")
    if (lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all()
            or np.any(upper < lower)):
        raise ValueError(f"Invalid voxel bounds in {features}")
    xyz = [
        np.linspace(lo, hi, size, dtype=np.float32)[indices]
        for lo, hi, size, indices in zip(lower, upper, mask.shape, mask.nonzero())
    ]
    return mask, np.column_stack(xyz)


def _material_points(path: Path, mask: np.ndarray, xyz: np.ndarray, destination: Path):
    """Ignore untrained voxels and predicted background. No part annotations are needed."""
    with np.load(path, allow_pickle=False) as data:
        fields = []
        for name in FIELDS:
            grid = data[name]
            if grid.shape != mask.shape or grid.dtype.kind not in "fiu":
                raise ValueError(f"Expected a numeric {name} grid of shape {mask.shape} in {path}")
            fields.append(grid[mask])
    ids = fields.pop()
    if not np.isin(ids, np.arange(8)).all():
        raise ValueError(f"Expected integer MPM material IDs from 0 to 7 in {path}")
    keep = ids != 7
    material = ids[keep].astype(np.int32)
    density, young, nu = (field[keep].astype(np.float32) for field in fields)
    if not len(material):
        raise ValueError(f"No predicted material inside the voxel mask in {path}")
    if (not np.isfinite([density, young, nu]).all() or np.any(density <= 0)
            or np.any(young <= 0) or np.any((nu <= -1) | (nu >= 0.5))):
        raise ValueError(f"Expected finite positive density and E, and -1 < nu < 0.5 in {path}")
    write_material_point_cloud(destination, xyz[keep], density, young, nu, material)
    return density, young, nu, material


def _keep_per_time(payload: dict, class_substep_dt: float) -> None:
    """Rescale what the solver applies once per substep after ``substep_dt`` was changed.

    A particle impulse adds force / mass * substep_dt for ``num_dt`` substeps and the grid
    velocity is multiplied by ``grid_v_damping_scale`` every substep, so with a smaller step
    and these left alone the object would be pushed less and damped more than its class.
    """
    ratio = class_substep_dt / payload["substep_dt"]
    for condition in payload.get("boundary_conditions", ()):
        if condition.get("type") == "particle_impulse":
            steps = condition.get("num_dt", 1) * ratio
            if round(steps) < 1 or abs(steps - round(steps)) > 1e-6 * steps:
                raise ValueError(
                    f"substep_dt {payload['substep_dt']} does not divide the impulse duration of the class config"
                )
            condition["num_dt"] = round(steps)
    damping = payload.get("grid_v_damping_scale")
    if damping is not None and damping < 1.0:
        payload["grid_v_damping_scale"] = damping ** (1.0 / ratio)


def _prediction_scene(path: Path, density, young, nu, material) -> dict:
    """Choose yield stress and an integer number of stable substeps for this prediction."""
    scene = json.loads(path.read_text(encoding="utf-8"))
    if "yield_stress_per_E" in scene:
        ratio = scene.pop("yield_stress_per_E")
        # The solver accepts one yield stress. Only metal, viscoplastic material and mud yield.
        yields = np.isin(material, (1, 3)) | ((material == 5) & (density >= SNOW_DENSITY_LIMIT))
        if yields.any():
            scene["yield_stress"] = float(ratio * np.median(young[yields]))

    density, young, nu = (field.astype(np.float64) for field in (density, young, nu))
    speed = np.sqrt(young * (1 - nu) / ((1 + nu) * (1 - 2 * nu)) / density).max()
    dx = scene.get("grid_lim", 2.0) / scene.get("n_grid", 50)
    dt, frame = scene["substep_dt"], scene["frame_dt"]
    # The sand scene can include fast, non-granular predictions. Bound the
    # initial wave speed without relabeling particles or changing the camera.
    sand = scene.get("material") == "sand"
    limit = SAND_MAX_COURANT if sand else MAX_COURANT
    split = max(1, math.ceil(speed * dt / dx / limit))
    if split > 1 or sand:
        # PhysGaussian truncates frame_dt / substep_dt to an integer.
        steps = round(frame / dt) * split
        substep = frame / steps
        if int(frame / substep) < steps:
            substep = math.nextafter(substep, 0.0)
        scene["substep_dt"] = substep
        _keep_per_time(scene, dt)
    return scene


def _checkout() -> Path:
    root = Path(os.environ.get("UNIPIXIE_PHYSGAUSSIAN_ROOT", "third_party/PhysGaussian")).expanduser().resolve()
    hint = f"Run {SETUP} or set UNIPIXIE_PHYSGAUSSIAN_ROOT to a prepared checkout."
    marker = root / ".unipixie-compat.json"
    if not marker.is_file() or not (root / "gs_simulation.py").is_file():
        raise FileNotFoundError(f"Missing PhysGaussian at {root}. {hint}")
    try:
        metadata = json.loads(marker.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read {marker}. {hint}") from exc
    if not isinstance(metadata, dict) or metadata.get("compatibility_patch_sha256") != PATCH_SHA256:
        raise RuntimeError(f"Incompatible PhysGaussian patch at {root}. {hint}")
    return root


def _render(root: Path, model: Path, ply: Path, scene: dict, video: Path) -> None:
    """Run the solver in its own process and stream ordered frames to the encoder."""
    import imageio.v2 as imageio

    output = ply.with_suffix("")
    config = ply.with_suffix(".json")
    config.write_text(json.dumps(scene, allow_nan=False))
    command = [
        "xvfb-run", "-a", sys.executable, "gs_simulation.py",
        "--model_path", str(model), "--iteration", "10000",
        "--point_cloud_path", str(ply), "--output_path", str(output),
        "--config", str(config), "--render_img",
    ]
    gaussian = root / "gaussian-splatting"
    paths = [gaussian, gaussian / "submodules/diff-gaussian-rasterization", gaussian / "submodules/simple-knn"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONDONTWRITEBYTECODE="1")
    with ply.with_suffix(".log").open("w+b") as log:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=3600)
        except subprocess.TimeoutExpired as exc:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise RuntimeError(f"PhysGaussian timed out for {ply.stem}") from exc
        if code:
            log.seek(max(0, log.tell() - 1500))
            detail = log.read().decode(errors="replace")
            raise RuntimeError(f"PhysGaussian failed for {ply.stem}. Check dependencies and run {SETUP}.\n{detail}")

    frames = sorted((output / "frames").glob("*.png"))
    if not frames or [p.name for p in frames] != [f"{i:05d}.png" for i in range(scene["frame_num"])]:
        raise RuntimeError(f"Expected {scene['frame_num']} consecutive frames for {ply.stem}, got {len(frames)}")
    with imageio.get_writer(video, fps=round(1 / scene["frame_dt"])) as writer:
        for frame in frames:
            writer.append_data(imageio.imread(frame))
    if not video.is_file() or video.stat().st_size <= 32:
        raise RuntimeError(f"Failed to encode {video.name}. Check imageio and FFmpeg.")


def simulate(object_dir: Path, obj_class: str, predictions: Path, output: Path, settings) -> None:
    """Render all requested settings and publish the videos together on success."""
    scene = SCENES / f"custom_{obj_class}_config.json"
    if not obj_class.isidentifier() or not scene.is_file():
        raise ValueError(f"No MPM scene for object class {obj_class!r}")
    root = _checkout()
    if not shutil.which("xvfb-run"):
        raise RuntimeError("Install Xvfb and xauth so xvfb-run can start the PhysGaussian renderer.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Expected an empty MPM output directory: {output}")

    model = object_dir.resolve() / "reconstructions/gaussian_splatting"
    mask, xyz = _geometry(object_dir / "features")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mpm-") as directory:
        work = Path(directory).resolve()
        videos = work / "videos"
        videos.mkdir()
        for endpoint, _ in settings:
            ply = work / f"{endpoint}.ply"
            points = _material_points(predictions / f"{endpoint}.npz", mask, xyz, ply)
            _render(root, model, ply, _prediction_scene(scene, *points), videos / f"{endpoint}.mp4")
        videos.replace(output)
