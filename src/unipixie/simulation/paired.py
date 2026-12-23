"""Render saved physical fields in the solver's own CUDA environment."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOLVERS = {
    "lbs": ("Vid2Sim", "UNIPIXIE_VID2SIM_ROOT", "config/objaverse.yaml"),
    "spring": ("Spring-Gaus", "UNIPIXIE_SPRING_ROOT", "config/mpm_synthetic/default.yaml"),
}


def _ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        executable = shutil.which("ffmpeg")
        if not executable:
            raise RuntimeError("Install ffmpeg on PATH or install imageio-ffmpeg for video encoding") from exc
        return executable


def simulate(solver: str, object_dir: Path, obj_class: str, predictions: Path, output: Path, settings) -> None:
    """Render one video per material setting from physical predictions and unlabeled geometry."""
    from unipixie import CONFIG_DIR
    from unipixie.data.paths import PAIRED_CLASSES

    if solver not in SOLVERS or obj_class not in PAIRED_CLASSES:
        raise ValueError(f"Unsupported paired simulation for {obj_class} with {solver}")
    name, variable, config = SOLVERS[solver]
    root = Path(os.environ.get(variable, Path("third_party") / name))
    root = root.expanduser().resolve()
    if not (root / config).is_file():
        raise RuntimeError(f"Missing {name} at {root}. Run python tools/setup_solvers.py {solver} "
                           f"or set {variable} to the installed checkout")
    python_var = f"UNIPIXIE_{solver.upper()}_PYTHON"
    python = shutil.which(os.path.expanduser(os.environ.get(python_var, sys.executable)))
    if not python:
        raise RuntimeError(f"Set {python_var} to the Python executable in your {name} environment")
    scene = CONFIG_DIR / "simulation" / f"custom_{obj_class}_config.json"
    command = [os.path.abspath(python), str(Path(__file__).resolve()), solver, str(object_dir.resolve()),
               obj_class, str(scene), str(predictions.resolve()), str(root), _ffmpeg(), json.dumps(settings)]
    modules = [str(root)]
    if solver == "lbs":
        template = Path(os.environ.get("UNIPIXIE_LBS_TEMPLATE", root / "checkpoints/ckpt_lbs_template.pth"))
        if not template.expanduser().is_file():
            raise RuntimeError("Set UNIPIXIE_LBS_TEMPLATE to Vid2Sim's ckpt_lbs_template.pth")
        command.append(str(template.expanduser().resolve()))
        modules.append(str(root / "gs"))

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Expected an empty {name} output directory at {output}")
    # Exclude the calling interpreter's packages, especially its CUDA rasterizer.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(modules), PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{solver}-") as work:
        videos = Path(work) / "videos"
        videos.mkdir()
        try:
            result = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True)
        except OSError as exc:
            raise RuntimeError(f"Cannot start {name} using {python_var}={python}") from exc
        if result.returncode:
            detail = (result.stderr or result.stdout)[-1500:]
            raise RuntimeError(f"{name} failed. Check {python_var}={python} and the {name} "
                               f"CUDA extensions.\n{detail}")
        for endpoint, _ in settings:
            filename = f"{endpoint}.mp4"
            (Path(work) / filename).rename(videos / filename)
        videos.replace(output)


def _worker(solver, directory, obj_class, config, predictions, root, ffmpeg, settings, template=None):
    # Executed by filename to import only these sibling modules in the isolated interpreter.
    import numpy as np
    import torch
    from geometry import load_scene

    if not torch.cuda.is_available():
        raise RuntimeError(f"{solver} requires CUDA in the solver environment")
    scene = load_scene(Path(directory), Path(config))
    if solver == "lbs":
        from lbs import render_pair

        frames = render_pair(scene, Path(directory), Path(root), Path(template), Path(predictions), json.loads(settings))
    else:
        from spring import render_pair

        frames = render_pair(scene, obj_class, Path(root), Path(predictions), json.loads(settings))

    for endpoint, rgb in frames:
        if rgb.shape != (scene.frames, scene.camera.height, scene.camera.width, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Invalid {endpoint} frames from {solver}")
        subprocess.run([
            ffmpeg, "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{scene.camera.width}x{scene.camera.height}", "-r", str(round(1 / scene.frame_dt)),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "2",
            "-crf", "16", "-preset", "fast", "-movflags", "+faststart", f"{endpoint}.mp4",
        ], input=rgb.tobytes(), check=True)


if __name__ == "__main__":
    _worker(*sys.argv[1:])
