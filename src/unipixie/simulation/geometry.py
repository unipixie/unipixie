"""Geometry and fixed camera for LBS and Spring-Gaus in the unit-diagonal, y-up frame."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

MPM_WALL_PADDING_CELLS = 3
_SH_C0 = 0.28209479177387814
_SH_C1 = 0.4886025119029199
_SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
          -1.0925484305920792, 0.5462742152960396)
_SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
          0.3731763325901154, -0.4570457994644658, 1.445305721320277,
          -0.5900435899266435)


def write_ply(path: Path, columns: dict[str, np.ndarray | float]) -> None:
    """Write float32 columns as a binary little-endian PLY vertex table."""
    names = list(columns)
    count = len(next(iter(columns.values())))
    table = np.empty(count, dtype=[(name, "<f4") for name in names])
    for name in names:
        table[name] = columns[name]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    header += [f"property float {name}" for name in names] + ["end_header", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write("\n".join(header).encode("ascii"))
        table.tofile(handle)


def _eval_sh3(f_dc: np.ndarray, f_rest: np.ndarray, d: np.ndarray) -> np.ndarray:
    x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]
    sh = [f_dc] + [f_rest[:, :, i] for i in range(f_rest.shape[2])]
    out = _SH_C0 * sh[0]
    out = out - _SH_C1 * y * sh[1] + _SH_C1 * z * sh[2] - _SH_C1 * x * sh[3]
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    out = (out + _SH_C2[0] * xy * sh[4] + _SH_C2[1] * yz * sh[5]
           + _SH_C2[2] * (2 * zz - xx - yy) * sh[6] + _SH_C2[3] * xz * sh[7]
           + _SH_C2[4] * (xx - yy) * sh[8])
    out = (out + _SH_C3[0] * y * (3 * xx - yy) * sh[9] + _SH_C3[1] * xy * z * sh[10]
           + _SH_C3[2] * y * (4 * zz - xx - yy) * sh[11]
           + _SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[12]
           + _SH_C3[4] * x * (4 * zz - xx - yy) * sh[13]
           + _SH_C3[5] * z * (xx - yy) * sh[14] + _SH_C3[6] * x * (xx - 3 * yy) * sh[15])
    return out


def _quat_mul(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
    return np.stack([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
                     w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                     w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
                     w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1], axis=1)


@dataclass(frozen=True)
class Camera:
    """OpenCV camera coordinates (x right, y down, z forward) in the solver frame."""

    c2w: np.ndarray  # (4, 4)
    fx: float
    fy: float
    width: int
    height: int

    def blender_c2w(self) -> np.ndarray:
        """c2w in the Blender/NeRF convention (y up, z backward) used by transforms.json."""
        c2w = self.c2w.copy()
        c2w[:3, 1:3] *= -1
        return c2w


def _local_coord(vertical: np.ndarray) -> np.ndarray:
    # PhysGaussian utils/camera_view_utils.generate_local_coord
    vertical = vertical / np.linalg.norm(vertical)
    h1 = np.array([1.0, 1.0, 1.0])
    if abs(h1 @ vertical) < 0.01:
        h1 = np.array([0.72, 0.37, -0.67])
    h1 = h1 - (h1 @ vertical) * vertical
    h1 /= np.linalg.norm(h1)
    return np.column_stack((h1, np.cross(h1, vertical), vertical))


def _look_rotation(forward: np.ndarray, down: np.ndarray) -> np.ndarray:
    # PhysGaussian utils/camera_view_utils.generate_camera_rotation_matrix
    forward = forward / np.linalg.norm(forward)
    y = down - (down @ forward) * forward
    y /= np.linalg.norm(y)
    return np.column_stack((np.cross(y, forward), y, forward))


# glTF/Vid2Sim axes (+y up) from Blender world axes (+z up), as Blender's glTF exporter maps them.
Y_UP_FROM_WORLD = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


@dataclass(frozen=True)
class Scene:
    xyz: np.ndarray
    rgb: np.ndarray
    opacity: np.ndarray
    log_scale: np.ndarray
    rotation: np.ndarray
    camera: Camera
    mesh_bounds: np.ndarray
    mpm_unit: float
    gravity: np.ndarray
    floor: float
    drag: float
    frame_dt: float
    frames: int

    def write_gaussians(self, path: Path) -> None:
        """Write the fixed-view color and preserve each splat's three scales and rotation."""
        count = len(self.xyz)
        columns = {name: self.xyz[:, i] for i, name in enumerate("xyz")}
        columns.update({f"n{axis}": np.zeros(count) for axis in "xyz"})
        dc = (self.rgb - 0.5) / _SH_C0
        columns.update({f"f_dc_{i}": dc[:, i] for i in range(3)})
        columns.update({f"f_rest_{i}": 0.0 for i in range(45)})
        columns["opacity"] = self.opacity
        columns.update({f"scale_{i}": self.log_scale[:, i] for i in range(3)})
        columns.update({f"rot_{i}": self.rotation[:, i] for i in range(4)})
        write_ply(path, columns)


def _camera(config, center, scale, bottom_shift, width):
    """Follow PhysGaussian's view center offset in MPM space."""
    target = np.asarray(config["mpm_space_viewpoint_center"]) - [0.0, 0.0, bottom_shift]
    focus = (target - 1.0) / scale + center
    vertical = target + config["mpm_space_vertical_upward_axis"]
    basis = _local_coord((vertical - 1.0) / scale + center - focus)
    a = math.radians(config["init_azimuthm"])
    e = math.radians(config["init_elevation"])
    radius = config["mpm_space_camera_radius"] / scale
    direction = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
    eye = focus + basis @ (direction * radius)
    focal = width / (2 * math.tan(math.radians(config["camera_fov_degrees"]) / 2))
    return eye, _look_rotation(focus - eye, -basis[:, 2]), focal


def load_scene(object_dir: Path, config_path: Path) -> Scene:
    import trimesh
    from plyfile import PlyData

    config = json.loads(config_path.read_text())
    if any(config["rotation_degree"]) or config["default_camera_index"] != -1 or config["move_camera"]:
        raise ValueError("The paired solvers require a fixed camera and an unrotated MPM frame")
    source = object_dir / "reconstructions/gaussian_splatting"
    vertices = PlyData.read(str(source / "point_cloud/iteration_10000/point_cloud.ply"))["vertex"].data
    xyz = np.stack([vertices[name] for name in "xyz"], axis=1)
    low, high = np.asarray(config["sim_area"]).reshape(3, 2).T
    mask = (1 / (1 + np.exp(-vertices["opacity"]))) > config["opacity_threshold"]
    mask &= ((xyz > low) & (xyz < high)).all(axis=1)
    if not mask.any():
        raise ValueError("No Gaussian centers in the simulation area")
    vertices, xyz = vertices[mask], xyz[mask]
    low, high = xyz.min(0).astype(float), xyz.max(0).astype(float)
    center = (low + high) / 2
    extent = high - low
    if not np.isfinite(extent).all() or extent.max() <= 0:
        raise ValueError("Expected a nondegenerate Gaussian reconstruction")
    scale = 1 / float(extent.max())
    bottom_shift = config["mpm_space_bottom_z"] - (1 - 0.5 * extent[2] / extent.max())
    view = json.loads((source / "cameras.json").read_text())[0]
    width, height = int(view["width"]), int(view["height"])
    eye, rotation, focal = _camera(config, center, scale, bottom_shift, width)

    # Blender's glTF export gives the posed mesh in the same y-up axes as Vid2Sim.
    mesh = trimesh.load(object_dir / "observations/blender/normalized_scene.glb", force="mesh")
    low, high = mesh.bounds
    diagonal = float(np.linalg.norm(high - low))
    if not math.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Expected a nondegenerate normalized mesh")
    translation = -(low + high) / 2 / diagonal
    bounds = (np.stack([low, high]) - (low + high) / 2) / diagonal
    unit = 1 / (diagonal * scale)
    ground = MPM_WALL_PADDING_CELLS * config.get("grid_lim", 2.0) / config.get("n_grid", 50)
    floor = ((ground - (1 + bottom_shift)) / scale + center[2]) / diagonal + translation[1]
    gravity = np.asarray(config["g"]) @ Y_UP_FROM_WORLD.T * unit
    drag = -math.log(min(1.0, config["grid_v_damping_scale"])) / config["substep_dt"]
    pose = np.eye(4)
    pose[:3, :3] = Y_UP_FROM_WORLD @ rotation
    pose[:3, 3] = (1 / diagonal) * Y_UP_FROM_WORLD @ eye + translation

    def columns(prefix, n):
        return np.stack([vertices[f"{prefix}_{i}"] for i in range(n)], axis=1)

    direction = xyz - eye
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    rest = columns("f_rest", 45).reshape(len(xyz), 3, 15)
    rgb = np.maximum(_eval_sh3(columns("f_dc", 3), rest, direction) + 0.5, 0.0)
    quat = columns("rot", 4)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    quarter_turn = np.array([math.sqrt(2) / 2, -math.sqrt(2) / 2, 0.0, 0.0])
    return Scene(
        xyz=(1 / diagonal) * xyz @ Y_UP_FROM_WORLD.T + translation,
        rgb=rgb, opacity=vertices["opacity"], log_scale=columns("scale", 3) + math.log(1 / diagonal),
        rotation=_quat_mul(quarter_turn, quat), camera=Camera(pose, focal, focal, width, height),
        mesh_bounds=bounds, mpm_unit=unit, gravity=gravity, floor=float(floor), drag=drag,
        frame_dt=float(config["frame_dt"]), frames=int(config["frame_num"]),
    )
