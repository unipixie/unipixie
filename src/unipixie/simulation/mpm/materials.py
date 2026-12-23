"""Binary PLY exchange between predicted materials and PhysGaussian."""

from pathlib import Path

import numpy as np

_COLORS = np.array([
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194),
], dtype=np.uint8)

_VERTEX = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("alpha", "u1"),
    ("part_label", "<i4"), ("density", "<f4"), ("E", "<f4"), ("nu", "<f4"),
    ("material_id", "<i4"),
])


def _header(count: int) -> bytes:
    kinds = {"f": "float", "i": "int", "u": "uchar"}
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    lines.extend(f"property {kinds[_VERTEX[name].kind]} {name}" for name in _VERTEX.names)
    return "\n".join([*lines, "end_header", ""]).encode("ascii")


def write_material_point_cloud(path: Path, xyz, density, young, nu, material) -> None:
    """Write one vertex per occupied voxel with a predicted material."""
    points = np.empty(len(xyz), dtype=_VERTEX)
    points["x"], points["y"], points["z"] = xyz.T
    points["red"], points["green"], points["blue"] = _COLORS[material].T
    points["alpha"] = 255
    points["part_label"] = points["material_id"] = material
    points["density"], points["E"], points["nu"] = density, young, nu
    with path.open("wb") as stream:
        stream.write(_header(len(points)))
        points.tofile(stream)


def read_material_point_cloud(path: str | Path) -> np.ndarray:
    """Read the fixed binary PLY layout written by this adapter."""
    path = Path(path)
    with path.open("rb") as stream:
        stream.readline()
        stream.readline()
        count = int(stream.readline().removeprefix(b"element vertex "))
        header = _header(count)
        stream.seek(0)
        if count <= 0 or stream.read(len(header)) != header:
            raise ValueError(f"Invalid material PLY header in {path}")
        if path.stat().st_size != len(header) + count * _VERTEX.itemsize:
            raise ValueError(f"Invalid material PLY size in {path}")
        return np.fromfile(stream, dtype=_VERTEX, count=count)
