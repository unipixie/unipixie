"""Read physical targets in their original units, before normalization."""

from pathlib import Path

import numpy as np

from .paths import DEFAULT_GRID_SIZE, DEFAULT_MPM_RANGE_CHANNELS


def load_mpm(path: Path) -> np.ndarray:
    ranges = np.load(path, allow_pickle=False)
    if ranges.shape != (*DEFAULT_GRID_SIZE, DEFAULT_MPM_RANGE_CHANNELS) or not np.isfinite(ranges).all():
        raise ValueError(f"Invalid MPM grid at {path}")
    return ranges.astype(np.float32, copy=False)


def load_lbs(path: Path) -> tuple[np.ndarray, ...]:
    with np.load(path, allow_pickle=False) as data:
        return (
            _field(data, "weight", (2, 10, 64), path),
            _field(data, "bias", (2, 10), path),
            _field(data, "youngs_modulus", (2,), path),
            _field(data, "poisson_ratio", (2,), path),
        )


def load_spring(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return _field(data, "log10_stiffness", (2, 2048), path), _field(data, "softness", (2,), path)


def _field(data, name, shape, path):
    values = data[name].astype(np.float32, copy=False)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite {name} of shape {shape} at {path}")
    return values
