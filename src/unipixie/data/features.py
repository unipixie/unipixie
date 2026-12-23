"""Read CLIP voxel grids independently from physics targets."""

from pathlib import Path

import numpy as np
import torch

from unipixie.data.paths import DEFAULT_FEATURE_CHANNELS, DEFAULT_GRID_SIZE, ObjectPaths


def map_feature_grid(path: str | Path) -> torch.Tensor:
    """Expose a channels-first view without copying or expanding the stored values."""
    # Copy-on-write avoids a read-only tensor and never modifies the source.
    features = torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False))
    if features.ndim == 3:
        features = features.unsqueeze(-1)
    return features.movedim(-1, 0)


def load_feature_grid(path: str | Path) -> torch.Tensor:
    """Materialize the public dataset's float32 sample using a tiled CPU transpose."""
    features = map_feature_grid(path)
    return features.flatten(1).contiguous().view_as(features).float()


def encoder_input(features: torch.Tensor, device) -> torch.Tensor:
    """Transfer the original storage before converting the grid to the encoder layout."""
    return features.to(device).to(dtype=torch.float32, memory_format=torch.contiguous_format)


def load_visual_input(files: ObjectPaths) -> tuple[np.ndarray, np.ndarray]:
    """Read the original channels-last CLIP grid and its geometry mask."""
    mask = np.load(files.occupancy_path, allow_pickle=False)
    if mask.shape != DEFAULT_GRID_SIZE or mask.dtype != np.bool_ or not mask.any():
        raise ValueError(f"Expected a nonempty boolean geometry mask of shape {DEFAULT_GRID_SIZE} at {files.occupancy_path}")
    features = np.load(files.feature_path, allow_pickle=False)
    if features.shape != (*mask.shape, DEFAULT_FEATURE_CHANNELS):
        raise ValueError(f"Unexpected CLIP grid shape {features.shape} at {files.feature_path}")
    return features, mask
