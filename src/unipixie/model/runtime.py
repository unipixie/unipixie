"""Shared runtime helpers for UniPixie main-model training and inference."""

from __future__ import annotations

import random
from typing import Any, Mapping

import numpy as np
import torch

from unipixie.data.features import encoder_input


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for each training process."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


def create_coordinates_grid(D: int, H: int, W: int, device: torch.device) -> torch.Tensor:
    """Create decoder query coordinates in normalized ``[-1, 1]`` grid space.

    The returned order is ``(z, y, x)`` flattened from a ``D x H x W`` meshgrid.
    This order is part of the main-model sampler contract.
    """
    grid_z, grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, D, device=device),
        torch.linspace(-1, 1, H, device=device),
        torch.linspace(-1, 1, W, device=device),
        indexing="ij",
    )
    grid = torch.stack([grid_z, grid_y, grid_x], dim=-1)
    return grid.reshape(-1, 3)


def move_tensor_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict:
    """Keep metadata on the host while transferring the batch tensors."""
    inputs = dict(batch)
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            inputs[key] = encoder_input(value, device) if key == "feat" else value.to(device)
    return inputs


__all__ = [
    "create_coordinates_grid",
    "move_tensor_batch_to_device",
    "seed_everything",
]
