"""Normalize training targets and restore physical predictions for simulation.

Density and Young's modulus use log10. Spring stiffness is already stored in
log10 units. Poisson's ratio, softness and LBS coefficients stay linear.
"""

import math
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf


def load_normalization(path: Path) -> DictConfig:
    """Check the ranges and population statistics before launching training."""
    norm = OmegaConf.load(path)
    try:
        if norm.enabled is not True or norm.type != "minmax":
            raise ValueError(f"Expected minmax normalization for physical properties in {path}")
        for group, fields in (
            (norm, ("density", "youngs_modulus", "poisson_ratio")),
            (norm.lbs_elasticity, ("youngs_modulus", "poisson_ratio")),
            (norm.spring_mass, ("softness",)),
        ):
            for field in fields:
                low, high = group[f"{field}_min"], group[f"{field}_max"]
                if not (math.isfinite(low) and math.isfinite(high) and low < high):
                    raise ValueError(f"Invalid {field} range in {path}")
        for group, fields in (
            (norm.lbs, ("weight", "bias")),
            (norm.spring_mass, ("stiffness", "softness")),
        ):
            for field in fields:
                mean, std = group[f"{field}_mean"], group[f"{field}_std"]
                if group[f"{field}_norm_type"] != "standardize" or not (
                    math.isfinite(mean) and math.isfinite(std) and std > 0
                ):
                    raise ValueError(f"Invalid {field} statistics in {path}")
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid normalization file {path}: {exc}") from exc
    return norm


def _scale(values, low: float, high: float):
    """Clip a physical range and map it to [-1, 1]."""
    return 2.0 * (values.clip(low, high) - low) / (high - low) - 1.0


def _unscale(values: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return (values.clamp(-1.0, 1.0) + 1.0) * 0.5 * (high - low) + low


def normalize_solver_field(values: torch.Tensor, norm: DictConfig, field: str) -> torch.Tensor:
    """Standardize LBS coefficients, Spring-Gaus log stiffness or softness."""
    return (values - norm[f"{field}_mean"]) / (norm[f"{field}_std"] + 1e-8)


def normalize_mpm_channels(density, youngs, poisson, norm):
    """Normalize density, modulus and ratio for NumPy labels or PyTorch predictions."""
    if isinstance(density, torch.Tensor):
        log_density = torch.log10(density.clamp_min(1e-6))
        log_youngs = torch.log10(youngs.clamp_min(1e-6))
    else:
        log_density = np.log10(np.maximum(density, 1e-6))
        log_youngs = np.log10(np.maximum(youngs, 1e-6))
    return (
        _scale(log_density, norm.density_min, norm.density_max),
        _scale(log_youngs, norm.youngs_modulus_min, norm.youngs_modulus_max),
        _scale(poisson, norm.poisson_ratio_min, norm.poisson_ratio_max),
    )


def normalize_mpm_continuous(x: torch.Tensor, cfg: DictConfig) -> torch.Tensor:
    """Normalize the first three properties of a channel-first grid or channel-last point set."""
    axis = -4 if x.ndim >= 4 else -1
    density, youngs, poisson = x.narrow(axis, 0, 3).unbind(axis)
    channels = normalize_mpm_channels(density, youngs, poisson, cfg.data.normalization)
    return torch.stack(channels, dim=axis)


def normalize_elasticity_channel(
    values: torch.Tensor,
    cfg: DictConfig,
    channel: Literal["youngs_modulus", "poisson_ratio"],
) -> torch.Tensor:
    """Normalize LBS Young's modulus in log10 space or Poisson's ratio in linear space."""
    norm = cfg.data.normalization.lbs_elasticity
    if channel == "youngs_modulus":
        return _scale(torch.log10(values.clamp_min(1e-6)), norm.youngs_modulus_min, norm.youngs_modulus_max)
    if channel == "poisson_ratio":
        return _scale(values, norm.poisson_ratio_min, norm.poisson_ratio_max)
    raise ValueError(f"Unsupported elasticity channel '{channel}'")


def normalized_elasticity_endpoints(fields: dict, cfg: DictConfig) -> torch.Tensor:
    """Return LBS log modulus and ratio in [batch, endpoint, property] order."""
    youngs = torch.stack((fields["lbs_youngs_modulus_lower"], fields["lbs_youngs_modulus_upper"]), dim=1)
    poisson = torch.stack((fields["lbs_poisson_ratio_lower"], fields["lbs_poisson_ratio_upper"]), dim=1)
    log_modulus = normalize_elasticity_channel(youngs.float(), cfg, "youngs_modulus")
    ratio = normalize_elasticity_channel(poisson.float(), cfg, "poisson_ratio")
    return torch.stack((log_modulus, ratio), dim=-1)


def _restore_log10(values: torch.Tensor, low: float, high: float) -> torch.Tensor:
    # Preserve the inverse offset used by the released checkpoint.
    return torch.pow(10.0, _unscale(values, low, high)) - 1e-6


def denormalize_mpm_continuous(x: torch.Tensor, cfg: DictConfig) -> torch.Tensor:
    """Restore density, Young's modulus and Poisson's ratio on a channel-first grid."""
    if x.ndim < 4:
        raise ValueError(f"Expected at least 4D tensor for MPM grid, got shape {tuple(x.shape)}")
    norm = cfg.data.normalization
    density, youngs, poisson = x.narrow(-4, 0, 3).unbind(-4)
    return torch.stack((
        _restore_log10(density, norm.density_min, norm.density_max),
        _restore_log10(youngs, norm.youngs_modulus_min, norm.youngs_modulus_max),
        _unscale(poisson, norm.poisson_ratio_min, norm.poisson_ratio_max),
    ), dim=-4)


def denormalize_elasticity_grid(x: torch.Tensor, cfg: DictConfig) -> torch.Tensor:
    """Restore Young's modulus and Poisson's ratio on a channel-first LBS grid."""
    if x.numel() == 0:
        return x
    if x.ndim < 4:
        raise ValueError(f"Expected at least 4D tensor for elasticity grid, got shape {tuple(x.shape)}")
    norm = cfg.data.normalization.lbs_elasticity
    youngs, poisson = x.narrow(-4, 0, 2).unbind(-4)
    return torch.stack((
        _restore_log10(youngs, norm.youngs_modulus_min, norm.youngs_modulus_max),
        _unscale(poisson, norm.poisson_ratio_min, norm.poisson_ratio_max),
    ), dim=-4)


def denormalize_stiffness_vector(x: torch.Tensor, cfg: DictConfig) -> torch.Tensor:
    """Restore the log10 stiffness expected by Spring-Gaus."""
    norm = cfg.data.normalization.spring_mass
    return x * norm.stiffness_std + norm.stiffness_mean


def denormalize_soft_scalar(x: torch.Tensor, cfg: DictConfig) -> torch.Tensor:
    """Restore softness and clip it to the fitted range."""
    norm = cfg.data.normalization.spring_mass
    return (x * norm.softness_std + norm.softness_mean).clamp(norm.softness_min, norm.softness_max)


def denormalize_lbs_weight(x: torch.Tensor, cfg: DictConfig) -> torch.Tensor:
    """Restore the weights of the final LBS projection."""
    norm = cfg.data.normalization.lbs
    return x * norm.weight_std + norm.weight_mean


def denormalize_lbs_bias(x: torch.Tensor, cfg: DictConfig) -> torch.Tensor:
    """Restore the bias of the final LBS projection."""
    norm = cfg.data.normalization.lbs
    return x * norm.bias_std + norm.bias_mean
