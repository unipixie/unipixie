"""Score the final solver fields in the same units used to normalize training targets."""

import torch

from unipixie.data.normalization import (
    normalize_elasticity_channel,
    normalize_mpm_continuous,
    normalize_solver_field,
    normalized_elasticity_endpoints,
)


METRIC_NAMES = (
    "mpm_mse_norm",
    "mpm_log10_youngs_modulus_mse_norm",
    "mpm_log10_density_mse_norm",
    "mpm_poisson_ratio_mse_norm",
    "mpm_material_accuracy",
    "lbs_projection_mse_norm",
    "lbs_elasticity_mse_norm",
    "spring_mse_norm",
)


def prediction_metrics(fields, batch, endpoint, config):
    """Score one object's filtered fields at a fitted endpoint."""
    mask = batch["mask"][0].bool()
    if not mask.any():
        return {}
    side = "lower" if endpoint == 0 else "upper"
    target = batch[f"mpm_{side}"][0, :, mask].T
    grid = fields["mpm_orig"][0, :, mask].T.float()
    normalized = normalize_mpm_continuous(grid[:, :3], config)
    squared_error = (normalized - target[:, :3]).square()
    log_density, log_modulus, poisson = squared_error.mean(dim=0)
    predicted = grid[:, 3:].argmax(dim=1)
    scores = {
        "mpm_mse_norm": squared_error.mean(),
        "mpm_log10_youngs_modulus_mse_norm": log_modulus,
        "mpm_log10_density_mse_norm": log_density,
        "mpm_poisson_ratio_mse_norm": poisson,
        "mpm_material_accuracy": (predicted == target[:, 3:].argmax(dim=1)).float().mean(),
    }

    if "lbs_elasticity_orig" in fields and batch["lbs_valid"].item():
        projection = fields["lbs"].float() - batch[f"lbs_projection_{side}"]
        modulus, ratio = fields["lbs_elasticity_orig"][0, :, mask].float()
        elasticity = torch.stack((
            normalize_elasticity_channel(modulus, config, "youngs_modulus"),
            normalize_elasticity_channel(ratio, config, "poisson_ratio"),
        ), dim=1)
        target = normalized_elasticity_endpoints(batch, config)[0, endpoint]
        scores["lbs_projection_mse_norm"] = projection.square().mean()
        scores["lbs_elasticity_mse_norm"] = (elasticity - target).square().mean()

    if "spring_mass_orig" in fields and batch["spring_mass_valid"].item():
        norm = config.data.normalization.spring_mass
        spring = fields["spring_mass_orig"][0].float()
        stiffness = normalize_solver_field(spring[:-1], norm, "stiffness")
        softness = normalize_solver_field(spring[-1], norm, "softness")
        error = stiffness - batch["stiffness_endpoints"][0, endpoint]
        soft_error = softness - batch[f"softness_{side}_norm"]
        # The uniform stiffness and the scalar softness each describe one property.
        scores["spring_mse_norm"] = (error.square().mean() + soft_error.square().mean()) / 2

    return {key: value.item() for key, value in scores.items()}


def mean_metrics(records):
    """Average only observations that carry the corresponding supervision."""
    means = {}
    for name in METRIC_NAMES:
        values = [row[name] for row in records if name in row]
        if values:
            means[name] = sum(values) / len(values)
    return means
