"""Training objectives for the visual encoder and physical material decoders."""

from typing import Dict, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn

from unipixie.data.normalization import normalized_elasticity_endpoints
from unipixie.model.layers import encode_material_alpha


def encode_with_regularization(encoder: nn.Module, feat_grid: torch.Tensor, config: DictConfig):
    """Penalize the token mean and its sensitivity to noise only when trainable."""
    tokens, spatial = encoder(feat_grid)
    if not tokens.requires_grad:
        return tokens, spatial, None, None
    mean = tokens.mean(dim=1)
    noise = torch.randn_like(feat_grid) * config.losses.consistency_noise_level
    noisy_tokens, _ = encoder(feat_grid + noise)
    consistency = F.mse_loss(mean, noisy_tokens.mean(dim=1))
    prior = F.mse_loss(mean, torch.zeros_like(mean))
    return tokens, spatial, consistency, prior


def _sample_t(shape: tuple, config: DictConfig, device: torch.device) -> torch.Tensor:
    schedule = getattr(config.optim, "t_schedule", None)
    if schedule is None or schedule.name == "uniform":
        return torch.rand(shape, device=device)
    if schedule.name == "logitNormal":
        normal = torch.randn(shape, device=device)
        return torch.sigmoid(normal * schedule.args.std + schedule.args.mean)
    raise ValueError(f"Unknown t_schedule: {schedule.name}")


def _flow_sample(target, config, sigma_min, device):
    """Draw a Gaussian start and one time per object for a grid or vector."""
    noise = torch.randn_like(target)
    time = _sample_t((len(target),), config, device)
    weight = time.view((len(target),) + (1,) * (target.ndim - 1))
    state = (1 - weight) * target + (sigma_min + (1 - sigma_min) * weight) * noise
    velocity = (1 - sigma_min) * noise - target
    return state, time, velocity


def compute_grid_head_flow_loss(
    decoder: nn.Module,
    head_name: str,
    latent_emb: torch.Tensor,
    x1: torch.Tensor,
    coords: torch.Tensor,
    fg_mask: Optional[torch.Tensor],
    config: DictConfig,
    sigma_min: float,
    device: torch.device,
    encoder_features: Optional[torch.Tensor] = None,
    style_z: Optional[torch.Tensor] = None,
    style_drop_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the velocity error over sampled points or a masked dense grid."""
    state, time, velocity = _flow_sample(x1, config, sigma_min, device)
    time = time[:, None].expand(-1, x1.size(1))
    inputs = dict(
        head=head_name, x_t=state, coords=coords, t=time, latent_emb=latent_emb,
        style_z=style_z, style_drop_mask=style_drop_mask,
    )
    if getattr(config.decoders.main, "use_skip_connection", False):
        inputs["encoder_features"] = encoder_features
    prediction = decoder(**inputs)

    if fg_mask is None:
        return F.mse_loss(prediction, velocity)
    errors = F.mse_loss(prediction, velocity, reduction="none")
    count = fg_mask.sum() * prediction.shape[-1]
    return (errors * fg_mask).sum() / (count + 1e-8)


def mpm_flow_loss(decoder, continuous, material, *, config, **inputs):
    """Use independent flow draws for the continuous and categorical MPM channels."""
    cont = compute_grid_head_flow_loss(
        decoder=decoder, head_name="mpm_cont", x1=continuous, config=config, **inputs,
    )
    cat = compute_grid_head_flow_loss(
        decoder=decoder, head_name="mpm_cat", x1=material, config=config, **inputs,
    )
    total = config.losses.continuous_weight * cont + config.losses.categorical_weight * cat
    return total, cont, cat


def check_joint_config(cfg):
    """Validate the heads and material conditioning required by joint training."""
    if not (cfg.enable_mpm and cfg.enable_lbs and cfg.enable_lbs_elasticity and cfg.enable_spring_mass
            and cfg.decoders.main.style.enable and cfg.data.normalization.enabled
            and cfg.decoders.lbs_elasticity.use_separate_decoder):
        raise ValueError("Joint training requires all solver heads, normalization and style conditioning")
    if cfg.data.points_per_sample <= 0 or cfg.optim.lbs_elasticity_points <= 0:
        raise ValueError("Joint training requires sampled foreground points")


def _global_counts(masks):
    counts = torch.stack([m.sum() for m in masks])
    world_size = 1
    if dist.is_initialized():
        dist.all_reduce(counts)
        world_size = dist.get_world_size()
    # DDP averages the gradients across ranks. Divide each sum by the
    # mean valid count per rank so each labeled object has equal weight.
    return [n / world_size for n in counts.tolist()]


def joint_solver_losses(models, batch, tokens, spatial, coords, cfg):
    """Skip a decoder only when all ranks lack its labels.

    A locally empty mask still gives a differentiable zero on that rank.
    A globally unused decoder gets no gradients, so AdamW skips both its
    moment update and its weight decay after zero_grad(set_to_none=True).
    """
    lbs_valid = batch["lbs_valid"].reshape(-1).bool()
    spring_valid = batch["spring_mass_valid"].reshape(-1).bool()
    n_lbs, n_spring = _global_counts((lbs_valid, spring_valid))
    projection = elasticity = stiffness = softness = tokens.new_zeros((), dtype=torch.float32)
    if not (n_lbs or n_spring):
        return (projection, elasticity, stiffness, softness), n_lbs, n_spring

    alpha = batch["alpha"]
    style = encode_material_alpha(alpha, cfg.decoders.main.style.style_dim)
    if n_lbs:
        # The projection describes geometry and gives both fitted layers equal weight.
        projection_pred = models["lbs_head"](tokens.mean(dim=1)).float()
        layers = torch.stack((batch["lbs_projection_lower"], batch["lbs_projection_upper"]), dim=1)
        error = projection_pred[lbs_valid, None] - layers[lbs_valid]
        projection = error.square().mean((1, 2)).sum() / n_lbs

        points = coords[:, :cfg.optim.lbs_elasticity_points]
        lower, upper = normalized_elasticity_endpoints(batch, cfg).unbind(dim=1)
        target = torch.lerp(lower, upper, alpha[:, None])
        target = target[:, None].expand(-1, points.size(1), -1)
        state, time, velocity = _flow_sample(target, cfg, cfg.sigma_min, tokens.device)
        prediction = models["lbs_elasticity_decoder"](
            head="lbs_elasticity", x_t=state, coords=points, t=time[:, None].expand(-1, points.size(1)),
            latent_emb=tokens, encoder_features=spatial, style_z=style,
        )
        error = prediction.float()[lbs_valid] - velocity[lbs_valid]
        elasticity = error.square().mean((1, 2)).sum() / n_lbs

    if n_spring:
        lower, upper = batch["stiffness_endpoints"].unbind(dim=1)
        log_k = torch.lerp(lower, upper, alpha[:, None])
        soft = torch.lerp(batch["softness_lower_norm"].float(), batch["softness_upper_norm"].float(), alpha)
        target = torch.cat((log_k, soft[:, None]), dim=1)
        state, time, velocity = _flow_sample(target, cfg, cfg.sigma_min, tokens.device)
        prediction = models["spring_mass_decoder"](state, time, tokens, style_z=style)
        error = prediction.float()[spring_valid] - velocity[spring_valid]
        # Every spring has its own noise and velocity, even for a uniform stiffness target.
        stiffness = error[:, :-1].square().mean(dim=1).sum() / n_spring
        softness = error[:, -1].square().sum() / n_spring

    return (projection, elasticity, stiffness, softness), n_lbs, n_spring


def add_solver_losses(total, terms, decoders):
    """Combine the paired objectives with the MPM loss."""
    projection, elasticity, stiffness, softness = terms
    return (
        total + decoders.lbs.loss_weight * projection + decoders.lbs_elasticity.loss_weight * elasticity
        + decoders.spring_mass.stiffness_loss_weight * stiffness
        + decoders.spring_mass.softness_loss_weight * softness
    )


def endpoint_mixture(alpha: torch.Tensor, fraction: float) -> torch.Tensor:
    """Assign equal probability to each endpoint and keep a uniform interior."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("optim.endpoint_fraction must be between zero and one")
    if fraction == 1.0:
        return (alpha >= 0.5).to(alpha.dtype)
    return ((alpha - 0.5 * fraction) / (1.0 - fraction)).clamp(0.0, 1.0)


def sample_grid_points(
    data_dict: Dict[str, torch.Tensor],
    coords_grid: torch.Tensor,
    num_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample coordinates and MPM targets at the same foreground indices."""
    selections = []
    for mask in data_dict["mask"].flatten(1):
        foreground = torch.where(mask > 0)[0]
        if len(foreground) < num_points:
            positions = torch.randint(len(foreground), (num_points,), device=mask.device)
        else:
            positions = torch.randperm(len(foreground), device=mask.device)[:num_points]
        selections.append(foreground[positions])

    indices = torch.stack(selections)
    rows = torch.arange(len(indices), device=indices.device)[:, None]
    lower = data_dict["mpm_lower"].flatten(2).transpose(1, 2)[rows, indices]
    upper = data_dict["mpm_upper"].flatten(2).transpose(1, 2)[rows, indices]
    labels = torch.lerp(lower, upper, data_dict["alpha"][:, None, None])
    return coords_grid[indices], labels


class PhysicsLoss:
    """Train every material flow at the same per-object interpolation weight."""

    def __init__(
        self,
        *,
        config: DictConfig,
        device: torch.device,
        coords_grid: torch.Tensor,
        sigma_min: float,
    ) -> None:
        self.config = config
        self.device = device
        self.coords_grid = coords_grid
        self.sigma_min = sigma_min
        check_joint_config(config)

    def compute(self, models: Dict, batch: dict):
        """Compute the total objective, normalizing sparse terms across workers."""
        config = self.config
        decoders = config.decoders
        alpha = endpoint_mixture(batch["alpha"], config.optim.endpoint_fraction)
        batch = dict(batch, alpha=alpha)
        tokens, spatial, consistency, prior = encode_with_regularization(models["encoder"], batch["feat"], config)
        style_z = encode_material_alpha(alpha, decoders.main.style.style_dim)
        style_drop_mask = torch.zeros_like(alpha, dtype=torch.bool)
        coords, label = sample_grid_points(batch, self.coords_grid, config.data.points_per_sample)

        total, _, _ = mpm_flow_loss(
            models["mpm_decoder"], label[..., :3], label[..., 3:], config=config,
            latent_emb=tokens, coords=coords, fg_mask=None, encoder_features=spatial,
            sigma_min=self.sigma_min, device=self.device, style_z=style_z, style_drop_mask=style_drop_mask,
        )
        terms, _, _ = joint_solver_losses(models, batch, tokens, spatial, coords, config)
        total = add_solver_losses(total, terms, decoders)
        if consistency is not None:
            weights = config.losses
            total = total + weights.kl_consistency_weight * consistency + weights.kl_prior_weight * prior
        return total
