"""Integrate conditional material flows from t=1 to t=0 with Heun's method."""

import math

import torch

from unipixie.data.normalization import (
    denormalize_elasticity_grid,
    denormalize_mpm_continuous,
    denormalize_soft_scalar,
    denormalize_stiffness_vector,
)
from unipixie.model.layers import encode_material_alpha


def _integrate(state, velocity, steps):
    if steps < 1:
        raise ValueError("Expected a positive number of integration steps")
    for step in range(steps):
        now = 1.0 - step / steps
        following = 1.0 - (step + 1) / steps
        dt = following - now
        initial = velocity(state, state.new_full((len(state),), now))
        corrected = velocity(state + initial * dt, state.new_full((len(state),), following))
        state += 0.5 * (initial + corrected) * dt
    return state


def sample_grid(decoder, head, state, tokens, spatial, coords, alpha, config):
    style = encode_material_alpha(alpha, config.decoders.main.style.style_dim)
    drop_mask = torch.zeros_like(alpha, dtype=torch.bool)

    def velocity(x, time):
        return decoder(
            head, x, coords, time[:, None].expand(-1, coords.size(1)), tokens,
            style_z=style, style_drop_mask=drop_mask, encoder_features=spatial,
        )

    return _integrate(state, velocity, config.evaluation.inference_steps)


def sample_mpm(decoder, tokens, spatial, coords, alpha, config, material=None):
    """Material identity can be reused across settings when its condition and initial state are fixed."""
    options = config.evaluation
    scale = options.mpm_noise_scale
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Expected a finite nonnegative MPM noise scale")
    shape = (*coords.shape[:2], config.data.mpm_output_channels)
    if scale == 0:
        noise = tokens.new_zeros(shape)
    else:
        noise = torch.randn(shape, device=tokens.device, dtype=tokens.dtype) * scale

    physical = sample_grid(decoder, "mpm_cont", noise[..., :3].contiguous(), tokens, spatial, coords, alpha, config)
    if material is None:
        condition = torch.full_like(alpha, 0.5) if options.mpm_fixed_material_style else alpha
        material = sample_grid(decoder, "mpm_cat", noise[..., 3:].contiguous(), tokens, spatial, coords, condition, config)
    return physical, material


def sample_spring(decoder, tokens, alpha, config):
    """Keep the stiffness at every anchor and the shared softness in the same flow."""
    style = encode_material_alpha(alpha, config.decoders.main.style.style_dim)
    state = tokens.new_zeros(len(tokens), config.data.extensions.stiffness_dim + 1)

    def velocity(x, time):
        return decoder(x, time, tokens, style_z=style)

    return _integrate(state, velocity, config.evaluation.inference_steps)


def _grid(values, shape):
    return values.view(len(values), *shape, values.size(-1)).movedim(-1, 1).contiguous()


def decode_fields(models, encoded, coords_grid, config, alphas, *, use_amp):
    """Interpolate the two integrated predictions in the units of the training targets."""
    tokens, spatial = encoded
    coords = coords_grid.unsqueeze(0).expand(len(tokens), -1, -1)
    shape = config.data.default_grid_size
    options = config.evaluation
    projection = models["lbs_head"](tokens.mean(dim=1))
    endpoints = {}

    def sample(value):
        if value in endpoints:
            return endpoints[value]
        alpha = tokens.new_full((len(tokens),), value)
        material = None
        if endpoints and options.mpm_fixed_material_style:
            material = endpoints[1.0 - value]["material"]
        with torch.amp.autocast("cuda", enabled=use_amp and tokens.is_cuda):
            continuous, material = sample_mpm(
                models["mpm_decoder"], tokens, spatial, coords, alpha, config, material,
            )
            elasticity = sample_grid(
                models["lbs_elasticity_decoder"], "lbs_elasticity", tokens.new_zeros(*coords.shape[:2], 2),
                tokens, spatial, coords, alpha, config,
            )
            spring = sample_spring(models["spring_mass_decoder"], tokens, alpha, config)

        # Bound each endpoint before blending so an out-of-range value cannot flatten the interior.
        endpoints[value] = {
            "mpm": continuous.clamp(-1, 1),
            "material": material,
            "elasticity": elasticity.clamp(-1, 1),
            "stiffness": denormalize_stiffness_vector(spring[:, :-1], config),
            "softness": denormalize_soft_scalar(spring[:, -1:], config),
        }
        return endpoints[value]

    for alpha in alphas:
        if alpha in (0.0, 1.0):
            fields = sample(alpha)
        else:
            soft, stiff = sample(0.0), sample(1.0)
            fields = {}
            for key in soft:
                if key == "material" and options.mpm_fixed_material_style:
                    fields[key] = soft[key]
                else:
                    fields[key] = torch.lerp(soft[key], stiff[key], alpha)

        physical = denormalize_mpm_continuous(_grid(fields["mpm"], shape), config)
        yield {
            "mpm_orig": torch.cat((physical, _grid(fields["material"], shape)), dim=1),
            "lbs": projection,
            "lbs_elasticity_orig": denormalize_elasticity_grid(_grid(fields["elasticity"], shape), config),
            "spring_mass_orig": torch.cat((fields["stiffness"], fields["softness"]), dim=1),
        }
