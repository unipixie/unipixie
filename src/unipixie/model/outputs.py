"""Store one stiffness setting in physical units, without pickled objects."""

import numpy as np


def prediction_settings(alpha):
    """Use the same filenames and material coordinates for inference and replay."""
    if alpha is None:
        return (("soft", 0.0), ("stiff", 1.0))
    if not 0 <= alpha <= 1:
        raise ValueError("Expected alpha between 0 (soft) and 1 (stiff)")
    return (("alpha", float(alpha)),)


def physical_arrays(cfg, fields):
    """Use the same NumPy fields and units in memory and on disk."""
    from unipixie.data.normalization import denormalize_lbs_bias, denormalize_lbs_weight

    mpm = fields["mpm_orig"][0].cpu().numpy()
    elasticity = fields["lbs_elasticity_orig"][0].cpu().numpy()
    weight, bias = fields["lbs"][0].cpu().split((10 * 64, 10))
    spring = fields["spring_mass_orig"][0].cpu().numpy()

    return dict(
        mpm_density=mpm[0],
        mpm_youngs_modulus=mpm[1],
        mpm_poisson_ratio=mpm[2],
        mpm_material_id=mpm[3:].argmax(axis=0).astype(np.int32),
        lbs_youngs_modulus=elasticity[0],
        lbs_poisson_ratio=elasticity[1],
        lbs_weight=denormalize_lbs_weight(weight.view(10, 64), cfg).numpy(),
        lbs_bias=denormalize_lbs_bias(bias, cfg).numpy(),
        spring_log10_stiffness=spring[:-1],
        spring_softness=np.asarray(spring[-1]),
    )
