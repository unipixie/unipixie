"""Build the same endpoint targets for training and evaluation."""

import numpy as np
import torch

from .io import load_lbs, load_mpm, load_spring
from .normalization import normalize_mpm_channels, normalize_solver_field
from .paths import ObjectPaths


class SolverTargets:
    """Read one object's targets. Missing paired solvers have no loss or metric."""

    def __init__(self, config):
        self.norm = config.data.normalization
        self.background_ids = config.data.background_ids

    def load(self, files: ObjectPaths):
        return {
            **self.mpm(files.mpm_range_path),
            **self.lbs(files.lbs_path),
            **self.spring(files.spring_path),
        }

    def mpm(self, path):
        ranges = load_mpm(path)
        material = ranges[..., 6]
        foreground = ~np.isin(material, self.background_ids)
        if not foreground.any():
            raise ValueError(f"Empty MPM foreground at {path}")
        classes = np.eye(8, dtype=np.float32)[material.astype(np.int32).clip(0, 7)]
        targets = {"mask": torch.from_numpy(foreground)}
        # The file interleaves the two endpoints for each continuous channel.
        for offset, key in enumerate(("mpm_lower", "mpm_upper")):
            channels = normalize_mpm_channels(
                ranges[..., offset], ranges[..., offset + 2], ranges[..., offset + 4], self.norm
            )
            grid = np.concatenate((np.stack(channels, axis=-1), classes), axis=-1)
            targets[key] = torch.from_numpy(grid).movedim(-1, 0)
        return targets

    def lbs(self, path):
        valid = path.is_file()
        if valid:
            weight, bias, modulus, ratio = map(torch.from_numpy, load_lbs(path))
            weights = normalize_solver_field(weight, self.norm.lbs, "weight")
            biases = normalize_solver_field(bias, self.norm.lbs, "bias")
            projection = torch.cat((weights.flatten(1), biases), dim=1)
        else:
            projection = torch.zeros(2, 650)
            modulus = ratio = torch.zeros(2)
        return {
            "lbs_valid": torch.tensor(valid),
            "lbs_projection_lower": projection[0],
            "lbs_projection_upper": projection[1],
            "lbs_youngs_modulus_lower": modulus[0],
            "lbs_youngs_modulus_upper": modulus[1],
            "lbs_poisson_ratio_lower": ratio[0],
            "lbs_poisson_ratio_upper": ratio[1],
        }

    def spring(self, path):
        valid = path.is_file()
        if valid:
            stiffness, softness = map(torch.from_numpy, load_spring(path))
            stiffness = normalize_solver_field(stiffness, self.norm.spring_mass, "stiffness")
            softness = normalize_solver_field(softness, self.norm.spring_mass, "softness")
        else:
            stiffness = torch.zeros(2, 2048)
            softness = torch.zeros(2)
        return {
            "spring_mass_valid": torch.tensor(valid),
            "stiffness_endpoints": stiffness,
            "softness_lower_norm": softness[0],
            "softness_upper_norm": softness[1],
        }
