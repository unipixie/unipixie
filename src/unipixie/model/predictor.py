"""Infer solver fields from a single visual encoding."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from unipixie.data.features import encoder_input, load_visual_input
from unipixie.data.paths import DatasetPaths
from unipixie.data.split_manifest import load_split
from unipixie.data.targets import SolverTargets
from unipixie.metrics import mean_metrics, prediction_metrics

from .checkpoint import load_inference_weights
from .networks import build_models
from .outputs import physical_arrays, prediction_settings
from .runtime import create_coordinates_grid
from .sampling import decode_fields


def smooth_fields(grid, mask, channels):
    """Average physical properties over occupied neighbors in the training scale."""
    # Density and modulus use log10. The last continuous channel is Poisson's ratio.
    values = grid[:, :channels]
    packed = torch.cat((mask, values.float()), dim=1)
    packed[:, 1:channels].log10_()
    packed.masked_fill_(~mask, 0)
    sums = F.avg_pool3d(F.pad(packed, (2,) * 6), 5, stride=1, divisor_override=1)
    mean = sums[:, 1:] / sums[:, :1].clamp_min(1)
    mean[:, :-1] = 10.0 ** mean[:, :-1]
    result = grid.clone()
    result[:, :channels] = torch.where(mask, mean, values)
    return result


@torch.inference_mode()
def predict_fields(models, inputs, config, coords_grid, *, alphas=(0.0, 1.0), use_amp=False):
    """Denoise in physical units using only the input geometry as support."""
    encoded = models["encoder"](inputs["feat"])
    mask = inputs["mask"][:, None].to(inputs["feat"].device, dtype=torch.bool)
    for fields in decode_fields(models, encoded, coords_grid, config, alphas, use_amp=use_amp):
        fields["mpm_orig"] = smooth_fields(fields["mpm_orig"], mask, 3)
        fields["lbs_elasticity_orig"] = smooth_fields(fields["lbs_elasticity_orig"], mask, 2)
        yield fields


class Predictor:
    """Load the paired weights and YAML once for any number of objects."""

    def __init__(self, checkpoint_path, *, data_root, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.config = OmegaConf.load(Path(checkpoint_path).with_suffix(".yaml"))
        self.config.data.root = str(Path(data_root).resolve())
        self.models = build_models(self.config)
        load_inference_weights(self.models, checkpoint_path)
        for model in self.models.values():
            model.to(self.device).eval()
        self.grid = create_coordinates_grid(*self.config.data.default_grid_size, self.device)
        self.paths = DatasetPaths(self.config.data.root)
        class_map = self.paths.obj_class_map
        self.classes = json.loads(class_map.read_text()) if class_map.is_file() else {}
        manifest = self.paths.split_manifest
        self.split = load_split(manifest, require_train=False) if manifest.is_file() else ()
        for row in self.split:
            self.classes[row.obj_id] = row.obj_class

    def predict(self, obj_id, *, alpha=None):
        """Return both endpoints or a single 'alpha' entry without reading any labels."""
        settings = prediction_settings(alpha)
        return {
            name: physical_arrays(self.config, fields)
            for (name, _), fields in zip(settings, self._fields(obj_id, settings), strict=True)
        }

    def _fields(self, obj_id, settings):
        files = self.paths.object_paths(obj_id)
        features, occupancy = load_visual_input(files)
        visual = encoder_input(torch.from_numpy(features).movedim(-1, 0), self.device)
        inputs = {"feat": visual[None], "mask": torch.from_numpy(occupancy)[None]}
        alphas = [value for _, value in settings]
        return predict_fields(self.models, inputs, self.config, self.grid, alphas=alphas, use_amp=self.device.type == "cuda")

    def run_object(self, *, obj_id, output_root=None, alpha=None):
        """Only fitted endpoints have ground truth for evaluation."""
        settings = prediction_settings(alpha)
        files = self.paths.object_paths(obj_id)
        directory = Path(output_root) / obj_id if output_root is not None else None
        if directory and directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Results already exist in {directory}. Use a fresh output root or simulate.")

        result = {"object_id": obj_id, "object_class": self.classes.get(obj_id, "UNKNOWN")}
        if alpha is not None:
            result["alpha"] = float(alpha)
        targets = None
        if alpha in (None, 0, 1) and files.mpm_range_path.is_file():
            sample = SolverTargets(self.config).load(files)
            targets = {k: v[None].to(self.device) for k, v in sample.items()}

        if directory:
            directory.mkdir(parents=True, exist_ok=True)
        scores = []
        for (name, value), fields in zip(settings, self._fields(obj_id, settings), strict=True):
            if directory:
                np.savez(directory / f"{name}.npz", **physical_arrays(self.config, fields))
            if targets is not None:
                scores.append(prediction_metrics(fields, targets, int(value), self.config))

        if scores:
            result["metrics"] = mean_metrics(scores)
        if directory:
            (directory / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result
