"""Validate the same filtered endpoints used by prediction, once per object."""

import math

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from unipixie.data.paths import DatasetPaths
from unipixie.metrics import METRIC_NAMES, mean_metrics, prediction_metrics
from unipixie.model.predictor import predict_fields
from unipixie.model.runtime import move_tensor_batch_to_device


class ValidationEvaluator:
    def __init__(self, config, *, device, coords_grid, use_amp, logger):
        self.config = config
        self.paths = DatasetPaths(config.data.root)
        self.device = device
        self.coords_grid = coords_grid
        self.use_amp = use_amp
        self.logger = logger

    @torch.inference_mode()
    def evaluate(self, models, val_loader):
        # The loader draws a Torch worker seed and the dataset draws NumPy alpha.
        # Validation frequency must not change the next training batch or its noise.
        devices = [self.device] if self.device.type == "cuda" else []
        numpy_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=devices):
                return self._evaluate(models, val_loader)
        finally:
            np.random.set_state(numpy_state)

    def _evaluate(self, models, val_loader):
        # Uneven validation shards must bypass DDP forward collectives.
        networks = {name: getattr(model, "module", model).eval() for name, model in models.items()}
        totals = torch.zeros((len(METRIC_NAMES), 2), dtype=torch.float64, device=self.device)
        for batch in tqdm(val_loader, disable=self.device.index != 0, desc="Validating"):
            for index, info in enumerate(batch["info"]):
                sample = {
                    key: tensor[index:index + 1] for key, tensor in batch.items()
                    if isinstance(tensor, torch.Tensor)
                }
                sample = move_tensor_batch_to_device(sample, self.device)
                # Only geometry defines the filter support. The label mask is used for scoring.
                path = self.paths.object_paths(info["obj_id"]).occupancy_path
                inputs = {"feat": sample["feat"], "mask": torch.from_numpy(np.load(path))[None]}
                predictions = predict_fields(
                    networks, inputs, self.config, self.coords_grid, use_amp=self.use_amp,
                )
                scores = mean_metrics([
                    prediction_metrics(fields, sample, endpoint, self.config)
                    for endpoint, fields in enumerate(predictions)
                ])
                for i, name in enumerate(METRIC_NAMES):
                    if name in scores:
                        totals[i, 0] += scores[name]
                        totals[i, 1] += 1

        if dist.is_initialized():
            dist.all_reduce(totals)
        metrics = {}
        for name, (total, count) in zip(METRIC_NAMES, totals.tolist()):
            if not math.isfinite(total):
                raise FloatingPointError(f"Non-finite validation metric: {name}")
            if count:
                metrics[f"val/{name}"] = total / count
        self.logger.info("Validation finished.")
        return metrics
