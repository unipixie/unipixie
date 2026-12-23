"""Assemble visual features and solver targets for one object."""

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import load_feature_grid
from .paths import DatasetPaths
from .split_manifest import load_split
from .targets import SolverTargets


class MaterialDataset(Dataset):
    def __init__(self, config, *, feature_loader=load_feature_grid):
        self.feature_loader = feature_loader
        self.targets = SolverTargets(config)
        paths = DatasetPaths(config.data.root)
        self.records = load_split(paths.split_manifest)
        self.obj_ids = [row.obj_id for row in self.records]
        self.obj_classes = [row.obj_class for row in self.records]
        self.files = [paths.object_paths(obj_id) for obj_id in self.obj_ids]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        files = self.files[index]
        row = self.records[index]
        return {
            **self.targets.load(files),
            "info": {"obj_id": row.obj_id, "obj_class": row.obj_class},
            "feat": self.feature_loader(files.feature_path),
            "alpha": torch.tensor(np.random.uniform(), dtype=torch.float32),
        }
