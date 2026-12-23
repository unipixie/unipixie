"""Dataset split and dataloader helpers for UniPixie main-model training."""

import hashlib
import json
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, Subset, default_collate

from unipixie.data.dataset import MaterialDataset
from unipixie.data.features import map_feature_grid
from unipixie.data.split_manifest import TRAIN_SPLIT_MANIFEST, VAL_SPLIT_MANIFEST


def build_dataloaders(
    config,
    *,
    rank: int,
    world_size: int,
    logger,
    ckpt_dir: Optional[str] = None,
    is_resume: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """Create train/validation dataloaders with reproducible split membership."""
    dataset = MaterialDataset(config, feature_loader=map_feature_grid)
    train_set, val_set = _split_dataset(
        dataset,
        logger=logger,
        is_resume=is_resume,
        ckpt_dir=Path(config.resume.path).parent if is_resume else None,
    )

    if dist.is_initialized() and dist.get_world_size() > 1:
        # Samplers shard positions in the effective subsets, including on resume.
        splits = [
            [(dataset.obj_ids[i], dataset.obj_classes[i]) for i in subset.indices]
            for subset in (train_set, val_set)
        ]
        digest = hashlib.sha256(json.dumps(splits).encode()).digest()
        device = "cuda" if dist.get_backend() == "nccl" else "cpu"
        local = torch.tensor(list(digest), dtype=torch.uint8, device=device)
        digests = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(digests, local)
        if any(not torch.equal(other, local) for other in digests):
            raise ValueError("Ordered train or validation object IDs and classes differ across ranks")

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        sampler=DistributedSampler(train_set, num_replicas=world_size, rank=rank),
        num_workers=config.data_worker,
        collate_fn=collate_batch,
    )

    # Each object may have a different number of foreground voxels.
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        # Validation reduces metrics once after inference, so shards may differ
        # in size. Padding to equal sizes would count some objects twice.
        sampler=range(rank, len(val_set), world_size),
        num_workers=config.data_worker,
        collate_fn=collate_batch,
    )

    logger.info(
        f"DataLoaders created: {len(train_loader)} train batches, "
        f"{len(val_loader)} val batches per epoch"
    )

    if rank == 0 and ckpt_dir:
        _save_split_object_class_maps(dataset, train_set, val_set, ckpt_dir, logger)

    return train_loader, val_loader


def collate_batch(batch_list: list) -> dict:
    """Collate tensor fields while preserving per-object metadata lists."""
    out = {}
    for key in batch_list[0]:
        values = [sample[key] for sample in batch_list]
        if not isinstance(values[0], torch.Tensor):
            out[key] = values
        elif len(values) == 1 and (key == "feat" or values[0].is_contiguous()):
            # Keep the memory-mapped CLIP view until the single-object batch reaches the GPU.
            out[key] = values[0].unsqueeze(0)
        else:
            out[key] = default_collate(values)
    return out


def _split_dataset(
    dataset,
    *,
    logger,
    is_resume: bool,
    ckpt_dir: Optional[str],
):
    if is_resume:
        return _load_saved_split_manifests(dataset, ckpt_dir, logger)

    train_indices = [i for i, row in enumerate(dataset.records) if row.split == "train"]
    val_indices = [i for i, row in enumerate(dataset.records) if row.split == "val"]
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def _load_saved_split_manifests(dataset, ckpt_dir: str, logger):
    """Restore subset order so the sampler maps each position to the same object."""
    train_path = Path(ckpt_dir) / TRAIN_SPLIT_MANIFEST
    val_path = Path(ckpt_dir) / VAL_SPLIT_MANIFEST
    present = (train_path.exists(), val_path.exists())
    if not all(present):
        missing = val_path if present[0] else train_path
        raise FileNotFoundError(
            f"Incomplete checkpoint split manifests: missing {missing}"
        )

    train = _load_split_manifest(train_path)
    val = _load_split_manifest(val_path)
    if not train or not val:
        raise ValueError("Checkpoint split manifests must define non-empty train and validation sets")
    overlap = train.keys() & val.keys()
    if overlap:
        preview = ", ".join(sorted(overlap)[:3])
        raise ValueError(f"Checkpoint split manifests overlap: {preview}")

    index_by_id = {row.obj_id: i for i, row in enumerate(dataset.records)}

    def restore(saved, split):
        indices = []
        for obj_id, obj_class in saved.items():
            index = index_by_id.get(obj_id)
            if index is None:
                raise ValueError(f"Unknown checkpoint object {obj_id}")
            row = dataset.records[index]
            if row.split != split or row.obj_class != obj_class:
                raise ValueError(f"Checkpoint object {obj_id} changed split or class")
            indices.append(index)
        return Subset(dataset, indices)

    train_set = restore(train, "train")
    val_set = restore(val, "val")
    unassigned = index_by_id.keys() - train.keys() - val.keys()
    if unassigned:
        logger.warning(f"Ignoring {len(unassigned)} dataset objects absent from checkpoint split manifests.")
    logger.info(f"Restored checkpoint split manifests => Train/Val: {len(train_set)}/{len(val_set)} samples")
    return train_set, val_set


def _load_split_manifest(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Split manifest must contain an object-id mapping: {path}")
    return payload


def _save_split_object_class_maps(dataset, train_set, val_set, ckpt_dir: str, logger) -> None:
    directory = Path(ckpt_dir)
    train_path = directory / TRAIN_SPLIT_MANIFEST
    val_path = directory / VAL_SPLIT_MANIFEST
    if train_path.exists() and val_path.exists():
        return

    for subset, path in ((train_set, train_path), (val_set, val_path)):
        classes = {dataset.obj_ids[i]: dataset.obj_classes[i] for i in subset.indices}
        path.write_text(json.dumps(classes, indent=2), encoding="utf-8")
    logger.info(f"Saved train and validation object classes in {directory}.")


__all__ = ["build_dataloaders", "collate_batch"]
