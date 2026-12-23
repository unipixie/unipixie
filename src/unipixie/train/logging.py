"""Rank-zero training records shared by the local run and optional W&B tracking."""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf


class TrainingLog:
    """Append one JSON object per event. Only explicit W&B modes enable tracking."""

    def __init__(self, directory: Path, *, name: str):
        self.run = None
        mode = os.environ.get("WANDB_MODE")
        if mode in ("online", "offline"):
            import wandb

            self.run = wandb.init(
                project="unipixie", name=name, mode=mode, dir=str(directory), save_code=False,
            )
            # An epoch summary and a training event may share an optimizer step.
            self.run.define_metric("*", step_metric="step")
        self.file = (directory / "log.jsonl").open("a", encoding="utf-8", buffering=1)

    def write(self, *, epoch: int, step: int, **metrics: float) -> None:
        record = {"epoch": epoch, "step": step, **metrics}
        self.file.write(json.dumps(record, allow_nan=False) + "\n")
        if self.run is not None:
            self.run.log(record)

    def close(self) -> None:
        self.file.close()
        if self.run is not None:
            self.run.finish()


@dataclass
class TrainingRunContext:
    logger: logging.Logger
    checkpoint_dir: Path | None = None
    metrics: TrainingLog | None = None

    def finish(self) -> None:
        if self.metrics is not None:
            self.metrics.close()


def initialize_training_run(config, *, rank, timestamp, is_resume):
    logger = logging.getLogger("unipixie.train")
    logger.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    if not logger.hasHandlers():
        logger.addHandler(logging.StreamHandler())
    checkpoint_dir = Path(config.resume.path).parent if is_resume else None
    if rank != 0:
        # All workers restore the saved split, only rank zero writes to disk.
        return TrainingRunContext(logger, checkpoint_dir)

    previous = None
    if is_resume:
        if checkpoint_dir.name == "checkpoints":
            previous = checkpoint_dir.parent
        elif not config.get("output_dir"):
            raise ValueError("Use --out when resuming a checkpoint outside its run's checkpoints directory.")
    if config.get("output_dir"):
        directory = Path(config.output_dir)
    elif previous is not None:
        directory = previous
    else:
        directory = Path(config.checkpoint_root_dir) / f"{config.run_name}_{timestamp}"
    if directory != previous:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Choose an empty run directory: {directory}")
        checkpoint_dir = directory / "checkpoints"
        checkpoint_dir.mkdir(parents=True)
        OmegaConf.save(config, checkpoint_dir / "config.yaml", resolve=True)
    logger.info("Run directory: %s", directory)
    return TrainingRunContext(logger, checkpoint_dir, TrainingLog(directory, name=config.run_name))
