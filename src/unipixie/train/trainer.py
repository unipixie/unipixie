"""Distributed training, periodic validation and checkpointing for the material model."""

from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.amp import autocast
from torch.nn.parallel import DistributedDataParallel as DDP

from unipixie.model.checkpoint import load_training_checkpoint, save_inference_checkpoint, save_training_checkpoint
from unipixie.model.networks import build_models
from unipixie.model.runtime import create_coordinates_grid, move_tensor_batch_to_device, seed_everything
from unipixie.train.dataloaders import build_dataloaders
from unipixie.train.logging import initialize_training_run
from unipixie.train.losses import PhysicsLoss
from unipixie.train.optimization import (
    build_adamw_optimizer,
    build_grad_scaler,
    build_lr_scheduler,
    count_trainable_parameters,
    optimizer_step,
)
from unipixie.train.validation import ValidationEvaluator


def _training_config(config: DictConfig) -> DictConfig:
    """A restart must use the original model, optimizer groups and data split."""
    resume = getattr(config, "resume", None)
    if resume and resume.mode in ("resume", "finetune") and not resume.path:
        raise ValueError(f"resume.path is required when resume.mode is {resume.mode!r}")
    if resume and resume.mode == "resume":
        saved = OmegaConf.load(Path(resume.path).with_suffix(".yaml"))
        saved.resume = {"mode": "resume", "path": resume.path}
        if root := OmegaConf.select(config, "data.root"):
            saved.data.root = root
        saved.output_dir = config.get("output_dir")
        config = saved
    if config.training_epochs < 1:
        raise ValueError("training_epochs must be positive")
    return config


class FlowMatchingTrainer:
    """Own training state for one worker, including the number of successful updates."""

    def __init__(self, config: DictConfig):
        self.config = _training_config(config)
        self.is_resume = OmegaConf.select(self.config, "resume.mode") == "resume"
        self.use_amp = getattr(self.config, "use_mixed_precision", True)
        self.scaler = build_grad_scaler(self.config)
        self.global_step = 0
        self.run_context = None

    def _initialize_models(self):
        """Compile and distribute only the trainable components."""
        self.logger.info("Initializing models...")

        modules = build_models(self.config)
        backend = self.config.optim.get("compile_backend") or "inductor"
        for name, model in modules.items():
            model.to(self.device)
            if backend != "eager":
                model = torch.compile(model, backend=backend)
            modules[name] = DDP(model, device_ids=[self.device.index])
        return modules

    def train_network(self, rank: int, world_size: int, timestamp: str, port: int):
        """Initialize NCCL and rank-zero logging for the local worker."""
        self.device = torch.device("cuda", rank)
        torch.cuda.set_device(rank)
        store = dist.TCPStore("127.0.0.1", port)
        dist.init_process_group("nccl", store=store, rank=rank, world_size=world_size)
        try:
            self.run_context = initialize_training_run(
                self.config, rank=rank, timestamp=timestamp, is_resume=self.is_resume,
            )
            self.logger = self.run_context.logger
            self._fit(rank, world_size)
        finally:
            if self.run_context is not None:
                self.run_context.finish()
            if dist.is_initialized():
                dist.destroy_process_group()

    def _fit(self, rank, world_size):
        seed_everything(self.config.seed + rank)
        ckpt_dir = self.run_context.checkpoint_dir
        train_loader, val_loader = build_dataloaders(
            self.config, rank=rank, world_size=world_size, logger=self.logger,
            ckpt_dir=ckpt_dir, is_resume=self.is_resume,
        )
        models = self._initialize_models()
        self.logger.info("Trainable parameters: %d", count_trainable_parameters(models))
        optimizer = build_adamw_optimizer(models, self.config)
        scheduler = build_lr_scheduler(optimizer, len(train_loader), self.config)
        scaler = self.scaler if self.use_amp else None
        start_epoch = 1
        if OmegaConf.select(self.config, "resume.path"):
            start_epoch, self.global_step = load_training_checkpoint(
                self.config, models, optimizer, scheduler=scheduler, scaler=scaler,
            )
            if self.is_resume and getattr(scheduler, "steps_per_epoch", len(train_loader)) != len(train_loader):
                raise ValueError(
                    f"WSD resume requires {scheduler.steps_per_epoch} steps per epoch, got {len(train_loader)}"
                )

        coords_grid = create_coordinates_grid(*self.config.data.default_grid_size, self.device)
        self.loss_computer = PhysicsLoss(
            config=self.config, device=self.device, coords_grid=coords_grid, sigma_min=self.config.sigma_min,
        )
        evaluator = ValidationEvaluator(
            self.config, device=self.device, coords_grid=coords_grid, use_amp=self.use_amp, logger=self.logger,
        )
        epochs = self.config.training_epochs
        validate_every = self.config.evaluation.eval_intervals
        save_every = self.config.saving_intervals
        for epoch in range(start_epoch, epochs + 1):
            metrics = self._train_epoch(epoch, models, optimizer, scheduler, train_loader)
            if validate_every > 0 and (epoch % validate_every == 0 or epoch == epochs):
                # Dense validation needs larger contiguous buffers than sampled training.
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                metrics.update(evaluator.evaluate(models, val_loader))
            if rank == 0:
                self.logger.info("Epoch %d/%d, step %d, loss %.6f", epoch, epochs, self.global_step,
                                 metrics["loss"])
                self.run_context.metrics.write(epoch=epoch, step=self.global_step, **metrics)
            if epoch == epochs or (save_every > 0 and epoch % save_every == 0):
                save_training_checkpoint(
                    epoch=epoch, global_step=self.global_step, config=self.config, models=models,
                    optimizer=optimizer, scheduler=scheduler, scaler=scaler, ckpt_dir=ckpt_dir,
                )

        if rank == 0:
            path = ckpt_dir.parent / "unipixie.pth"
            save_inference_checkpoint(path, models, self.config, epochs)
            self.logger.info("Saved inference weights and config in %s.", path.parent)

    def _train_epoch(self, epoch, models, optimizer, scheduler, train_loader):
        train_loader.sampler.set_epoch(epoch)
        for model in models.values():
            model.train()
        total_loss = total_norm = 0.0
        samples = updates = 0
        for batch in train_loader:
            batch = move_tensor_batch_to_device(batch, self.device)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=self.use_amp):
                loss = self.loss_computer.compute(models, batch)
            # All ranks must agree on skipped updates. The same reduction gives
            # the global loss, including heads supervised on only one rank.
            mean_loss = loss.detach().float().clone()
            dist.all_reduce(mean_loss)
            mean_loss /= train_loader.sampler.num_replicas
            if not torch.isfinite(mean_loss):
                self.logger.warning("Skipping a batch with a nonfinite loss at step %d.", self.global_step)
                continue

            grad_norm = optimizer_step(loss, models, optimizer, self.scaler, self.config.optim)
            if grad_norm is None:
                self.logger.warning("AMP skipped an update at step %d.", self.global_step)
                continue

            self.global_step += 1
            updates += 1
            rate = optimizer.param_groups[0]["lr"]
            scheduler.step()
            batch_size = len(batch["feat"])
            samples += batch_size
            total_loss += mean_loss * batch_size
            total_norm += grad_norm

            if self.run_context.metrics is not None and (self.global_step == 1 or self.global_step % 50 == 0):
                self.run_context.metrics.write(
                    epoch=epoch, step=self.global_step, loss=mean_loss.item(), grad_norm=grad_norm.item(), lr=rate,
                )

        if not updates:
            raise FloatingPointError(f"Epoch {epoch} ended without an optimizer update")
        return {"loss": total_loss.item() / samples, "grad_norm": total_norm.item() / updates, "lr": rate}
