"""Optimization schedules and gradient clipping for main-model training."""

import math

import torch


def build_grad_scaler(config):
    scale = float(getattr(getattr(config, "optim", None), "amp_init_scale", 65536.0))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("optim.amp_init_scale must be finite and positive")
    return torch.amp.GradScaler(enabled=getattr(config, "use_mixed_precision", True), init_scale=scale)


def build_adamw_optimizer(models: dict, config) -> torch.optim.Optimizer:
    params = [
        param
        for model in models.values()
        for param in model.parameters()
        if param.requires_grad
    ]
    return torch.optim.AdamW(
        params,
        lr=config.lr,
        weight_decay=config.weight_decay,
    )


def count_trainable_parameters(models: dict) -> int:
    """Return the number of parameters visible to the optimizer."""
    return sum(
        param.numel()
        for model in models.values()
        for param in model.parameters()
        if param.requires_grad
    )


def build_lr_scheduler(optimizer, steps_per_epoch, config):
    """Schedule the learning rate by successful optimizer updates."""
    schedule = config.optim.scheduler
    total_steps = config.training_epochs * steps_per_epoch
    warmup_steps = int(getattr(schedule, "warmup_steps", 0))
    if schedule.name == "wsd":
        warmup_steps = min(warmup_steps, total_steps)

        def scale(completed):
            # LambdaLR initializes before the first optimizer update.
            step = min(completed + 1, total_steps)
            if step <= warmup_steps:
                return step / warmup_steps
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return min(1.0, 5.0 * (1.0 - progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
        # The closure's original horizon is absent from LambdaLR.state_dict().
        scheduler.steps_per_epoch = steps_per_epoch
        return scheduler
    if schedule.name == "cosine":
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps - warmup_steps)
        )
        if not warmup_steps:
            return cosine
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-6, total_iters=warmup_steps
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
        )
    raise ValueError(f"Unknown learning rate schedule: {schedule.name}")


def optimizer_step(loss, models, optimizer, scaler, optim):
    """Return the pre-clip gradient norm or None if AMP skipped the update."""
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    parameters = (p for model in models.values() for p in model.parameters())
    limit = optim.grad_clip_norm if optim.grad_clip_norm > 0 else math.inf
    norm = torch.nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=not scaler.is_enabled())
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < previous_scale:
        return None
    return norm
