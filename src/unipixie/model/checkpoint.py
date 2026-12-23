"""Read model weights and restore training state for UniPixie."""

import random
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf


_JOINT_COMPONENTS = {"encoder", "mpm_decoder", "lbs_elasticity_decoder", "lbs_head", "spring_mass_decoder"}
_TRAINING_KEYS = {"optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict", "global_step", "rng_states"}


def unwrap_module(model):
    """Training wraps compiled modules in DDP. Persist only the underlying parameters."""
    module = getattr(model, "module", model)
    return getattr(module, "_orig_mod", module)


def load_component(name, model, checkpoint):
    """Initialize a single component, e.g. the frozen encoder or a solver head."""
    unwrap_module(model).load_state_dict(checkpoint[f"{name}_state_dict"])


def inference_config(cfg):
    """Keep the fitted statistics and model settings independent of the training machine."""
    model = OmegaConf.masked_copy(cfg, [
        "encoder", "decoders",
        "enable_mpm", "enable_lbs", "enable_lbs_elasticity", "enable_spring_mass",
    ])
    model.evaluation = OmegaConf.masked_copy(cfg.evaluation, [
        "inference_steps", "mpm_noise_scale", "mpm_fixed_material_style",
    ])
    model.data = OmegaConf.masked_copy(cfg.data, [
        "feature_channels", "mpm_output_channels", "background_ids", "default_grid_size",
        "extensions", "normalization",
    ])
    for head in model.decoders.values():
        for key in list(head):
            if key.endswith("loss_weight"):
                del head[key]
    return model


def save_inference_checkpoint(path, models, config, epoch):
    """Export the trained solver networks with a self-contained inference recipe."""
    state = {"epoch": epoch}
    for name, model in models.items():
        state[f"{name}_state_dict"] = unwrap_module(model).state_dict()
    save_checkpoint(path, state, inference_config(config))


def _load_weights(models, checkpoint, *, inference=False):
    """Validate all components before mutating any model or casting any tensors."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("The checkpoint must contain a top-level mapping.")
    for name, model in models.items():
        expected = unwrap_module(model).state_dict()
        state = checkpoint[f"{name}_state_dict"]
        if not isinstance(state, Mapping) or state.keys() != expected.keys():
            raise ValueError(f"Unexpected parameter names for {name}")
        for key, target in expected.items():
            source = state[key]
            if not isinstance(source, torch.Tensor) or source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError(f"Expected {name}.{key} to have shape {tuple(target.shape)} and dtype {target.dtype}")

    if type(checkpoint.get("epoch")) is not int or checkpoint["epoch"] < 0:
        raise ValueError("Checkpoint requires a non-negative integer epoch")
    keys = {f"{name}_state_dict" for name in models} | {"epoch"}
    if inference and (models.keys() != _JOINT_COMPONENTS or checkpoint.keys() != keys):
        raise ValueError("Inference requires the final five-component export")
    extra = checkpoint.keys() - keys - _TRAINING_KEYS
    if extra:
        raise ValueError(f"Unexpected checkpoint keys {sorted(extra)}")
    for name, model in models.items():
        load_component(name, model, checkpoint)
    return checkpoint["epoch"]


def load_inference_weights(models, path):
    """Load the five model components from an inference export."""
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return _load_weights(models, checkpoint, inference=True)


def save_checkpoint(path, state, config=None):
    """Publish the weights last so an incomplete file cannot be loaded."""
    path = Path(path)
    temporary = path.with_suffix(".pth.tmp")
    torch.save(state, temporary)
    if config is not None:
        settings = path.with_suffix(".yaml.tmp")
        OmegaConf.save(config, settings, resolve=True)
        settings.replace(path.with_suffix(".yaml"))
    temporary.replace(path)


def _rng_state():
    # Store NumPy's keys as integers so weights_only=True needs no pickle extensions.
    algorithm, keys, *position = np.random.get_state()
    return {
        "numpy": (algorithm, keys.tolist(), *position),
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None,
    }


def save_training_checkpoint(*, epoch, global_step, models, optimizer, scheduler, scaler, ckpt_dir, config):
    """Collect each worker's sampling state and write one checkpoint on rank zero."""
    rng = _rng_state()
    if dist.is_initialized() and dist.get_world_size() > 1:
        states = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(rng, states)
        if dist.get_rank() != 0:
            return
    else:
        states = [rng]

    path = Path(ckpt_dir) / f"model_epoch_{epoch}.pth"
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "rng_states": states,
        "optimizer_state_dict": optimizer.state_dict(),
    }
    for name, model in models.items():
        state[f"{name}_state_dict"] = unwrap_module(model).state_dict()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    save_checkpoint(path, state, config)
    return str(path)


def load_training_checkpoint(config, models, optimizer=None, scheduler=None, scaler=None):
    """Return the next epoch and completed updates for the configured training run."""
    mode = config.resume.mode
    if mode not in ("resume", "finetune"):
        raise ValueError(f"Unknown checkpoint mode: {mode}")
    if mode == "finetune":
        load_inference_weights(models, config.resume.path)
        return 1, 0

    checkpoint = torch.load(config.resume.path, map_location="cpu", mmap=True, weights_only=True)

    if optimizer is None or "optimizer_state_dict" not in checkpoint:
        raise ValueError("Resume requires an optimizer and its saved state")
    step = checkpoint["global_step"]
    states = checkpoint["rng_states"]
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if len(states) != world_size:
        raise ValueError("Restoring the saved random streams requires the original worker count")
    rng = states[dist.get_rank() if dist.is_initialized() else 0]

    _load_weights(models, checkpoint)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    return checkpoint["epoch"] + 1, step
