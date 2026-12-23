"""Train the visual encoder, MPM, LBS and Spring-Gaus together."""

from datetime import datetime
from pathlib import Path

from unipixie import CONFIG_DIR


def launch_flow_matching_training(cfg) -> None:
    """Launch one DDP worker per visible CUDA device."""
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp

    from unipixie.train.trainer import FlowMatchingTrainer

    world_size = torch.cuda.device_count()
    if not world_size:
        raise SystemExit("Training requires a CUDA device.")

    trainer = FlowMatchingTrainer(config=cfg)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    # Keep the local rendezvous port bound until the workers exit.
    store = dist.TCPStore("127.0.0.1", 0, is_master=True)
    mp.spawn(trainer.train_network, args=(world_size, timestamp, store.port), nprocs=world_size)


def add_arguments(parser):
    parser.add_argument("--data", type=Path, required=True, help="UniPixie dataset root")
    parser.add_argument("--config", type=Path, help="YAML overrides for train.yaml when starting a fresh run")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init", type=Path, help="Start a fresh optimizer from an inference .pth and its .yaml")
    source.add_argument("--resume", type=Path, help="Continue a saved training checkpoint with its original settings")
    parser.add_argument("--out", type=Path, help="Empty run directory (default: outputs/train_<timestamp> or resumed run)")


def load_train_config(config: Path | None = None):
    """Resolve the statistics file beside the recipe that names it."""
    from omegaconf import OmegaConf
    from omegaconf.errors import ConfigKeyError

    from unipixie.data.normalization import load_normalization

    cfg = OmegaConf.load(CONFIG_DIR / "train.yaml")
    directory = CONFIG_DIR
    if config is not None:
        overrides = OmegaConf.load(config)
        if OmegaConf.select(overrides, "data.normalization") is not None:
            directory = Path(config).parent
        OmegaConf.set_struct(cfg, True)
        try:
            cfg.merge_with(overrides)
        except ConfigKeyError as exc:
            raise SystemExit(f"Unknown training setting: {exc.full_key}") from exc
        OmegaConf.set_struct(cfg, False)

    filename = cfg.data.normalization
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("data.normalization must name a statistics file")
    cfg.data.normalization = load_normalization(directory / filename)
    return cfg


def run(args):
    """Start a fresh run unless the caller specifies an earlier training state."""
    from omegaconf import OmegaConf

    if args.resume:
        if args.config:
            raise SystemExit("--resume restores the saved configuration. Use --config with a fresh run or --init.")
        cfg = OmegaConf.create({"resume": {"mode": "resume", "path": str(args.resume.resolve())}, "data": {}})
    else:
        cfg = load_train_config(args.config)
        # Only an explicit --init may select starting weights.
        cfg.resume = {"mode": None, "path": None}
        if args.init:
            from unipixie.model.checkpoint import inference_config

            source = OmegaConf.load(args.init.with_suffix(".yaml"))
            for key, expected in inference_config(cfg).items():
                if key != "evaluation" and source.get(key) != expected:
                    raise SystemExit(f"--init model settings differ from the training config in {key}")
            cfg.resume.mode = "finetune"
            cfg.resume.path = str(args.init.resolve())

    cfg.data.root = str(args.data.resolve())
    cfg.output_dir = str(args.out.resolve()) if args.out else None
    launch_flow_matching_training(cfg)
