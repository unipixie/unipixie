"""Train, evaluate or simulate physical materials with UniPixie."""

import argparse
import json
from pathlib import Path


def _model_arguments(parser):
    parser.add_argument("--data", required=True, type=Path, help="Dataset root")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/unipixie.pth"),
                        help="Model weights next to their YAML (default: checkpoints/unipixie.pth)")


def _predict(args):
    from .model.predictor import Predictor

    predictor = Predictor(args.ckpt, data_root=args.data)
    result = predictor.run_object(obj_id=args.object, output_root=args.out, alpha=args.alpha)
    directory = args.out / args.object
    print(f"Predictions saved in {directory}", flush=True)
    if "metrics" in result:
        print(json.dumps(result["metrics"], allow_nan=False))


def _infer(args):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from .simulation import simulate

    if args.predict_only:
        return _predict(args)

    # PhysGaussian reserves 8 GiB on startup. Exit the prediction process
    # first so even the CUDA context and library workspaces are released.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        pool.submit(_predict, args).result()
    simulate(args.data, args.out / args.object, solver=args.solver)


def _validation_ids(records, checkpoint):
    from .data.split_manifest import TRAIN_SPLIT_MANIFEST, VAL_SPLIT_MANIFEST

    validation = {row.obj_id: row.obj_class for row in records if row.split == "val"}
    directory = checkpoint.parent / "checkpoints"
    saved = directory / VAL_SPLIT_MANIFEST
    if saved.is_file():
        # Training may have filtered objects out of the dataset's manifest.
        effective = json.loads(saved.read_text())
        for obj_id, obj_class in effective.items():
            if validation.get(obj_id) != obj_class:
                raise ValueError(f"Validation object {obj_id} is missing or has changed class")
        validation = effective
    if not validation:
        raise ValueError("The split manifest has no validation objects.")

    training = directory / TRAIN_SPLIT_MANIFEST
    if training.is_file():
        overlap = validation.keys() & json.loads(training.read_text()).keys()
        if overlap:
            raise ValueError(f"Validation includes training objects: {sorted(overlap)[:3]}")
    return list(validation)


def _evaluate(args):
    from .metrics import mean_metrics
    from .model.predictor import Predictor

    predictor = Predictor(args.ckpt, data_root=args.data)
    scores = []
    for obj_id in _validation_ids(predictor.split, args.ckpt):
        result = predictor.run_object(obj_id=obj_id)
        if not result.get("metrics"):
            raise ValueError(f"Missing validation targets for {obj_id}")
        scores.append(result["metrics"])

    metrics = mean_metrics(scores)
    counts = {key: sum(key in row for row in scores) for key in metrics}
    for name, value in metrics.items():
        print(f"{name}  {value:.6g}  (n={counts[name]})")
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"metrics": metrics, "counts": counts}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def _simulate(args):
    from .simulation import simulate

    simulate(args.data, args.pred, solver=args.solver, output=args.out)


def main(argv=None):
    from .simulation import SOLVERS
    from .train import cli as training

    parser = argparse.ArgumentParser(prog="unipixie", description=__doc__)
    commands = parser.add_subparsers(required=True)
    infer = commands.add_parser("infer", help="Predict material properties and render their motion")
    _model_arguments(infer)
    infer.add_argument("--object", required=True, help="Object ID")
    infer.add_argument("--out", type=Path, default=Path("outputs"), help="Output root (default: outputs)")
    infer.add_argument("--alpha", type=float, help="Predict one setting from 0 (soft) to 1 (stiff)")
    options = infer.add_mutually_exclusive_group()
    options.add_argument("--solver", choices=SOLVERS, help="Render only this solver (default: all applicable)")
    options.add_argument("--predict-only", action="store_true", help="Save fields without rendering")
    infer.set_defaults(run=_infer)

    simulate = commands.add_parser("simulate", help="Render previously saved predictions")
    simulate.add_argument("--data", required=True, type=Path, help="Dataset root")
    simulate.add_argument("--pred", required=True, type=Path, help="Object prediction directory with summary.json")
    simulate.add_argument("--solver", choices=SOLVERS)
    simulate.add_argument("--out", type=Path, help="Video directory (default: prediction directory)")
    simulate.set_defaults(run=_simulate)

    evaluate = commands.add_parser("eval", help="Score both endpoints on the validation split")
    _model_arguments(evaluate)
    evaluate.add_argument("--out", type=Path, default=Path("outputs"), help="Directory for metrics.json")
    evaluate.set_defaults(run=_evaluate)

    train = commands.add_parser("train", help="Train from scratch, fine-tune or resume")
    training.add_arguments(train)
    train.set_defaults(run=training.run)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (FileNotFoundError, FileExistsError, ModuleNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
