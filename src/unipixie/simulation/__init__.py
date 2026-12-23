"""Render the applicable solvers directly from saved endpoint predictions."""

import json
from pathlib import Path

from unipixie.model.outputs import prediction_settings
from unipixie.data.paths import PAIRED_CLASSES, locate_object_dir

SOLVERS = ("mpm", "lbs", "spring")


def simulate(data_root, predictions, *, solver=None, output=None):
    """Render the predictions without requiring the network or its weights."""
    predictions = Path(predictions)
    summary = json.loads((predictions / "summary.json").read_text())
    settings = prediction_settings(summary.get("alpha"))
    obj_id = summary["object_id"]
    obj_class = summary["object_class"]
    available = SOLVERS if obj_class in PAIRED_CLASSES else ("mpm",)
    if solver is not None and solver not in available:
        raise ValueError(f"{solver} is unavailable for {obj_class}. Choose from {available}.")
    object_dir = locate_object_dir(data_root, obj_id)
    root = predictions if output is None else Path(output)
    failures = []
    for name in (solver,) if solver else available:
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        try:
            if name == "mpm":
                from . import mpm

                mpm.simulate(object_dir, obj_class, predictions, directory, settings)
            else:
                from . import paired

                paired.simulate(name, object_dir, obj_class, predictions, directory, settings)
        except (FileNotFoundError, FileExistsError, ModuleNotFoundError, ValueError, RuntimeError) as error:
            failures.append(f"{name}: {error}")
        else:
            print(f"Saved {name} videos in {directory}", flush=True)

    if failures:
        raise RuntimeError("Could not render all requested videos:\n" + "\n".join(failures))
