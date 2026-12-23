"""Predict material properties and simulate their motion."""

from pathlib import Path

from .simulation import simulate

__all__ = ["Predictor", "simulate"]

CONFIG_DIR = Path(__file__).parent / "resources"


def __getattr__(name):
    # Keep CLI help and simulation independent of the model runtime.
    if name == "Predictor":
        from .model.predictor import Predictor

        return Predictor
    raise AttributeError(name)
