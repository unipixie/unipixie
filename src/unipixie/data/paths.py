"""File layout shared by training, inference and simulation."""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_FEATURE_CHANNELS = 768
DEFAULT_GRID_SIZE = (64, 64, 64)
DEFAULT_MPM_RANGE_CHANNELS = 7
PAIRED_CLASSES = {"sport_balls", "rubber_ducks_and_toys"}


def locate_object_dir(root: str | Path, obj_id: str) -> Path:
    if not obj_id or obj_id in (".", "..") or Path(obj_id).name != obj_id:
        raise ValueError("Expected an object ID, not a path")
    return Path(root) / "objects" / obj_id


@dataclass(frozen=True)
class ObjectPaths:
    feature_path: Path
    occupancy_path: Path
    mpm_range_path: Path
    lbs_path: Path
    spring_path: Path


class DatasetPaths:
    def __init__(self, root):
        self.root = Path(root)
        self.obj_class_map = self.root / "object_class_map.json"
        self.split_manifest = self.root / "metadata/splits/main_model.jsonl"

    def object_paths(self, obj_id: str) -> ObjectPaths:
        directory = locate_object_dir(self.root, obj_id)
        return ObjectPaths(
            directory / "features/clip.npy",
            directory / "features/mask.npy",
            directory / "targets/mpm.npy",
            directory / "targets/lbs.npz",
            directory / "targets/spring.npz",
        )
