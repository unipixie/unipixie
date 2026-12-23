"""Read explicit UniPixie train/validation split manifests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


SUPPORTED_SPLITS = frozenset({"train", "val"})
TRAIN_SPLIT_MANIFEST = "train_objid_to_class.json"
VAL_SPLIT_MANIFEST = "val_objid_to_class.json"


@dataclass(frozen=True)
class SplitRecord:
    """One object assignment in the public main-model split."""

    obj_id: str
    obj_class: str
    split: str


def load_split(path: str | Path, *, require_train: bool = True) -> tuple[SplitRecord, ...]:
    """Load a strict JSONL split manifest and reject ambiguous membership."""

    manifest_path = Path(path)
    records: list[SplitRecord] = []
    seen_ids: set[str] = set()

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {manifest_path}:{line_number}: {exc.msg}"
                ) from exc
            record = _parse_record(payload, manifest_path, line_number)
            if record.obj_id in seen_ids:
                raise ValueError(
                    f"Duplicate object ID {record.obj_id!r} at "
                    f"{manifest_path}:{line_number}"
                )
            seen_ids.add(record.obj_id)
            records.append(record)

    _validate_records(records, context=f"Split manifest {manifest_path}", require_train=require_train)
    return tuple(records)


def _parse_record(payload: Any, path: Path, line_number: int) -> SplitRecord:
    if not isinstance(payload, Mapping):
        raise ValueError(f"Split record must be a JSON object at {path}:{line_number}")
    values: dict[str, str] = {}
    for key in ("obj_id", "obj_class", "split"):
        value = payload.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"Split record field {key!r} must be a non-empty string at "
                f"{path}:{line_number}"
            )
        values[key] = value
    if values["split"] not in SUPPORTED_SPLITS:
        raise ValueError(
            f"Unsupported split {values['split']!r} at {path}:{line_number}; "
            f"expected one of {sorted(SUPPORTED_SPLITS)}"
        )
    return SplitRecord(**values)


def _validate_records(records: Iterable[SplitRecord], *, context: str, require_train: bool = True) -> None:
    records = tuple(records)
    if not records:
        raise ValueError(f"{context} is empty")
    ids = [record.obj_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{context} contains duplicate object IDs")
    unsupported = {record.split for record in records} - SUPPORTED_SPLITS
    if unsupported:
        raise ValueError(f"{context} contains unsupported splits: {sorted(unsupported)}")
    required = SUPPORTED_SPLITS if require_train else {"val"}
    missing = required - {record.split for record in records}
    if missing:
        raise ValueError(f"{context} is missing assignments for: {sorted(missing)}")
