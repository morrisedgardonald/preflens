"""Preference record schema and JSONL loading.

A record is one pairwise preference judgement: for ``prompt``, ``chosen`` was
preferred over ``rejected``.  Optional metadata (annotator, cohort, display
position, source models, rubric scores, a second independent label) is what
makes forensic analysis possible, so it is preserved rather than discarded.
Unknown fields are kept in ``meta`` so exports round-trip losslessly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Union

POSITIONS = ("first", "second")
SECOND_LABELS = ("chosen", "rejected")


class RecordError(ValueError):
    """Raised when a record fails validation; message carries the line no."""


@dataclass
class PreferenceRecord:
    prompt: str
    chosen: str
    rejected: str
    id: Optional[str] = None
    annotator_id: Optional[str] = None
    cohort: Optional[str] = None
    timestamp: Optional[str] = None
    # Display position of the *chosen* response when the annotator saw it.
    chosen_position: Optional[str] = None
    model_chosen: Optional[str] = None
    model_rejected: Optional[str] = None
    rubric: Optional[dict[str, Any]] = None
    label_source: Optional[str] = None
    # Independent second judgement on the same pair: "chosen" means the
    # second labeller agreed with the primary label.
    second_label: Optional[str] = None
    weight: Optional[float] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self, where: str = "record") -> "PreferenceRecord":
        for name in ("prompt", "chosen", "rejected"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise RecordError(f"{where}: field {name!r} must be a non-empty string")
        if self.chosen.strip() == self.rejected.strip():
            raise RecordError(f"{where}: chosen and rejected are identical")
        if self.chosen_position is not None and self.chosen_position not in POSITIONS:
            raise RecordError(
                f"{where}: chosen_position must be one of {POSITIONS}, "
                f"got {self.chosen_position!r}")
        if self.second_label is not None and self.second_label not in SECOND_LABELS:
            raise RecordError(
                f"{where}: second_label must be one of {SECOND_LABELS}, "
                f"got {self.second_label!r}")
        if self.rubric is not None and not isinstance(self.rubric, dict):
            raise RecordError(f"{where}: rubric must be an object/dict")
        if self.weight is not None:
            if not isinstance(self.weight, (int, float)) or isinstance(self.weight, bool):
                raise RecordError(f"{where}: weight must be a number")
            if not 0.0 <= float(self.weight) <= 1.0:
                raise RecordError(f"{where}: weight must be within [0, 1]")
        for name in ("id", "annotator_id", "cohort", "timestamp",
                     "model_chosen", "model_rejected", "label_source"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                # Coerce harmless scalars (e.g. numeric ids) rather than fail.
                setattr(self, name, str(value))
        return self

    @classmethod
    def from_dict(cls, data: Any, where: str = "record") -> "PreferenceRecord":
        if not isinstance(data, dict):
            raise RecordError(f"{where}: expected a JSON object, got {type(data).__name__}")
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in data.items() if k in known and k != "meta"}
        meta = dict(data.get("meta") or {})
        for key, value in data.items():
            if key not in known:
                meta.setdefault(key, value)
        missing = [k for k in ("prompt", "chosen", "rejected") if k not in kwargs]
        if missing:
            raise RecordError(f"{where}: missing required field(s): {', '.join(missing)}")
        return cls(meta=meta, **kwargs).validate(where)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"prompt": self.prompt, "chosen": self.chosen,
                               "rejected": self.rejected}
        for name in ("id", "annotator_id", "cohort", "timestamp", "chosen_position",
                     "model_chosen", "model_rejected", "rubric", "label_source",
                     "second_label", "weight"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        if self.meta:
            out["meta"] = self.meta
        return out

    @property
    def rubric_margin(self) -> Optional[float]:
        """Chosen-minus-rejected rubric margin, if rubric scores allow it.

        Accepts ``{"helpfulness_chosen": x, "helpfulness_rejected": y}``
        (averaged over dimensions) or nested ``{"chosen": {...},
        "rejected": {...}}``.
        """
        if not self.rubric:
            return None
        diffs: list[float] = []
        nested_c, nested_r = self.rubric.get("chosen"), self.rubric.get("rejected")
        if isinstance(nested_c, dict) and isinstance(nested_r, dict):
            for key in set(nested_c) & set(nested_r):
                if _is_number(nested_c[key]) and _is_number(nested_r[key]):
                    diffs.append(float(nested_c[key]) - float(nested_r[key]))
        for key, value in self.rubric.items():
            if key.endswith("_chosen") and _is_number(value):
                other = self.rubric.get(key[: -len("_chosen")] + "_rejected")
                if _is_number(other):
                    diffs.append(float(value) - float(other))
        return sum(diffs) / len(diffs) if diffs else None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_jsonl(path: Union[str, Path]) -> list[PreferenceRecord]:
    """Load and validate a JSONL file; errors name the offending line."""
    records: list[PreferenceRecord] = []
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RecordError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
            records.append(PreferenceRecord.from_dict(data, where=f"{path}:{lineno}"))
    if not records:
        raise RecordError(f"{path}: no records found")
    return records


def records_from_dicts(rows: Iterable[dict[str, Any]]) -> list[PreferenceRecord]:
    return [PreferenceRecord.from_dict(row, where=f"record {i}")
            for i, row in enumerate(rows, start=1)]


def iter_jsonl(path: Union[str, Path]) -> Iterator[PreferenceRecord]:
    yield from load_jsonl(path)
