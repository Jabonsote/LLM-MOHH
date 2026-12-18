"""Readable labels for search runs: GE1, GE2, LLM1, LLM2, ...

A catalog directory holds one folder per labeled run::

    catalog/
      GE1/label.json      {"label": "GE1", "kind": "ge", "run_dir": "...",
                           "operator_artifact_id": "..."}
      LLM1/label.json

The numeric suffix is assigned dynamically from the existing folders of the
same prefix, and a run may also be registered with an explicit name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

LABEL_PREFIXES = ("GE", "LLM")
LABEL_SCHEMA = "mohh-run-label-1"
_PATTERN = re.compile(r"^(GE|LLM)(\d+)$")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class RunLabel:
    """One labeled run in the catalog."""

    label: str
    kind: str
    run_dir: str
    operator_artifact_id: str = ""
    operator_source_sha256: str = ""

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": LABEL_SCHEMA,
            "label": self.label,
            "kind": self.kind,
            "run_dir": self.run_dir,
            "operator_artifact_id": self.operator_artifact_id,
            "operator_source_sha256": self.operator_source_sha256,
        }

    @classmethod
    def from_payload(cls, payload: object) -> RunLabel:
        if not isinstance(payload, dict) or payload.get("schema") != LABEL_SCHEMA:
            raise ValueError("run label file has an invalid schema")
        label = payload.get("label")
        kind = payload.get("kind")
        run_dir = payload.get("run_dir")
        if not isinstance(label, str) or not isinstance(kind, str):
            raise ValueError("run label identity is invalid")
        if kind not in ("ge", "llamea") or not isinstance(run_dir, str):
            raise ValueError("run label kind or directory is invalid")
        return cls(
            label,
            kind,
            run_dir,
            str(payload.get("operator_artifact_id") or ""),
            str(payload.get("operator_source_sha256") or ""),
        )


def normalize_label(label: str) -> str:
    """Validate a free-form run name and return its canonical form."""
    if not isinstance(label, str) or not _NAME.match(label.strip()):
        raise ValueError(
            f"invalid run label {label!r}; use letters, digits, '.', '_' or '-'"
        )
    return label.strip().upper()


def catalog(root: Path) -> dict[str, RunLabel]:
    """Read every labeled run under ``root`` keyed by label."""
    entries: dict[str, RunLabel] = {}
    for folder in _folders(root):
        path = root / folder / "label.json"
        if not path.is_file():
            continue
        try:
            entry = RunLabel.from_payload(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, OSError):
            continue
        entries[entry.label] = entry
    return entries


def resolve_label(root: Path, label: str) -> RunLabel:
    """Look up one label, failing with the available labels when absent."""
    entries = catalog(root)
    key = normalize_label(label)
    if key not in entries:
        available = ", ".join(sorted(entries)) or "none"
        raise ValueError(f"unknown run label {label!r}; available: {available}")
    return entries[key]


def _folders(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(item.name for item in root.iterdir() if item.is_dir())
