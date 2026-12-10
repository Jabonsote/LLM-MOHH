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
from typing import Sequence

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


def parse_label(label: str) -> tuple[str, int | None]:
    """Split ``GE3`` into prefix and suffix; free names have no numeric suffix."""
    name = normalize_label(label)
    match = _PATTERN.match(name)
    if match is None:
        return name, None
    return match.group(1), int(match.group(2))


def normalize_label(label: str) -> str:
    """Validate a free-form run name and return its canonical form."""
    if not isinstance(label, str) or not _NAME.match(label.strip()):
        raise ValueError(
            f"invalid run label {label!r}; use letters, digits, '.', '_' or '-'"
        )
    return label.strip().upper()


def next_label(root: Path, prefix: str) -> str:
    """Return the next free ``PREFIX<N>`` label for the catalog directory."""
    if prefix not in LABEL_PREFIXES:
        raise ValueError(f"unsupported label prefix {prefix!r}")
    used = [
        int(match.group(2))
        for item in _folders(root)
        if (match := _PATTERN.match(item)) and match.group(1) == prefix
    ]
    return f"{prefix}{max(used, default=0) + 1}"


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


def register_run(
    root: Path,
    run_dir: Path,
    kind: str,
    name: str | None = None,
) -> RunLabel:
    """Register a finished run under ``name`` or the next ``GE/LLM`` label."""
    prefix = "GE" if kind == "ge" else "LLM"
    label = normalize_label(name) if name else next_label(root, prefix)
    entry = RunLabel(
        label,
        kind,
        str(run_dir.resolve()),
        *best_operator(run_dir),
    )
    folder = root / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "label.json"
    if (
        path.exists()
        and RunLabel.from_payload(json.loads(path.read_text(encoding="utf-8"))) != entry
    ):
        raise ValueError(f"run label {label} already identifies another run")
    path.write_text(json.dumps(entry.to_payload(), indent=2) + "\n", encoding="utf-8")
    return entry


def best_operator(run_dir: Path) -> tuple[str, str]:
    """Return ``(artifact_id, source_sha256)`` of a run's best operator.

    GE runs publish representatives in ``run.json``; LLaMEA runs report the
    incumbent artifact in ``llamea-result.json``.
    """
    for result_file in run_dir.rglob("llamea-result.json"):
        payload = json.loads(result_file.read_text(encoding="utf-8"))
        artifact = str(payload.get("incumbent_sha256") or "")
        return artifact, ""
    run_file = run_dir / "run.json"
    if run_file.is_file():
        payload = json.loads(run_file.read_text(encoding="utf-8"))
        artifacts = payload.get("result", {}).get("operator_artifacts", {})
        record = artifacts.get("Best", {})
        return str(record.get("operator_artifact_id") or ""), ""
    return "", ""


def labeled_roots(root: Path, labels: Sequence[str]) -> tuple[tuple[str, Path], ...]:
    """Resolve catalog labels to their operator directories, in order."""
    return tuple((label, Path(resolve_label(root, label).run_dir)) for label in labels)


def _folders(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(item.name for item in root.iterdir() if item.is_dir())
