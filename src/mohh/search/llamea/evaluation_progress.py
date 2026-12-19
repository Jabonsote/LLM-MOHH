"""Durable, low-contention progress accounting for LLaMEA evaluations."""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from mohh.core.storage import replace_text

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl
    fcntl = None  # type: ignore[assignment]


def record_progress_event(
    path: str | Path | None,
    *,
    candidate_id: str,
    instance_id: str,
    status: str,
    objective_evaluations: int | None = None,
    elapsed_seconds: float | None = None,
    error: str | None = None,
    cache_hit: bool = False,
    evaluator_id: str | None = None,
    repetition: int | None = None,
    budget_id: str | None = None,
) -> None:
    """Append one atomic progress event without affecting evaluation state."""
    if path is None:
        return
    if status not in {"started", "completed", "failed", "cache_hit"}:
        raise ValueError(f"unsupported evaluation progress status: {status}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "schema": "llamea-evaluation-progress-1",
        "event_id": uuid.uuid4().hex,
        "timestamp": time.time(),
        "pid": os.getpid(),
        "candidate_id": candidate_id,
        "instance_id": instance_id,
        "status": status,
        "objective_evaluations": objective_evaluations,
        "elapsed_seconds": elapsed_seconds,
        "error": error,
        "cache_hit": cache_hit,
        "evaluator_id": evaluator_id,
        "repetition": repetition,
        "budget_id": budget_id,
    }
    line = (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")
    descriptor = os.open(target, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o644)
    try:
        if fcntl is not None:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        os.write(descriptor, line)
    finally:
        if fcntl is not None:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def read_progress_events(path: str | Path) -> list[dict[str, Any]]:
    """Read valid events, ignoring a truncated final line after interruption."""
    events: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return events
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("schema") == "llamea-evaluation-progress-1":
            events.append(event)
    return events


def progress_snapshot(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Build an operator-by-instance matrix from the append-only event log."""
    cells: dict[tuple[str, str, str, int | None, str], dict[str, Any]] = {}
    for event in events:
        candidate_id = str(event.get("candidate_id", ""))
        instance_id = str(event.get("instance_id", ""))
        if not candidate_id or not instance_id:
            continue
        key = (
            candidate_id,
            instance_id,
            str(event.get("evaluator_id") or ""),
            event.get("repetition"),
            str(event.get("budget_id") or ""),
        )
        cell = cells.setdefault(
            key,
            {
                "candidate_id": candidate_id,
                "instance_id": instance_id,
                "evaluator_id": event.get("evaluator_id"),
                "repetition": event.get("repetition"),
                "budget_id": event.get("budget_id"),
                "status": "pending",
                "attempts": 0,
                "completed": 0,
                "failures": 0,
                "cache_hits": 0,
                "objective_evaluations": 0,
                "elapsed_seconds": None,
                "updated_at": None,
            },
        )
        _apply_event(cell, event)

    ordered_cells = sorted(
        cells.values(),
        key=lambda item: (
            item["candidate_id"],
            item["instance_id"],
            item.get("evaluator_id") or "",
            item.get("repetition") if item.get("repetition") is not None else -1,
            item.get("budget_id") or "",
        ),
    )
    operators: dict[str, dict[str, int]] = defaultdict(
        lambda: {"instances": 0, "completed": 0, "running": 0, "failed": 0, "cached": 0}
    )
    for cell in ordered_cells:
        summary = operators[cell["candidate_id"]]
        summary["instances"] += 1
        status = cell["status"]
        if status in summary:
            summary[status] += 1
    totals = {
        "cells": len(ordered_cells),
        "completed": sum(item["status"] == "completed" for item in ordered_cells),
        "running": sum(item["status"] == "running" for item in ordered_cells),
        "failed": sum(item["status"] == "failed" for item in ordered_cells),
        "cached": sum(item["status"] == "cached" for item in ordered_cells),
        "attempts": sum(item["attempts"] for item in ordered_cells),
        "objective_evaluations": sum(
            item["objective_evaluations"] for item in ordered_cells
        ),
    }
    return {
        "schema": "llamea-evaluation-progress-snapshot-1",
        "updated_at": time.time(),
        "totals": totals,
        "operators": dict(sorted(operators.items())),
        "cells": ordered_cells,
    }


def write_progress_snapshot(
    events_path: str | Path, snapshot_path: str | Path | None = None
) -> Path:
    """Materialize the matrix next to the event log using an atomic replace."""
    source = Path(events_path)
    target = Path(snapshot_path) if snapshot_path else source.with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    snapshot = progress_snapshot(read_progress_events(source))
    replace_text(target, json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
    return target


def _snapshot_path(events_path: Path) -> Path:
    return events_path.with_suffix(".json")


def _apply_event(cell: dict[str, Any], event: Mapping[str, Any]) -> None:
    status = str(event.get("status", ""))
    if status == "started":
        cell["attempts"] += 1
        cell["status"] = "running"
    elif status == "completed":
        cell["completed"] += 1
        cell["status"] = "completed"
    elif status == "cache_hit":
        cell["cache_hits"] += 1
        cell["status"] = "cached"
    elif status == "failed":
        cell["failures"] += 1
        cell["status"] = "failed"
    evaluations = event.get("objective_evaluations")
    if isinstance(evaluations, int):
        cell["objective_evaluations"] += evaluations
    if isinstance(event.get("elapsed_seconds"), (int, float)):
        cell["elapsed_seconds"] = event["elapsed_seconds"]
    cell["updated_at"] = event.get("timestamp")


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--write-snapshot", action="store_true")
    args = parser.parse_args()
    snapshot = progress_snapshot(read_progress_events(args.events))
    if args.write_snapshot:
        path = write_progress_snapshot(args.events)
        print(path)
    else:
        print(json.dumps(snapshot["totals"], sort_keys=True))
        for candidate_id, values in snapshot["operators"].items():
            print(candidate_id, values)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
