"""Durable, low-contention progress accounting for LLaMEA evaluations."""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from mohh.core.storage import json_bytes, replace_bytes

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl
    fcntl = None  # type: ignore[assignment]

_WORKER_HOST = socket.gethostname()


def record_progress_event(
    path: str | Path | None,
    *,
    candidate_id: str,
    instance_id: str,
    status: str,
    objective_evaluations: int | None = None,
    elapsed_seconds: float | None = None,
    elapsed_scope: str = "cell",
    total_cell_seconds: float | None = None,
    adapter_setup_seconds: float | None = None,
    solve_seconds: float | None = None,
    seed: int | None = None,
    error: str | None = None,
    cache_hit: bool = False,
    evaluator_id: str | None = None,
    repetition: int | None = None,
    budget_id: str | None = None,
    retry_number: int | None = None,
    candidate_ids: tuple[str, ...] = (),
    retry_stage: str = "evaluation",
    error_detail: str | None = None,
    worker_task_index: int | None = None,
    failure_origin_task_index: int | None = None,
    failure_worker_host: str | None = None,
    failure_worker_pid: int | None = None,
) -> None:
    """Append one atomic progress event without affecting evaluation state."""
    record_progress_events(
        path,
        (
            {
                "candidate_id": candidate_id,
                "instance_id": instance_id,
                "status": status,
                "objective_evaluations": objective_evaluations,
                "elapsed_seconds": elapsed_seconds,
                "elapsed_scope": elapsed_scope,
                "total_cell_seconds": total_cell_seconds,
                "adapter_setup_seconds": adapter_setup_seconds,
                "solve_seconds": solve_seconds,
                "seed": seed,
                "error": error,
                "error_detail": error_detail,
                "cache_hit": cache_hit,
                "evaluator_id": evaluator_id,
                "repetition": repetition,
                "budget_id": budget_id,
                "retry_number": retry_number,
                "candidate_ids": candidate_ids,
                "retry_stage": retry_stage,
                "worker_task_index": worker_task_index,
                "failure_origin_task_index": failure_origin_task_index,
                "failure_worker_host": failure_worker_host,
                "failure_worker_pid": failure_worker_pid,
            },
        ),
    )


def record_progress_events(
    path: str | Path | None, events: Iterable[Mapping[str, object]]
) -> None:
    """Append ordered progress events under one open, lock and write."""
    if path is None:
        return
    lines = []
    for fields in events:
        status = fields.get("status")
        if status not in {
            "started",
            "completed",
            "persisted",
            "failed",
            "cache_hit",
            "retry",
        }:
            raise ValueError(f"unsupported evaluation progress status: {status}")
        event = {
            "schema": "llamea-evaluation-progress-1",
            "event_id": uuid.uuid4().hex,
            "timestamp": time.time(),
            "pid": os.getpid(),
            "candidate_id": fields["candidate_id"],
            "instance_id": fields["instance_id"],
            "status": status,
            "objective_evaluations": fields.get("objective_evaluations"),
            "elapsed_seconds": fields.get("elapsed_seconds"),
            "elapsed_scope": fields.get("elapsed_scope", "cell"),
            "adapter_setup_seconds": fields.get("adapter_setup_seconds"),
            "solve_seconds": fields.get("solve_seconds"),
            "error": fields.get("error"),
            "error_detail": fields.get("error_detail"),
            "cache_hit": fields.get("cache_hit", False),
            "evaluator_id": fields.get("evaluator_id"),
            "repetition": fields.get("repetition"),
            "budget_id": fields.get("budget_id"),
            "retry_number": fields.get("retry_number"),
            "candidate_ids": fields.get("candidate_ids", ()),
            "retry_stage": fields.get("retry_stage", "evaluation"),
            "operator_id": fields.get("operator_id"),
            "operator_artifact_id": fields.get("operator_artifact_id"),
            "seed": fields.get("seed"),
            "sampling_seed": fields.get("sampling_seed"),
            "group_id": fields.get("group_id"),
            "cpu_seconds": fields.get("cpu_seconds"),
            "worker_host": _WORKER_HOST,
            "worker_task_index": fields.get("worker_task_index"),
            "failure_origin_task_index": fields.get("failure_origin_task_index"),
            "failure_worker_host": fields.get("failure_worker_host"),
            "failure_worker_pid": fields.get("failure_worker_pid"),
            "serialization_seconds": fields.get("serialization_seconds"),
            "artifact_write_seconds": fields.get("artifact_write_seconds"),
            "total_cell_seconds": fields.get("total_cell_seconds"),
        }
        lines.append(json_bytes(event, ensure_ascii=True, sort_keys=False))
    if not lines:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(target, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o644)
    try:
        if fcntl is not None:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        remaining = memoryview(b"".join(lines))
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("could not append evaluation progress events")
            remaining = remaining[written:]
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
    projection = ProgressProjection()
    projection.update(events)
    return projection.snapshot()


class ProgressProjection:
    """Coordinator-local projection, rebuilt once on restart."""

    def __init__(self) -> None:
        self.cells: dict[tuple[str, str, str, int | None, str], dict[str, Any]] = {}
        self._operator_counts: dict[str, list[int]] = {}
        self.offset = 0
        self.publications = 0
        self.totals = dict.fromkeys(
            (
                "cells",
                "completed",
                "running",
                "failed",
                "cached",
                "attempts",
                "objective_evaluations",
                "evaluation_retries",
                "behavior_profile_retries",
            ),
            0,
        )

    def refresh(self, path: Path, *, final: bool = False) -> Path:
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if (
                getattr(self, "identity", identity) != identity
                or stat.st_size < self.offset
            ):
                self.cells.clear()
                self._operator_counts.clear()
                self.offset = self.publications = 0
                self.totals = dict.fromkeys(self.totals, 0)
            self.identity = identity
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                finally:
                    self.offset = stream.tell()
                if (
                    isinstance(event, dict)
                    and event.get("schema") == "llamea-evaluation-progress-1"
                ):
                    self.update((event,))
        self.publications += 1
        target = path.with_suffix(".json")
        replace_bytes(
            path.with_suffix(".totals.json"),
            json_bytes(
                {"totals": self.totals, "updated_at": time.time()},
                ensure_ascii=True,
                sort_keys=False,
                compact=False,
            ),
        )
        # Geometric snapshots bound cumulative matrix writes.
        if final or self.publications & (self.publications - 1) == 0:
            replace_bytes(
                target,
                json_bytes(self.snapshot(), ensure_ascii=True, compact=False),
            )
        return target

    def update(self, events: Iterable[Mapping[str, Any]]) -> None:  # noqa: C901
        cells = self.cells
        for event in events:
            if event.get("status") == "retry":
                retry_total = (
                    "behavior_profile_retries"
                    if event.get("retry_stage") == "behavior-profile"
                    else "evaluation_retries"
                )
                self.totals[retry_total] += 1
                continue
            candidate_id = str(event.get("candidate_id", ""))
            instance_id = str(event.get("instance_id", ""))
            if not candidate_id or not instance_id:
                continue
            repetition = event.get("repetition")
            key = (
                candidate_id,
                instance_id,
                str(event.get("evaluator_id") or ""),
                repetition if type(repetition) is int else None,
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
                    "serialization_seconds": None,
                    "artifact_write_seconds": None,
                    "total_cell_seconds": None,
                    "error": None,
                    "error_detail": None,
                    "worker_task_index": None,
                    "failure_origin_task_index": None,
                    "failure_worker_host": None,
                    "failure_worker_pid": None,
                    "updated_at": None,
                },
            )
            candidate_id = cell["candidate_id"]
            counts = self._operator_counts.setdefault(candidate_id, [0, 0])
            if cell["status"] == "pending":
                counts[1] += 1
            was_done = cell["status"] in ("completed", "cached")
            if was_done:
                counts[0] -= 1
            previous = cell["status"]
            if previous in self.totals:
                self.totals[previous] -= 1
            for field in ("attempts", "objective_evaluations"):
                self.totals[field] -= cell[field]
            _apply_event(cell, event)
            if cell["status"] in ("completed", "cached"):
                counts[0] += 1
            if cell["status"] in self.totals:
                self.totals[cell["status"]] += 1
            for field in ("attempts", "objective_evaluations"):
                self.totals[field] += cell[field]
            self.totals["cells"] = len(cells)

    def snapshot(self) -> dict[str, Any]:
        cells = self.cells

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
            lambda: {
                "instances": 0,
                "completed": 0,
                "running": 0,
                "failed": 0,
                "cached": 0,
            }
        )
        for cell in ordered_cells:
            summary = operators[cell["candidate_id"]]
            summary["instances"] += 1
            status = cell["status"]
            if status in summary:
                summary[status] += 1
        totals = self.totals.copy()
        return {
            "schema": "llamea-evaluation-progress-snapshot-1",
            "updated_at": time.time(),
            "totals": totals,
            "operators": dict(sorted(operators.items())),
            "cells": ordered_cells,
        }

    def operator_progress(self, candidate_id: str) -> tuple[int, int]:
        """Return completed/total counts without reparsing the snapshot file."""
        done, total = self._operator_counts.get(candidate_id, (0, 0))
        return done, total


def write_progress_snapshot(
    events_path: str | Path, snapshot_path: str | Path | None = None
) -> Path:
    """Materialize the matrix next to the event log using an atomic replace."""
    source = Path(events_path)
    target = Path(snapshot_path) if snapshot_path else source.with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    snapshot = progress_snapshot(read_progress_events(source))
    replace_bytes(
        target,
        json_bytes(snapshot, indent=2, ensure_ascii=True),
    )
    return target


def _snapshot_path(events_path: Path) -> Path:
    return events_path.with_suffix(".json")


def _apply_event(  # noqa: C901 - projects one event into a cell
    cell: dict[str, Any], event: Mapping[str, Any]
) -> None:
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
        for field in (
            "error",
            "error_detail",
            "elapsed_scope",
            "worker_task_index",
            "failure_origin_task_index",
            "failure_worker_host",
            "failure_worker_pid",
        ):
            if event.get(field) is not None:
                cell[field] = event[field]
    evaluations = event.get("objective_evaluations")
    if isinstance(evaluations, int):
        cell["objective_evaluations"] += evaluations
    if isinstance(event.get("elapsed_seconds"), (int, float)):
        cell["elapsed_seconds"] = event["elapsed_seconds"]
    for field in (
        "serialization_seconds",
        "artifact_write_seconds",
        "total_cell_seconds",
    ):
        if isinstance(event.get(field), (int, float)):
            cell[field] = event[field]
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
