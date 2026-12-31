"""Live final-evaluation summary without event replay on the worker path."""

import json
import os
from contextlib import suppress
from pathlib import Path
from threading import Lock
from time import monotonic, time
from typing import Any

from mohh.core.storage import replace_text

try:
    import fcntl
except ImportError:  # pragma: no cover - Slurm runs on Linux
    fcntl = None  # type: ignore[assignment]


class FinalProgress:
    def __init__(self, directory: Path, pending: int, reused: int, workers: int):
        root = directory.parents[2] if directory.parent.name == "runs" else directory
        configured_path = os.environ.get("MOHH_FINAL_PROGRESS_PATH")
        self.path = Path(configured_path) if configured_path else root / "progress.txt"
        self.global_total = int(os.environ.get("MOHH_FINAL_PROGRESS_TOTAL", "0"))
        self.global_workers = int(
            os.environ.get("MOHH_FINAL_PROGRESS_WORKERS", str(workers))
        )
        self.progress_shard = os.environ.get("MOHH_FINAL_PROGRESS_SHARD", "local")
        self.progress_shard_count = int(
            os.environ.get("MOHH_FINAL_PROGRESS_SHARD_COUNT", "0")
        )
        self.global_reused = int(os.environ.get("MOHH_FINAL_PROGRESS_REUSED", "0"))
        self.instance_totals = self._parse_instance_totals(
            os.environ.get("MOHH_FINAL_PROGRESS_INSTANCE_TOTALS", "")
        )
        self.evaluator_totals = self._parse_instance_totals(
            os.environ.get("MOHH_FINAL_PROGRESS_EVALUATOR_TOTALS", "")
        )
        self.global_state = self.path.with_name(".progress-state.json")
        self.global_lock = self.path.with_name(".progress.lock")
        self.is_global = configured_path is not None
        self.total = pending + reused
        self.reused = reused
        self.workers = min(pending, workers)
        self.done = self.failed = 0
        self.evaluators = {
            name: {"total": total, "completed": 0, "failed": 0}
            for name, total in self.evaluator_totals.items()
        }
        self.last_error: str | None = None
        self.active = self.workers
        self.active_task: str | None = None
        self.last_completed_task: str | None = None
        self.last_completed_seconds: float | None = None
        self.slowest_task: str | None = None
        self.slowest_seconds: float | None = None
        self.last_persist_seconds: float | None = None
        self.slowest_persist_task: str | None = None
        self.slowest_persist_seconds: float | None = None
        self.lock = Lock()
        self.started = self.last = monotonic()
        if self.is_global:
            self._global_update(0, False, initialize=True)
        self.publish("RUNNING" if pending else "COMPLETE")

    def record(
        self,
        *,
        count: int = 1,
        failed: bool = False,
        error: str | None = None,
        active: int | None = None,
        instance_id: str | None = None,
        evaluator_id: str | None = None,
        completed_task: str | None = None,
        elapsed_seconds: float | None = None,
        persistence_seconds: float | None = None,
    ) -> None:
        with self.lock:
            if active is not None:
                self.active = max(int(active), 0)
            self.failed += count if failed else 0
            self.done += 0 if failed else count
            if evaluator_id:
                evaluator = self.evaluators.setdefault(
                    evaluator_id,
                    {"total": 0, "completed": 0, "failed": 0},
                )
                evaluator["failed" if failed else "completed"] += count
            if completed_task and elapsed_seconds is not None and not failed:
                self.last_completed_task = completed_task
                self.last_completed_seconds = float(elapsed_seconds)
                if (
                    self.slowest_seconds is None
                    or elapsed_seconds > self.slowest_seconds
                ):
                    self.slowest_task = completed_task
                    self.slowest_seconds = float(elapsed_seconds)
            if persistence_seconds is not None and not failed:
                self.last_persist_seconds = float(persistence_seconds)
                if (
                    self.slowest_persist_seconds is None
                    or persistence_seconds > self.slowest_persist_seconds
                ):
                    self.slowest_persist_task = completed_task
                    self.slowest_persist_seconds = float(persistence_seconds)
            if self.is_global:
                self._global_update(
                    count,
                    failed,
                    error=error,
                    instance_id=instance_id,
                    evaluator_id=evaluator_id,
                    completed_task=completed_task,
                    elapsed_seconds=elapsed_seconds,
                    persistence_seconds=persistence_seconds,
                )
            elif error:
                self.last_error = error
            if monotonic() - self.last >= 10:
                self.publish("RUNNING")

    def heartbeat(self, active: int, task: str | None = None) -> None:
        """Publish liveness while workers are inside a long cell."""
        with self.lock:
            self.active = max(int(active), 0)
            self.active_task = task
            if self.is_global:
                self._global_update(0, False, active=self.active, active_task=task)
            self.publish("RUNNING")

    def publish(self, phase: str) -> None:
        self.last = monotonic()
        elapsed = self.last - self.started
        completed = self.reused + self.done
        remaining = self.total - completed
        percent = 100 * completed / self.total if self.total else 100
        eta = (
            f"{elapsed * remaining / self.done / 60:.1f} min"
            if self.done and not self.failed
            else "-"
        )
        with suppress(OSError):
            if self.is_global:
                self._publish_global(phase)
                return
            text = (
                f"MOHH | FINAL MOEA EVALUATION | {phase}\n"
                f"Completed   {completed:,} / {self.total:,} cells "
                f"({percent:.2f}%)\n"
                f"Remaining   {remaining:,}   Failed {self.failed} "
                f"  Reused {self.reused}\n"
                f"Workers     {self.workers}   Active {self.active}   "
                f"Elapsed {elapsed / 60:.1f} min "
                f"  ETA {eta}\n"
                + (f"Active task {self.active_task}\n" if self.active_task else "")
                + self._evaluator_lines(self.evaluators)
                + (
                    f"Last completed {self.last_completed_task} "
                    f"({self.last_completed_seconds:.1f}s)\n"
                    if (
                        self.last_completed_task
                        and self.last_completed_seconds is not None
                    )
                    else ""
                )
                + (
                    f"Slowest cell {self.slowest_task} "
                    f"({self.slowest_seconds:.1f}s)\n"
                    if self.slowest_task and self.slowest_seconds is not None
                    else ""
                )
                + (
                    f"Last persist {self.last_persist_seconds:.1f}s\n"
                    if self.last_persist_seconds is not None
                    else ""
                )
                + (
                    f"Slowest persist {self.slowest_persist_task} "
                    f"({self.slowest_persist_seconds:.1f}s)\n"
                    if self.slowest_persist_task
                    and self.slowest_persist_seconds is not None
                    else ""
                )
                + (f"Last error  {self.last_error}\n" if self.last_error else "")
            )
            replace_text(self.path, text)

    @staticmethod
    def _parse_instance_totals(raw: str) -> dict[str, int]:
        totals: dict[str, int] = {}
        for item in raw.split(";"):
            if "=" not in item:
                continue
            name, value = item.rsplit("=", 1)
            try:
                totals[name] = int(value)
            except ValueError:
                continue
        return totals

    @staticmethod
    def _evaluator_lines(evaluators: dict[str, dict[str, int]]) -> str:
        if not evaluators:
            return ""
        return "MOEA progress\n" + "".join(
            f"  {name:<12} {item['completed']:,}/{item['total']:,}"
            f" failed {item['failed']}\n"
            for name, item in sorted(evaluators.items())
        )

    def _global_update(  # noqa: C901
        self,
        count: int,
        failed: bool,
        *,
        initialize: bool = False,
        error: str | None = None,
        active: int | None = None,
        active_task: str | None = None,
        instance_id: str | None = None,
        evaluator_id: str | None = None,
        completed_task: str | None = None,
        elapsed_seconds: float | None = None,
        persistence_seconds: float | None = None,
    ) -> None:
        """Update one shared progress state under a filesystem lock."""
        if fcntl is None:
            return
        state: dict[str, Any]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.global_lock.open("a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                if initialize and not self.global_state.exists():
                    state = {
                        "total": self.global_total,
                        "done": self.global_reused,
                        "reused": self.global_reused,
                        "failed": 0,
                        "started": time(),
                        "workers": self.global_workers,
                        "active": self.global_workers,
                        "active_task": None,
                        "shards": {
                            str(index): {"active": 0, "task": None}
                            for index in range(self.progress_shard_count)
                        },
                        "last_completed_task": None,
                        "last_completed_seconds": None,
                        "slowest_task": None,
                        "slowest_seconds": None,
                        "last_persist_seconds": None,
                        "slowest_persist_task": None,
                        "slowest_persist_seconds": None,
                        "instances": {
                            name: {"total": total, "completed": 0, "failed": 0}
                            for name, total in self.instance_totals.items()
                        },
                        "evaluators": {
                            name: {"total": total, "completed": 0, "failed": 0}
                            for name, total in self.evaluator_totals.items()
                        },
                        "last_error": None,
                    }
                elif self.global_state.exists():
                    state = json.loads(self.global_state.read_text(encoding="utf-8"))
                else:
                    state = {
                        "total": self.global_total,
                        "done": 0,
                        "failed": 0,
                        "started": time(),
                        "workers": self.global_workers,
                        "active": self.global_workers,
                        "active_task": None,
                        "shards": {
                            str(index): {"active": 0, "task": None}
                            for index in range(self.progress_shard_count)
                        },
                        "last_completed_task": None,
                        "last_completed_seconds": None,
                        "slowest_task": None,
                        "slowest_seconds": None,
                        "last_persist_seconds": None,
                        "slowest_persist_task": None,
                        "slowest_persist_seconds": None,
                        "instances": {
                            name: {"total": total, "completed": 0, "failed": 0}
                            for name, total in self.instance_totals.items()
                        },
                        "evaluators": {
                            name: {"total": total, "completed": 0, "failed": 0}
                            for name, total in self.evaluator_totals.items()
                        },
                        "last_error": None,
                    }
                persisted_reused = int(state.get("reused", 0))
                if self.global_reused > persisted_reused:
                    state["done"] += self.global_reused - persisted_reused
                    state["reused"] = self.global_reused
                if not initialize:
                    state["done"] += 0 if failed else count
                    state["failed"] += count if failed else 0
                    if instance_id:
                        instances = state.setdefault("instances", {})
                        item = instances.setdefault(
                            instance_id,
                            {"total": 0, "completed": 0, "failed": 0},
                        )
                        item["failed" if failed else "completed"] += count
                    if evaluator_id:
                        evaluators = state.setdefault("evaluators", {})
                        item = evaluators.setdefault(
                            evaluator_id,
                            {"total": 0, "completed": 0, "failed": 0},
                        )
                        item["failed" if failed else "completed"] += count
                if error:
                    state["last_error"] = error
                if active is not None:
                    state["active_task"] = active_task
                    state.setdefault("shards", {})[self.progress_shard] = {
                        "active": max(int(active), 0),
                        "task": active_task,
                    }
                    state["active"] = sum(
                        int(details.get("active", 0))
                        for details in state["shards"].values()
                    )
                if completed_task and elapsed_seconds is not None and not failed:
                    state["last_completed_task"] = completed_task
                    state["last_completed_seconds"] = float(elapsed_seconds)
                    if (
                        state.get("slowest_seconds") is None
                        or elapsed_seconds > float(state["slowest_seconds"])
                    ):
                        state["slowest_task"] = completed_task
                        state["slowest_seconds"] = float(elapsed_seconds)
                if persistence_seconds is not None and not failed:
                    state["last_persist_seconds"] = float(persistence_seconds)
                    if (
                        state.get("slowest_persist_seconds") is None
                        or persistence_seconds
                        > float(state["slowest_persist_seconds"])
                    ):
                        state["slowest_persist_task"] = completed_task
                        state["slowest_persist_seconds"] = float(persistence_seconds)
                replace_text(self.global_state, json.dumps(state, sort_keys=True))
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _publish_global(self, phase: str) -> None:
        if not self.global_state.exists():
            return
        with self.global_lock.open("a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                state: dict[str, Any] = json.loads(
                    self.global_state.read_text(encoding="utf-8")
                )
                total = int(state["total"])
                done = int(state["done"])
                failed = int(state["failed"])
                last_error = state.get("last_error")
                active = int(state.get("active", state["workers"]))
                active_task = state.get("active_task")
                last_completed_task = state.get("last_completed_task")
                last_completed_seconds = state.get("last_completed_seconds")
                slowest_task = state.get("slowest_task")
                slowest_seconds = state.get("slowest_seconds")
                last_persist_seconds = state.get("last_persist_seconds")
                slowest_persist_task = state.get("slowest_persist_task")
                slowest_persist_seconds = state.get("slowest_persist_seconds")
                instances = state.get("instances", {})
                terminal = min(done + failed, total)
                remaining = max(total - terminal, 0)
                active = sum(
                    int(details.get("active", 0))
                    for details in state.get("shards", {}).values()
                )
                queued = max(remaining - active, 0)
                elapsed = max(time() - float(state["started"]), 0.0)
                percent = 100 * terminal / total if total else 100
                processed = max(terminal - int(state.get("reused", 0)), 0)
                eta = (
                    f"{elapsed * remaining / processed / 60:.1f} min"
                    if processed
                    else "-"
                )
                status = "FAILED" if phase == "FAILED" else (
                    "COMPLETE" if terminal == total else "RUNNING"
                )
                shard_lines = "".join(
                    f"Shard {name}    Active {int(details.get('active', 0))}"
                    + (
                        f"   Task {details['task']}"
                        if details.get("task")
                        else ""
                    )
                    + "\n"
                    for name, details in sorted(
                        state.get("shards", {}).items(),
                        key=lambda item: str(item[0]),
                    )
                )
                replace_text(
                    self.path,
                    (
                        f"MOHH | FINAL MOEA EVALUATION | {status}\n"
                        f"Completed   {terminal:,} / {total:,} cells ({percent:.2f}%)\n"
                        f"Remaining   {remaining:,}   Failed {failed}\n"
                        f"Workers     {state['workers']}   Active {active}   "
                        f"Queued {queued}   "
                        f"Elapsed {elapsed / 60:.1f} min "
                        f" ETA {eta}\n"
                        + shard_lines
                        + self._evaluator_lines(state.get("evaluators", {}))
                        + (f"Active task {active_task}\n" if active_task else "")
                        + (
                            f"Last completed {last_completed_task} "
                            f"({float(last_completed_seconds):.1f}s)\n"
                            if (
                                last_completed_task
                                and last_completed_seconds is not None
                            )
                            else ""
                        )
                        + (
                            f"Slowest cell {slowest_task} "
                            f"({float(slowest_seconds):.1f}s)\n"
                            if slowest_task and slowest_seconds is not None
                            else ""
                        )
                        + (
                            f"Last persist {float(last_persist_seconds):.1f}s\n"
                            if last_persist_seconds is not None
                            else ""
                        )
                        + (
                            f"Slowest persist {slowest_persist_task} "
                            f"({float(slowest_persist_seconds):.1f}s)\n"
                            if slowest_persist_task
                            and slowest_persist_seconds is not None
                            else ""
                        )
                        + (f"Last error  {last_error}\n" if last_error else "")
                    ),
                )
                replace_text(
                    self.path.with_name("progress-by-instance.json"),
                    json.dumps(
                        {
                            "schema": "mohh-final-progress-by-instance-1",
                            "total": total,
                            "completed": done,
                            "failed": failed,
                            "instances": instances,
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                )
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
