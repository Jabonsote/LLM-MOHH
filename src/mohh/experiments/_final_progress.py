"""Live final-evaluation summary without event replay on the worker path."""

import json
import os
from contextlib import suppress
from pathlib import Path
from threading import Lock
from time import monotonic, time

from mohh.core.storage import replace_text

try:
    import fcntl
except ImportError:  # pragma: no cover - Slurm runs on Linux
    fcntl = None


class FinalProgress:
    def __init__(self, directory: Path, pending: int, reused: int, workers: int):
        root = directory.parents[2] if directory.parent.name == "runs" else directory
        configured_path = os.environ.get("MOHH_FINAL_PROGRESS_PATH")
        self.path = Path(configured_path) if configured_path else root / "progress.txt"
        self.global_total = int(os.environ.get("MOHH_FINAL_PROGRESS_TOTAL", "0"))
        self.global_workers = int(
            os.environ.get("MOHH_FINAL_PROGRESS_WORKERS", str(workers))
        )
        self.global_reused = int(os.environ.get("MOHH_FINAL_PROGRESS_REUSED", "0"))
        self.global_state = self.path.with_name(".progress-state.json")
        self.global_lock = self.path.with_name(".progress.lock")
        self.is_global = configured_path is not None
        self.total = pending + reused
        self.reused = reused
        self.workers = min(pending, workers)
        self.done = self.failed = 0
        self.last_error: str | None = None
        self.lock = Lock()
        self.started = self.last = monotonic()
        if self.is_global:
            self._global_update(0, False, initialize=True)
        self.publish("RUNNING" if pending else "COMPLETE")

    def record(
        self, *, count: int = 1, failed: bool = False, error: str | None = None
    ) -> None:
        with self.lock:
            self.failed += count if failed else 0
            self.done += 0 if failed else count
            if self.is_global:
                self._global_update(count, failed, error=error)
            elif error:
                self.last_error = error
            if monotonic() - self.last >= 10:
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
                f"Workers     {self.workers}   Elapsed {elapsed / 60:.1f} min "
                f"  ETA {eta}\n"
                + (f"Last error  {self.last_error}\n" if self.last_error else "")
            )
            replace_text(self.path, text)

    def _global_update(
        self,
        count: int,
        failed: bool,
        *,
        initialize: bool = False,
        error: str | None = None,
    ) -> None:
        """Update one shared progress state under a filesystem lock."""
        if fcntl is None:
            return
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
                        "last_error": None,
                    }
                if not initialize:
                    state["done"] += 0 if failed else count
                    state["failed"] += count if failed else 0
                if error:
                    state["last_error"] = error
                replace_text(self.global_state, json.dumps(state, sort_keys=True))
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _publish_global(self, phase: str) -> None:
        if not self.global_state.exists():
            return
        with self.global_lock.open("a+", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                state = json.loads(self.global_state.read_text(encoding="utf-8"))
                total = int(state["total"])
                done = int(state["done"])
                failed = int(state["failed"])
                last_error = state.get("last_error")
                terminal = min(done + failed, total)
                remaining = max(total - terminal, 0)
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
                replace_text(
                    self.path,
                    (
                        f"MOHH | FINAL MOEA EVALUATION | {status}\n"
                        f"Completed   {terminal:,} / {total:,} cells ({percent:.2f}%)\n"
                        f"Remaining   {remaining:,}   Failed {failed}\n"
                        f"Workers     {state['workers']}   "
                        f"Elapsed {elapsed / 60:.1f} min "
                        f" ETA {eta}\n"
                        + (f"Last error  {last_error}\n" if last_error else "")
                    ),
                )
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
