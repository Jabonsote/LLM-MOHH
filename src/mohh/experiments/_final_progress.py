"""Per-shard live evaluation summary. No event replay on the worker path."""

from contextlib import suppress
from pathlib import Path
from threading import Lock
from time import monotonic

from mohh.core.storage import replace_text


class FinalProgress:
    def __init__(self, directory: Path, pending: int, reused: int, workers: int):
        # Keep one easy-to-find progress file per shard, beside its run tree.
        root = directory.parents[2] if directory.parent.name == "runs" else directory
        self.path = root / "progress.txt"
        self.total = pending + reused
        self.reused = reused
        self.workers = min(pending, workers)
        self.done = self.failed = 0
        self.lock = Lock()
        self.started = self.last = monotonic()
        self.publish("RUNNING" if pending else "COMPLETE")

    def record(self, *, count: int = 1, failed: bool = False) -> None:
        with self.lock:
            self.failed += count if failed else 0
            self.done += 0 if failed else count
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
            text = (
                f"MOHH | FINAL MOEA EVALUATION | {phase}\n"
                f"Completed   {completed:,} / {self.total:,} cells "
                f"({percent:.2f}%)\n"
                f"Remaining   {remaining:,}   Failed {self.failed} "
                f"  Reused {self.reused}\n"
                f"Workers     {self.workers}   Elapsed {elapsed / 60:.1f} min "
                f"  ETA {eta}\n"
            )
            replace_text(self.path, text)
