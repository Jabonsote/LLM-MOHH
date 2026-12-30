"""Small shared-filesystem queue for non-GE evaluation payloads."""

from __future__ import annotations

import os
import pickle
import shutil
import socket
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

T = TypeVar("T")
ABORT = "ABORT"


class WorkerFailure(RuntimeError):
    """Preserve the type reported by the remote handler."""

    def __init__(self, message: str | dict[str, object], task_index: int):
        if isinstance(message, dict):
            cause_type = message.get("error_type")
            detail = message.get("message")
            host = message.get("worker_host")
            pid = message.get("worker_pid")
            if not isinstance(cause_type, str) or not isinstance(detail, str):
                raise ValueError("invalid structured worker failure")
            self.worker_host = host if isinstance(host, str) else None
            self.worker_pid = pid if type(pid) is int else None
            self.detail = detail[:500]
            super().__init__(f"{cause_type}: {self.detail}")
            self.cause_type = cause_type
        else:
            self.worker_host = None
            self.worker_pid = None
            self.detail = message.partition(":")[1].strip()[:500]
            super().__init__(message)
            self.cause_type = message.partition(":")[0]
        self.task_index = task_index


def _write(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    temporary.write_bytes(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(temporary, path)


def create(root: str | Path, tasks: Sequence[T]) -> None:
    root = Path(root)
    if root.exists():
        raise FileExistsError(root)
    for name in ("pending", "claims", "done", "failed"):
        (root / name).mkdir(parents=True)
    for index, task in enumerate(tasks):
        _write(root / "pending" / f"{index:06d}.pkl", task)
    (root / "READY").touch()


def cleanup_completed(
    root: str | Path,
    timeout: float = 10.0,
    *,
    expected_consumers: int | None = None,
) -> bool:
    """Remove a successful queue after its worker has stopped consuming it."""
    root = Path(root)
    deadline = time.monotonic() + timeout
    while True:
        claims = (root / "claims").exists() and any((root / "claims").iterdir())
        stopped = root / "stopped"
        consumers_stopped = (
            (root / "STOPPED").exists()
            if expected_consumers is None
            else stopped.exists()
            and sum(marker.is_file() for marker in stopped.iterdir())
            >= expected_consumers
        )
        if not claims and consumers_stopped:
            break
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    shutil.rmtree(root, ignore_errors=True)
    return not root.exists()


def consume(root: str | Path, handler: Callable[[T], object]) -> int:  # noqa: C901
    root = Path(root)
    while not (root / "READY").exists():
        time.sleep(0.1)
    ran = 0
    task_paths = sorted((root / "pending").glob("*.pkl"))
    total = len(task_paths)
    cursor = 0
    while True:
        if (root / ABORT).exists():
            return ran
        claimed = None
        for index in range(cursor, total):
            task_path = task_paths[index]
            if (root / "done" / task_path.name).exists() or (
                root / "failed" / task_path.name
            ).exists():
                continue
            claim = root / "claims" / task_path.stem
            try:
                claim.mkdir()
            except FileExistsError:
                continue
            claimed = (task_path, claim)
            cursor = index + 1
            break
        if claimed is None:
            if (root / ABORT).exists():
                return ran
            claims = list((root / "claims").iterdir())
            done = list((root / "done").glob("*.pkl"))
            failed = list((root / "failed").glob("*.pkl"))
            if len(done) + len(failed) >= total and not claims:
                return ran
            time.sleep(0.2)
            continue
        task_path, claim = claimed
        # Another worker may have finished between our scan and mkdir.
        if (root / "done" / task_path.name).exists():
            claim.rmdir()
            continue
        try:
            if (root / ABORT).exists():
                return ran
            result = handler(pickle.loads(task_path.read_bytes()))
            _write(root / "done" / task_path.name, result)
            ran += 1
        except Exception as error:  # noqa: BLE001
            _write(
                root / "failed" / task_path.name,
                {
                    "error_type": type(error).__name__,
                    "message": str(error)[:500],
                    "worker_host": socket.gethostname(),
                    "worker_pid": os.getpid(),
                },
            )
            (root / ABORT).touch(exist_ok=True)
            shutil.rmtree(claim, ignore_errors=True)
            return ran
        shutil.rmtree(claim, ignore_errors=True)


def wait(
    root: str | Path,
    expected: int,
    timeout: float = 86400.0,
    *,
    idle_timeout: float | None = None,
) -> list[T]:
    root = Path(root)
    last_progress = time.monotonic()
    deadline = last_progress + timeout
    completed = 0
    while True:
        failed = list((root / "failed").glob("*.pkl"))
        if failed:
            (root / ABORT).touch(exist_ok=True)
            failed.sort()
            for pending in (root / "pending").glob("*.pkl"):
                pending.unlink()
            raise WorkerFailure(
                pickle.loads(failed[0].read_bytes()), int(failed[0].stem)
            )
        done = sorted((root / "done").glob("*.pkl"))
        if len(done) == expected:
            return [pickle.loads(path.read_bytes()) for path in done]
        now = time.monotonic()
        if len(done) > completed:
            completed = len(done)
            last_progress = now
        if now >= deadline or (
            idle_timeout is not None and now - last_progress >= idle_timeout
        ):
            (root / ABORT).touch(exist_ok=True)
            raise TimeoutError(f"distributed queue timed out: {root}")
        time.sleep(0.2)
