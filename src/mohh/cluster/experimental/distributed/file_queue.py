"""File-based work queue with atomic claims for shared filesystems.

One queue directory: ``meta.json`` (immutable run description),
``pending/<id>.json`` (immutable tasks), ``claims/<id>/`` (claim markers,
mtime = claim time), ``done/<id>.json`` (published results) and
``failed/<id>.json`` (worker errors).

A claim is ``os.mkdir(claims/<id>)``: exactly one worker wins that race on
any POSIX filesystem, including LUSTRE, with no database or daemon. Results
are published through a temporary sibling plus ``os.replace``, so a reader
never sees a partial document. A claim older than the stale timeout is
renamed away and reclaimed: a crashed worker loses its claim, not the task.
Two workers racing on a stale claim may both run it, which is harmless
because a task fully determines its result.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from mohh.cluster.experimental.distributed.task import MoeaTask, task_from_payload

CLAIM_POLL_INTERVAL = 0.5


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Publish a JSON document atomically through a temporary sibling."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


class QueueDir:
    """One queue directory shared by the coordinator and every worker."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.meta_path = self.root / "meta.json"
        self.pending = self.root / "pending"
        self.claims = self.root / "claims"
        self.done = self.root / "done"
        self.failed = self.root / "failed"
        self._pending_ids: tuple[str, ...] | None = None
        self._cursor = 0

    def create(self, meta: dict[str, Any], tasks: Sequence[MoeaTask]) -> None:
        """Materialize the immutable queue; ``meta.json`` is written last."""
        if self.meta_path.exists():
            raise FileExistsError(f"queue is already initialized: {self.root}")
        for path in (self.pending, self.claims, self.done, self.failed):
            path.mkdir(parents=True, exist_ok=True)
        for task in tasks:
            write_json(self.pending / f"{task.task_id}.json", task.payload())
        self._pending_ids = tuple(sorted(task.task_id for task in tasks))
        self._cursor = 0
        write_json(self.meta_path, meta)

    def wait_ready(self, timeout: float, poll: float = 0.1) -> dict[str, Any]:
        """Wait until the coordinator publishes ``meta.json`` and read it."""
        deadline = time.monotonic() + timeout
        while not self.meta_path.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"queue metadata never appeared in {self.root}")
            time.sleep(poll)
        value: Any = json.loads(self.meta_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("queue metadata must be a JSON object")
        return value

    def pending_ids(self) -> list[str]:
        """Task identities in creation order; pending is immutable."""
        if self._pending_ids is None:
            self._pending_ids = tuple(
                sorted(path.stem for path in self.pending.glob("*.json"))
            )
        return list(self._pending_ids)

    def read_task(self, task_id: str) -> MoeaTask:
        path = self.pending / f"{task_id}.json"
        return task_from_payload(json.loads(path.read_text(encoding="utf-8")))

    def claim_next(self, stale_after: float) -> MoeaTask | None:
        """Claim the first free task, reclaiming stale claims on the way."""
        task_ids = self.pending_ids()
        if not task_ids:
            return None
        start = self._cursor % len(task_ids)
        for offset in range(len(task_ids)):
            index = (start + offset) % len(task_ids)
            task_id = task_ids[index]
            if not self._finished(task_id) and self._claim(task_id, stale_after):
                self._cursor = (index + 1) % len(task_ids)
                return self.read_task(task_id)
        self._cursor = (start + 1) % len(task_ids)
        return None

    def consume(
        self, execute: Callable[[MoeaTask], Any], stale_after: float, deadline: float
    ) -> int:
        """Claim, execute and publish tasks until drained; return the count."""
        executed = 0
        while True:
            task = self.claim_next(stale_after)
            if task is None:
                if self.is_drained():
                    return executed
                if time.monotonic() >= deadline:
                    raise TimeoutError("worker waited for tasks that never appeared")
                time.sleep(CLAIM_POLL_INTERVAL)
                continue
            try:
                self.complete(task.task_id, task.result_payload(execute(task)))
            except Exception as error:  # noqa: BLE001 - reported to the coordinator
                self.fail(task.task_id, f"{type(error).__name__}: {error}")
                raise
            executed += 1

    def complete(self, task_id: str, payload: dict[str, Any]) -> None:
        write_json(self.done / f"{task_id}.json", payload)

    def fail(self, task_id: str, message: str) -> None:
        record = {"task_id": task_id, "error": message}
        write_json(self.failed / f"{task_id}.json", record)

    def failure(self) -> dict[str, Any] | None:
        """First recorded worker error, for fail-fast coordination."""
        for path in sorted(self.failed.glob("*.json")):
            value: Any = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {"error": str(value)}
        return None

    def done_ids(self) -> set[str]:
        return {path.stem for path in self.done.glob("*.json")}

    def read_done(self, task_id: str) -> dict[str, Any]:
        value: Any = json.loads((self.done / f"{task_id}.json").read_text("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("distributed result must be a JSON object")
        return value

    def is_drained(self) -> bool:
        """Whether every pending task was completed or reported as failed."""
        return all(self._finished(task_id) for task_id in self.pending_ids())

    def _finished(self, task_id: str) -> bool:
        done = (self.done / f"{task_id}.json").exists()
        return done or (self.failed / f"{task_id}.json").exists()

    def _claim(self, task_id: str, stale_after: float) -> bool:
        claim = self.claims / task_id
        if claim.exists() and not self._reclaim(claim, stale_after):
            return False
        try:
            claim.mkdir()
        except FileExistsError:
            return False
        return True

    def _reclaim(self, claim: Path, stale_after: float) -> bool:
        """Atomically steal a claim older than ``stale_after`` seconds."""
        if time.time() - claim.stat().st_mtime < stale_after:
            return False
        trash = claim.with_name(f".stale-{claim.name}-{uuid4().hex}")
        try:
            os.rename(claim, trash)
        except OSError:
            return False
        shutil.rmtree(trash, ignore_errors=True)
        return True
