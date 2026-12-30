"""Persistent workers for one LLaMEA search coordinator."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from mohh.cluster.experimental.distributed.llm_tasks import evaluate_task
from mohh.cluster.experimental.distributed.pickle_queue import consume


def _ready_queues(root: Path, stopped: set[Path]) -> list[Path]:
    queues = []
    for path in root.iterdir():
        if path in stopped or not path.name.startswith("llm-"):
            continue
        if (path / "STOPPED").exists():
            stopped.add(path)
        elif (path / "READY").exists():
            queues.append(path)
    return sorted(queues)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    stopped: set[Path] = set()
    while not (args.root / "STOP").exists():
        queues = _ready_queues(args.root, stopped)
        if not queues:
            time.sleep(0.5)
            continue
        for queue in queues:
            failed_before = {path.name for path in (queue / "failed").glob("*.pkl")}
            try:
                consume(queue, evaluate_task)
            except Exception as error:  # visible in the Slurm error log
                print(
                    f"LLaMEA worker {os.environ.get('SLURM_PROCID', '?')} "
                    f"failed: {error}",
                    flush=True,
                )
                return 1
            failed_after = sorted(
                path.name
                for path in (queue / "failed").glob("*.pkl")
                if path.name not in failed_before
            )
            if failed_after:
                failure_log_dir = queue / "failure-logs"
                failure_log_dir.mkdir(exist_ok=True)
                new_failures = []
                for name in failed_after:
                    try:
                        (failure_log_dir / name).mkdir()
                    except FileExistsError:
                        continue
                    new_failures.append(name)
            else:
                new_failures = []
            if new_failures:
                print(
                    f"LLaMEA worker {os.environ.get('SLURM_PROCID', '?')} "
                    f"isolated {len(new_failures)} failed task(s) in {queue}: "
                    f"{', '.join(new_failures)}",
                    flush=True,
                )
            stopped_dir = queue / "stopped"
            stopped_dir.mkdir(exist_ok=True)
            (stopped_dir / os.environ.get("SLURM_PROCID", str(os.getpid()))).touch()
            (queue / "STOPPED").touch()
            stopped.add(queue)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
