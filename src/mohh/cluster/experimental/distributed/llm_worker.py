"""Persistent workers for one LLaMEA search coordinator."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from mohh.cluster.experimental.distributed.llm_tasks import evaluate_task
from mohh.cluster.experimental.distributed.pickle_queue import consume


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    while not (args.root / "STOP").exists():
        queues = sorted(
            path for path in args.root.iterdir()
            if (
                path.is_dir()
                and (path / "READY").exists()
                and not (path / "STOPPED").exists()
            )
        )
        if not queues:
            time.sleep(0.5)
            continue
        for queue in queues:
            failed_before = {
                path.name for path in (queue / "failed").glob("*.pkl")
            }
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
                print(
                    f"LLaMEA worker {os.environ.get('SLURM_PROCID', '?')} "
                    f"isolated {len(failed_after)} failed task(s) in {queue}: "
                    f"{', '.join(failed_after)}",
                    flush=True,
                )
            (queue / "STOPPED").touch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
