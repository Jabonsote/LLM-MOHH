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
            try:
                consume(queue, evaluate_task)
            except Exception as error:  # visible in the Slurm error log
                print(
                    f"LLaMEA worker {os.environ.get('SLURM_PROCID', '?')} "
                    f"failed: {error}",
                    flush=True,
                )
                return 1
            (queue / "STOPPED").touch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
