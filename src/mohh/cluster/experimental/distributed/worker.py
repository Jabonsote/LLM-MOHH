"""Persistent SLURM worker for one shared GE run.

Workers poll a shared root for generation queues created by the single GE
coordinator.  They never create a search, seed, archive, or ranking: they
only execute immutable candidate/instance MOEA tasks.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from mohh.cluster.experimental.distributed.backend import run_worker


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--poll", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=86400.0)
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    worker = os.environ.get("SLURM_PROCID", "local")
    while not (root / "STOP").exists():
        queues = sorted(
            path
            for path in root.iterdir()
            if path.is_dir() and (path / "meta.json").exists()
        )
        processed = False
        for queue in queues:
            if (queue / "STOPPED").exists():
                continue
            try:
                ran = run_worker(queue, timeout=args.timeout)
            except Exception as error:  # workers must make failure visible
                print(f"worker {worker} failed in {queue}: {error}", flush=True)
                return 1
            if ran:
                processed = True
            (queue / "STOPPED").touch()
        if not processed:
            time.sleep(args.poll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
