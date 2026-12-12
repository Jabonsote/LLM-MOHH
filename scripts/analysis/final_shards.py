#!/usr/bin/env python3
"""Split a final-evaluation config into balanced per-node instance shards.

The final evaluation is embarrassingly parallel by instance: each shard is
a complete final config with a subset of ``instance_ids`` (same candidates,
evaluators, repetitions and budgets), runnable on one node. Instances are
balanced greedily (largest n first, LPT) so shards finish together.

Usage:
    python scripts/analysis/final_shards.py <final.json> --shards 12 \
        --out-dir results/ge-final/shards

Then submit one final-evaluation job per shard in parallel, and merge the
per-shard POFs/observations afterwards (same candidate/solver/repetition
semantics in every shard, so merging is a union).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _size(instance_id: str) -> int:
    """Problem-size proxy from the manifest id (balanced scheduling only)."""
    match = re.search(r"_n(\d+)_", instance_id) or re.search(r"KC(\d+)-", instance_id)
    if match:
        return int(match.group(1))
    match = re.search(r"scaled_n(\d+)", instance_id)
    return int(match.group(1)) if match else 50


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--shards", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    # dataset_root is resolved relative to the config file, so a shard written
    # into another directory would resolve it against that directory. Pin it
    # to the absolute path of the source config.
    dataset_root = config.get("dataset_root")
    if isinstance(dataset_root, str) and not Path(dataset_root).is_absolute():
        config["dataset_root"] = str(
            (args.config.resolve().parent / dataset_root).resolve()
        )
    instances = list(config["instance_ids"])
    if args.shards < 1 or args.shards > len(instances):
        raise SystemExit(f"shards must be between 1 and {len(instances)}")
    order = sorted(instances, key=_size, reverse=True)
    buckets: list[list[str]] = [[] for _ in range(args.shards)]
    loads = [0] * args.shards
    for instance_id in order:
        slot = loads.index(min(loads))
        buckets[slot].append(instance_id)
        loads[slot] += _size(instance_id)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for index, bucket in enumerate(buckets):
        shard = dict(config)
        shard["instance_ids"] = sorted(bucket)
        out = args.out_dir / f"final-shard-{index:02d}.json"
        out.write_text(json.dumps(shard, indent=2) + "\n", encoding="utf-8")
        msg = f"shard {index:02d}: {len(bucket)} instances, load={loads[index]}"
        print(f"{msg} -> {out}")


if __name__ == "__main__":
    main()
