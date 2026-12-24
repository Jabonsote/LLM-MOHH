#!/usr/bin/env python3
"""Merge final-evaluation shards into one analysis-ready result tree.

A sharded final evaluation runs the same final config over disjoint instance
subsets, one SLURM task per shard. Every shard writes its own run directory
with ``raw/final-observations.json`` and the POF layout under
``results/budgets/<budget>/<raw|norm>/<instance>/``. Because shards partition
the instances, the merged result is a plain union:

- observations are concatenated after checking that no
  (candidate, instance, MOEA, repetition, budget) cell appears twice;
- shared ``initial_arrays`` are merged by hash (same hash, same content);
- POF files are copied by relative path (same path must mean same bytes).

The merged tree keeps the layout ``analyze_pofs.py`` reads recursively, so the
indicator and performance tables can be built from it directly.

Usage:
    python scripts/analysis/merge_final_shards.py results/final \
        --out results/final/merged
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

OBSERVATIONS = Path("raw/final-observations.json")
CELL_FIELDS = (
    "candidate_id",
    "instance_id",
    "evaluator_moea_id",
    "repetition",
    "budget_id",
)


def _run_directories(root: Path) -> list[Path]:
    """Select the best persisted run for each shard, ignoring stale retries."""
    candidates = sorted({path.parent.parent for path in root.rglob(OBSERVATIONS.name)})
    if not candidates:
        raise SystemExit(f"no {OBSERVATIONS} under {root}")
    by_shard: dict[Path, list[Path]] = {}
    for run in candidates:
        by_shard.setdefault(run.parents[2], []).append(run)
    selected: list[Path] = []
    for shard, runs in sorted(by_shard.items()):
        ranked = sorted(
            runs,
            key=lambda run: (
                _observation_count(run),
                _is_completed(run),
                run.stat().st_mtime_ns,
            ),
            reverse=True,
        )
        selected.append(ranked[0])
        for stale in ranked[1:]:
            print(f"ignored stale shard run: {stale}")
    return selected


def _observation_count(run: Path) -> int:
    payload = json.loads((run / OBSERVATIONS).read_text(encoding="utf-8"))
    return len(payload.get("observations", ()))


def _is_completed(run: Path) -> bool:
    statuses = sorted(run.glob("status-*.json"))
    if not statuses:
        return False
    return json.loads(statuses[-1].read_text(encoding="utf-8")).get("status") == "completed"


def _cell(observation: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(observation[field] for field in CELL_FIELDS)


def _merge_observations(runs: list[Path]) -> tuple[dict[str, Any], int]:
    observations: dict[tuple[Any, ...], dict[str, Any]] = {}
    initial_arrays: dict[str, dict[str, Any]] = {}
    schema = ""
    for run in runs:
        payload = json.loads((run / OBSERVATIONS).read_text(encoding="utf-8"))
        schema = schema or str(payload.get("schema", ""))
        if str(payload.get("schema", "")) != schema:
            raise SystemExit(f"mixed observation schemas: {run}")
        for key, array in (payload.get("initial_arrays") or {}).items():
            if key in initial_arrays and initial_arrays[key] != array:
                raise SystemExit(f"initial array {key} differs between shards")
            initial_arrays[key] = array
        for observation in payload.get("observations", ()):
            cell = _cell(observation)
            if cell in observations:
                raise SystemExit(f"duplicate cell {cell} in {run}")
            observations[cell] = observation
    merged = {
        "schema": schema,
        "initial_arrays": dict(sorted(initial_arrays.items())),
        "observations": [observations[key] for key in sorted(observations)],
    }
    return merged, len(observations)


def _merge_pofs(runs: list[Path], out: Path) -> int:
    copied = 0
    for run in runs:
        results = run / "results"
        if not results.is_dir():
            continue
        for source in sorted(results.rglob("*.pof")):
            relative = source.relative_to(results)
            target = out / "results" / relative
            content = source.read_bytes()
            if target.exists():
                if target.read_bytes() != content:
                    raise SystemExit(f"conflicting POF {relative}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            copied += 1
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard_root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runs = _run_directories(args.shard_root)
    merged, count = _merge_observations(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "raw").mkdir(parents=True, exist_ok=True)
    (args.out / OBSERVATIONS).write_text(
        json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    pofs = _merge_pofs(runs, args.out)
    instances = {observation["instance_id"] for observation in merged["observations"]}
    print(f"shards    : {len(runs)}")
    print(f"instances : {len(instances)}")
    print(f"observations: {count}")
    print(f"pof files : {pofs}")
    print(f"merged    : {args.out}")


if __name__ == "__main__":
    main()
