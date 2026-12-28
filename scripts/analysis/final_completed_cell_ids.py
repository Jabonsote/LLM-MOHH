#!/usr/bin/env python3
"""Write IDs for final MOEA cells whose every declared budget is persisted."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mohh.experiments.final_run_setup import execution_id


def completed_cell_ids(config_path: Path, output_root: Path) -> tuple[set[str], int]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_count = (
        len(config["candidates"])
        * len(config["evaluators"])
        * len(config["instance_ids"])
        * len(config["repetitions"])
    )
    budgets = {item["budget_id"] for item in config["budgets"]}
    expected = set()
    for resolved_path in output_root.rglob("configuration.json"):
        resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
        required = {"candidates", "evaluators", "instance_ids", "repetitions"}
        if not required <= resolved.keys():
            continue
        expected.update(
            execution_id(
                candidate["candidate_id"], evaluator["evaluation_configuration_id"],
                instance, repetition["repetition"], repetition["seed"]
            )
            for candidate in resolved["candidates"]
            for evaluator in resolved["evaluators"]
            for instance in resolved["instance_ids"]
            for repetition in resolved["repetitions"]
        )
    observed: dict[str, set[str]] = {}
    paths = set(output_root.rglob("events/final-observations-*.json"))
    paths.update(output_root.rglob("raw/final-observations.json"))
    for path in sorted(paths):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("observations", ()):
            run_id = row["run_id"]
            if run_id in expected:
                observed.setdefault(run_id, set()).add(row["budget_id"])
    completed = {run_id for run_id, found in observed.items() if found == budgets}
    return completed, expected_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    completed, expected = completed_cell_ids(args.config, args.output_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    contents = "".join(f"{run_id}\n" for run_id in sorted(completed))
    args.out.write_text(contents, encoding="ascii")
    print(f"{len(completed)}/{expected}")


if __name__ == "__main__":
    main()
