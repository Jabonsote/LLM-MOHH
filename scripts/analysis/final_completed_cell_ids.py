#!/usr/bin/env python3
"""Write IDs for final MOEA cells whose every declared budget is persisted."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from mohh.experiments.final_run_config import parse_final_run_config
from mohh.experiments.final_run_setup import execution_id, resolve_final_design

_EVENT = re.compile(
    r"^final-(?:execution|observations)-([0-9a-f]{64})-attempt-(\d{4})\.json$"
)


def _resolved_configuration(config_path: Path) -> dict:
    document = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_root = document.get("dataset_root")
    if isinstance(dataset_root, str) and not Path(dataset_root).is_absolute():
        document["dataset_root"] = str(
            (config_path.resolve().parent / dataset_root).resolve()
        )
    return resolve_final_design(parse_final_run_config(document)).configuration


def completed_cell_ids(config_path: Path, output_root: Path) -> tuple[set[str], int]:
    config = _resolved_configuration(config_path)
    expected_count = (
        len(config["candidates"])
        * sum(
            sum(
                instance not in evaluator.get("exclude_instance_ids", ())
                for instance in config["instance_ids"]
            )
            for evaluator in config["evaluators"]
        )
        * len(config["repetitions"])
    )
    budgets = {item["budget_id"] for item in config["budgets"]}
    desired = dict(config)
    desired_instances = set(desired.pop("instance_ids"))
    _validate_existing_configurations(output_root, desired, desired_instances)
    expected = {
        execution_id(
            candidate["candidate_id"],
            evaluator["evaluation_configuration_id"],
            instance,
            repetition["repetition"],
            repetition["seed"],
        )
        for candidate in config["candidates"]
        for evaluator in config["evaluators"]
        for instance in desired_instances
        if instance not in evaluator.get("exclude_instance_ids", ())
        for repetition in config["repetitions"]
    }
    observed = _observed_budgets(output_root, expected)
    completed = {
        run_id
        for (_, run_id), found in observed.items()
        if set(found) == budgets and all(found[item] == 1 for item in budgets)
    }
    return completed, expected_count


def _validate_existing_configurations(
    output_root: Path, desired: dict, desired_instances: set[str]
) -> None:
    for resolved_path in output_root.rglob("configuration.json"):
        resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
        shard = dict(resolved)
        shard_instances = set(shard.pop("instance_ids", ()))
        if (
            shard != desired
            or not shard_instances
            or not shard_instances <= desired_instances
        ):
            raise ValueError(
                f"existing final output uses a different configuration: {resolved_path}"
            )


def _observed_budgets(
    output_root: Path, expected: set[str]
) -> dict[tuple[Path, str], Counter[str]]:
    latest = _latest_attempts(output_root)
    attempted = set(latest)

    observed: dict[tuple[Path, str], Counter[str]] = {}
    observed: dict[tuple[Path, str], Counter[str]] = {}
    for path in sorted(output_root.rglob("events/final-observations-*.json")):
        match = _EVENT.match(path.name)
        if match:
            attempt = int(match.group(2))
            current = latest.get((path.parent.parent, match.group(1)), attempt)
            if attempt != current:
                continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("observations", ()):
            run_id = row["run_id"]
            if run_id in expected:
                key = (path.parent.parent, run_id)
                observed.setdefault(key, Counter())[row["budget_id"]] += 1
    for path in output_root.rglob("raw/final-observations.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("observations", ()):
            run_id = row["run_id"]
            key = (path.parent.parent, run_id)
            if run_id in expected and key not in observed and key not in attempted:
                observed.setdefault(key, Counter())[row["budget_id"]] += 1
    return observed


def _latest_attempts(output_root: Path) -> dict[tuple[Path, str], int]:
    latest: dict[tuple[Path, str], int] = {}
    for path in output_root.rglob("events/final-execution-*.json"):
        match = _EVENT.match(path.name)
        if match:
            key = (path.parent.parent, match.group(1))
            latest[key] = max(latest.get(key, 0), int(match.group(2)))
    return latest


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
