#!/usr/bin/env python3
"""Union saved final MOEA runs and write their analysis-ready raw POFs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from mohh.core.pof_format import PofMetadata, pof_bytes
from mohh.evaluation.final import buildable_frame_ids
from mohh.evaluation.final_contracts import FRAME_METHODS
from mohh.experiments._final_observation_payloads import raw_observations_payload
from mohh.experiments.final_artifact_payloads import json_bytes
from mohh.experiments.final_observation_reader import observations_from_payload
from mohh.experiments.final_pof import artifact_component

CELL_FIELDS = (
    "candidate_id",
    "instance_id",
    "evaluator_moea_id",
    "repetition",
    "budget_id",
)
_EVENT = re.compile(
    r"^final-(?:execution|observations)-([0-9a-f]{64})-attempt-(\d{4})\.json$"
)


def _run_directories(root: Path) -> list[Path]:
    runs = {
        path.parent.parent
        for pattern in ("final-observations-*.json", "final-observations.json")
        for path in root.rglob(pattern)
    }
    if not runs:
        raise SystemExit(f"no saved final observations under {root}")
    return sorted(runs)


def _observation_payloads(run: Path) -> list[dict[str, Any]]:
    events = sorted((run / "events").glob("final-observations-*.json"))
    if not events:
        raw = run / "raw" / "final-observations.json"
        return [json.loads(raw.read_text(encoding="utf-8"))] if raw.exists() else []

    latest: dict[str, int] = {}
    for path in (run / "events").glob("final-execution-*.json"):
        match = _EVENT.match(path.name)
        if match:
            latest[match.group(1)] = max(
                latest.get(match.group(1), 0), int(match.group(2))
            )
    payloads = []
    for path in events:
        match = _EVENT.match(path.name)
        if match and int(match.group(2)) != latest.get(match.group(1), 1):
            continue
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    return payloads


def _cell(observation: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(observation[field] for field in CELL_FIELDS)


def _completed_run_count(
    actual: set[tuple[Any, ...]], expected: set[tuple[Any, ...]]
) -> int:
    budgets = {cell[4] for cell in expected}
    observed: dict[tuple[Any, ...], set[Any]] = {}
    for cell in actual:
        observed.setdefault(cell[:4], set()).add(cell[4])
    return sum(
        observed.get(cell, set()) == budgets for cell in {item[:4] for item in expected}
    )


def _merge_observations(runs: list[Path]) -> tuple[dict[str, Any], int]:
    latest: dict[str, tuple[dict[str, Any], int]] = {}
    for run in runs:
        by_run: dict[str, dict[str, Any]] = {}
        signatures: dict[tuple[str, str], bytes] = {}
        for payload in _observation_payloads(run):
            for item in observations_from_payload(payload):
                row = raw_observations_payload((item,))
                signature = json_bytes(row)
                key = (item.run_id, item.budget_id)
                if key in signatures and signatures[key] != signature:
                    raise SystemExit(f"conflicting saved result for cell {key}")
                by_run.setdefault(item.run_id, {})[item.budget_id] = item
                signatures[key] = signature
        for run_id, items in by_run.items():
            prior = latest.get(run_id)
            current = (items, run.stat().st_mtime_ns)
            if prior is None or len(items) > len(prior[0]) or (
                len(items) == len(prior[0]) and current[1] < prior[1]
            ):
                latest[run_id] = current
    observations = tuple(
        latest[run_id][0][budget]
        for run_id in sorted(latest)
        for budget in sorted(latest[run_id][0])
    )
    merged = raw_observations_payload(
        observations
    )
    return merged, len(observations)


def _expected_cells(root: Path) -> set[tuple[Any, ...]]:
    expected = set()
    for config_path in root.rglob("configuration.json"):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        expected.update(
            (candidate["candidate_id"], instance, evaluator["evaluator_moea_id"],
             repetition["repetition"], budget["budget_id"])
            for candidate in config["candidates"]
            for instance in config["instance_ids"]
            for evaluator in config["evaluators"]
            for repetition in config["repetitions"]
            for budget in config["budgets"]
        )
    return expected


def _write_run_pofs(observations: list[dict[str, Any]], out: Path) -> int:
    written = 0
    frame_ids = buildable_frame_ids({item["method"] for item in observations})
    for observation in observations:
        for frame_id in frame_ids:
            methods = FRAME_METHODS[frame_id]
            if observation["method"] not in methods:
                continue
            budget = artifact_component(observation["budget_id"])
            instance = artifact_component(observation["instance_id"])
            candidate = artifact_component(observation["candidate_id"])
            moea = artifact_component(observation["evaluator_moea_id"])
            frame = artifact_component(frame_id)
            metadata = PofMetadata(
                mop=observation["instance_id"],
                n_obj=len(observation["front"][0]),
                population_size=observation["population_size"],
                moea=observation["evaluator_moea_id"],
                run_id=str(observation["repetition"]),
                frame_id=frame_id,
                budget_id=observation["budget_id"],
                candidate_id=observation["candidate_id"],
                configuration_id=observation["evaluation_configuration_id"],
            )
            path = (
                out / "results" / "budgets" / budget / "raw" / instance
                / (
                    f"{frame}-{budget}-{instance}-run-{candidate}-{moea}-"
                    f"{observation['repetition']}.pof"
                )
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pof_bytes(observation["front"], metadata))
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard_root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runs = _run_directories(args.shard_root)
    merged, count = _merge_observations(runs)
    expected = _expected_cells(args.shard_root)
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "raw" / "final-observations.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(json_bytes(merged))
    pofs = _write_run_pofs(merged["observations"], args.out)
    actual = {_cell(item) for item in merged["observations"]}
    actual_runs = _completed_run_count(actual, expected)
    expected_runs = len({cell[:4] for cell in expected})
    print(f"saved MOEA runs: {actual_runs} / {expected_runs}")
    print(f"saved observations: {count} / {len(expected)}")
    print(f"raw run POFs: {pofs}")
    print(f"merged: {args.out}")
    if expected and actual != expected:
        raise SystemExit("final run count does not match the declared plan")


if __name__ == "__main__":
    main()
