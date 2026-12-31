#!/usr/bin/env python3
"""Union saved final MOEA runs and write their analysis-ready raw POFs."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from mohh.analysis.pof.io import write_pof
from mohh.core.pof_format import PofMetadata
from mohh.core.storage import replace_text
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


def _merge_inputs(
    root: Path, exclude: Path | None = None
) -> tuple[list[Path], list[Path]]:
    """Discover saved runs and their configuration files in one traversal."""
    excluded = exclude.resolve() if exclude is not None else None
    runs: set[Path] = set()
    configs = []
    for directory, _, files in os.walk(root):
        if "configuration.json" in files:
            configs.append(Path(directory) / "configuration.json")
        if not any(
            name == "final-observations.json"
            or (name.startswith("final-observations-") and name.endswith(".json"))
            for name in files
        ):
            continue
        run = Path(directory).parent
        if (run / "run.json").is_file() and (
            excluded is None or not run.resolve().is_relative_to(excluded)
        ):
            runs.add(run)
    if not runs:
        raise SystemExit(f"no saved final observations under {root}")
    return sorted(runs), configs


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


def _run_coverage(
    actual: set[tuple[Any, ...]], expected: set[tuple[Any, ...]]
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    expected_budgets = {cell[4] for cell in expected}
    observed: dict[tuple[Any, ...], set[Any]] = {}
    for cell in actual:
        observed.setdefault(cell[:4], set()).add(cell[4])
    expected_runs = {cell[:4] for cell in expected}
    partial: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for cell in sorted(expected_runs):
        found = observed.get(cell, set())
        if found == expected_budgets:
            continue
        item = {
            "candidate_id": cell[0],
            "instance_id": cell[1],
            "evaluator_moea_id": cell[2],
            "repetition": cell[3],
            "saved_budgets": sorted(found),
            "missing_budgets": sorted(expected_budgets - found),
        }
        (missing if not found else partial).append(item)
    return len(expected_runs), partial, missing


def _merge_observations(
    runs: list[Path], progress: Callable[[str], None] | None = None
) -> tuple[dict[str, Any], dict[str, Path], list[dict[str, Any]]]:
    alternatives: dict[str, list[tuple[dict[str, Any], Path, int]]] = {}
    for index, run in enumerate(runs, start=1):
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
            alternatives.setdefault(run_id, []).append(
                (items, run, run.stat().st_mtime_ns)
            )
        if progress and (index == len(runs) or index % 10 == 0):
            progress(f"Read saved runs {index:,} / {len(runs):,}")

    selected: dict[str, tuple[dict[str, Any], Path]] = {}
    duplicates = []
    for run_id, choices in alternatives.items():
        winner = min(choices, key=lambda item: (-len(item[0]), item[2]))
        selected[run_id] = (winner[0], winner[1])
        if len(choices) > 1:
            duplicates.append(
                {
                    "run_id": run_id,
                    "selected_source": str(winner[1]),
                    "selected_budgets": len(winner[0]),
                    "ignored_sources": [
                        {"path": str(item[1]), "budgets": len(item[0])}
                        for item in choices
                        if item is not winner
                    ],
                }
            )
    observations = tuple(
        selected[run_id][0][budget]
        for run_id in sorted(selected)
        for budget in sorted(selected[run_id][0])
    )
    sources = {run_id: source for run_id, (_, source) in selected.items()}
    return raw_observations_payload(observations), sources, duplicates


def _configured_design(
    paths: list[Path],
) -> tuple[set[tuple[Any, ...]], dict[str, int]]:
    expected: set[tuple[Any, ...]] = set()
    sizes: dict[str, int] = {}
    seen = set()
    for path in paths:
        # Distributed workers often persist identical copies of the full design.
        document = path.read_text(encoding="utf-8")
        if document in seen:
            continue
        seen.add(document)
        config = json.loads(document)
        expected.update(
            (
                candidate["candidate_id"],
                instance,
                evaluator["evaluator_moea_id"],
                repetition["repetition"],
                budget["budget_id"],
            )
            for candidate in config["candidates"]
            for instance in config["instance_ids"]
            for evaluator in config["evaluators"]
            if instance not in evaluator.get("exclude_instance_ids", ())
            for repetition in config["repetitions"]
            for budget in config["budgets"]
        )
        for evaluator in config["evaluators"]:
            settings = evaluator.get("resolved_settings", {})
            parameters = settings.get("parameters", {})
            population_size = parameters.get("population_size")
            configuration_id = evaluator.get("evaluation_configuration_id")
            if type(population_size) is not int or not isinstance(
                configuration_id, str
            ):
                continue
            previous = sizes.setdefault(configuration_id, population_size)
            if previous != population_size:
                raise SystemExit(
                    f"conflicting configured population sizes for {configuration_id}"
                )
    return expected, sizes


def _write_run_pofs(
    observations: list[dict[str, Any]],
    out: Path,
    sources: dict[str, Path],
    source_root: Path,
    source_manifest: Path,
    configured_population_sizes: dict[str, int] | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[int, dict[str, dict[str | int, int]]]:
    written = 0
    frame_ids = buildable_frame_ids({item["method"] for item in observations})
    totals = sum(
        1
        for item in observations
        for frame_id in frame_ids
        if item["method"] in FRAME_METHODS[frame_id]
    )
    counts: dict[str, Counter[str | int]] = {
        name: Counter()
        for name in (
            "budget",
            "frame",
            "candidate",
            "moea",
            "population_size",
            "source",
        )
    }
    with source_manifest.open("x", encoding="utf-8") as ledger:
        for observation in observations:
            source = sources[observation["run_id"]]
            for frame_id in frame_ids:
                if observation["method"] not in FRAME_METHODS[frame_id]:
                    continue
                budget = artifact_component(observation["budget_id"])
                instance = artifact_component(observation["instance_id"])
                candidate = artifact_component(observation["candidate_id"])
                moea = artifact_component(observation["evaluator_moea_id"])
                frame = artifact_component(frame_id)
                metadata = PofMetadata(
                    mop=observation["instance_id"],
                    n_obj=len(observation["front"][0]),
                    population_size=(configured_population_sizes or {}).get(
                        observation["evaluation_configuration_id"],
                        observation["population_size"],
                    ),
                    moea=observation["evaluator_moea_id"],
                    run_id=str(observation["repetition"]),
                    frame_id=frame_id,
                    budget_id=observation["budget_id"],
                    candidate_id=observation["candidate_id"],
                    configuration_id=observation["evaluation_configuration_id"],
                )
                path = (
                    out
                    / "results"
                    / "budgets"
                    / budget
                    / "raw"
                    / instance
                    / (
                        f"{frame}-{budget}-{instance}-run-{candidate}-{moea}-"
                        f"{observation['repetition']}.pof"
                    )
                )
                write_pof(path, observation["front"], metadata)
                ledger.write(
                    json.dumps(
                        {
                            "pof": str(path.relative_to(out)),
                            "source_run": str(source.relative_to(source_root)),
                            "run_id": observation["run_id"],
                            "candidate_id": observation["candidate_id"],
                            "instance_id": observation["instance_id"],
                            "evaluator_moea_id": observation["evaluator_moea_id"],
                            "repetition": observation["repetition"],
                            "budget_id": observation["budget_id"],
                            "frame_id": frame_id,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                written += 1
                for key, value in (
                    ("budget", observation["budget_id"]),
                    ("frame", frame_id),
                    ("candidate", observation["candidate_id"]),
                    ("moea", observation["evaluator_moea_id"]),
                    (
                        "population_size",
                        metadata.population_size,
                    ),
                    ("source", str(source.relative_to(source_root))),
                ):
                    counts[key][value] += 1
                if progress and (written == totals or written % 1000 == 0):
                    progress(f"Writing POFs {written:,} / {totals:,}")
    return written, {key: dict(value) for key, value in counts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard_root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Return success after writing an audit even if some cells are missing.",
    )
    args = parser.parse_args()
    source_root = args.shard_root.resolve()
    output = args.out.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    audit_dir = (
        args.audit_dir or source_root / "merge-audit" / f"merge-{stamp}-{os.getpid()}"
    )
    audit_dir.mkdir(parents=True, exist_ok=False)
    report_path = audit_dir / "merge-report.json"
    ledger_path = audit_dir / "pof-sources.jsonl"
    progress_path = Path(
        os.environ.get("MOHH_FINAL_PROGRESS_PATH", audit_dir / "merge-progress.txt")
    )
    report: dict[str, Any] = {
        "schema": "final-merge-report-1",
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "shard_root": str(source_root),
        "merged_output": str(output),
        "pof_source_ledger": str(ledger_path),
    }

    def save_report() -> None:
        replace_text(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")

    def progress(message: str) -> None:
        text = (
            "MOHH | FINAL MERGE | RUNNING\n"
            f"Stage       {message}\n"
            f"Audit       {audit_dir}\n"
        )
        replace_text(progress_path, text)
        replace_text(audit_dir / "merge-progress.txt", text)
        print(message, flush=True)

    save_report()
    try:
        progress("Discovering saved runs")
        runs, configs = _merge_inputs(source_root, exclude=output)
        progress(f"Found {len(runs):,} run directories; loading observations")
        merged, sources, duplicates = _merge_observations(runs, progress)
        expected, population_sizes = _configured_design(configs)
        actual = {_cell(item) for item in merged["observations"]}
        expected_runs, partial, missing = _run_coverage(actual, expected)
        complete_runs = expected_runs - len(partial) - len(missing)
        output.mkdir(parents=True, exist_ok=True)
        raw = output / "raw" / "final-observations.json"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(json_bytes(merged))
        progress(
            f"Writing raw POFs for {len(merged['observations']):,} saved observations"
        )
        pofs, pof_counts = _write_run_pofs(
            merged["observations"],
            output,
            sources,
            source_root,
            ledger_path,
            population_sizes,
            progress,
        )
        status = "complete" if actual == expected else "incomplete"
        report.update(
            {
                "status": status,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "source_run_directories": len(runs),
                "expected_moea_runs": expected_runs,
                "complete_moea_runs": complete_runs,
                "partial_moea_runs": partial,
                "missing_moea_runs": missing,
                "expected_observations": len(expected),
                "saved_observations": len(merged["observations"]),
                "duplicate_execution_ids": len(duplicates),
                "duplicate_run_copies": sum(
                    len(item["ignored_sources"]) for item in duplicates
                ),
                "duplicates": duplicates,
                "pofs_written": pofs,
                "pof_counts": pof_counts,
            }
        )
        save_report()
        progress(
            f"{status.upper()}: {complete_runs:,}/{expected_runs:,} complete runs; "
            f"{pofs:,} POFs"
        )
        print(f"runs        : {complete_runs} / {expected_runs}")
        print(
            f"duplicates  : {len(duplicates)} execution IDs; "
            f"{report['duplicate_run_copies']} extra copies"
        )
        print(f"observations: {len(merged['observations'])} / {len(expected)}")
        print(f"POFs        : {pofs}; sources by category in {report_path}")
        print(f"audit       : {audit_dir}")
        if status != "complete" and not args.allow_incomplete:
            raise SystemExit(f"final run count mismatch; see {report_path}")
    except BaseException as error:
        if report.get("status") == "running":
            report.update(
                {
                    "status": "failed",
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            save_report()
            progress(f"FAILED: see {report_path}")
        raise


if __name__ == "__main__":
    main()
