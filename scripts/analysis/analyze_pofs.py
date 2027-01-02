#!/usr/bin/env python3
"""Analyze raw final-evaluation POFs with the MOEA Benchmark protocol."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from mohh.analysis.pof.benchmark_raw import (
    evaluate_raw,
    write_candidate_comparison_report,
)
from mohh.analysis.pof.io import PofFile, read_pof_directory
from mohh.analysis.pof.scenarios import DEFAULT_GROUPING, raw_scenario_key

os.environ["MPLBACKEND"] = "Agg"


def _write_progress(path: Path | None, text: str) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:  # noqa: C901
    parser = argparse.ArgumentParser(
        description="Analyze raw POF repetitions with MOEA Benchmark HV."
    )
    parser.add_argument(
        "pof_root", type=Path, help="Directory containing raw run POF files."
    )
    parser.add_argument(
        "--pof-pattern",
        default="*.pof",
        help="Recursive filename pattern for POF discovery (default: *.pof).",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("pof_analysis"), help="Output directory."
    )
    parser.add_argument(
        "--final-config",
        type=Path,
        default=None,
        help="Accepted for launcher compatibility; budgets come from POF metadata.",
    )
    parser.add_argument(
        "--repetitions",
        choices=("all", "common"),
        default="all",
        help=(
            "Use all declared repetitions or the complete subset shared by every group."
        ),
    )
    parser.add_argument(
        "--grouping",
        choices=("design", "moea-benchmark"),
        default=DEFAULT_GROUPING,
        help=(
            "design compares equal experiment settings (default); moea-benchmark "
            "groups by source POF point count."
        ),
    )
    args = parser.parse_args()
    progress_path = (
        Path(os.environ["MOHH_FINAL_ANALYSIS_PROGRESS_PATH"])
        if os.environ.get("MOHH_FINAL_ANALYSIS_PROGRESS_PATH")
        else None
    )
    audit_root = (
        Path(os.environ["MOHH_FINAL_AUDIT_DIR"])
        if os.environ.get("MOHH_FINAL_AUDIT_DIR")
        else None
    )
    table_dir = None
    table_report = None
    table_state: dict[str, object] = {}
    if audit_root is not None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        table_dir = audit_root / "tables" / f"tables-{stamp}-{os.getpid()}"
        table_dir.mkdir(parents=True, exist_ok=False)
        table_report = table_dir / "tables-report.json"

    def save_table_state(status: str, error: str | None = None) -> None:
        if table_report is None:
            return
        table_state.update(
            status=status,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        if error is not None:
            table_state["error"] = error
        table_report.write_text(
            json.dumps(table_state, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    if table_report is not None:
        table_state.update(
            schema="final-tables-report-1",
            started_at=datetime.now(timezone.utc).isoformat(),
            pof_root=str(args.pof_root),
            output=str(args.out),
            budgets_completed=[],
        )
        save_table_state("running")
    _write_progress(progress_path, "MOHH | BENCHMARK TABLES | LOADING POFs")
    try:
        # Each merged observation is emitted once per comparison frame; `all`
        # is the single copy needed for candidate-level benchmark statistics.
        pofs = [
            pof
            for pof in read_pof_directory(args.pof_root, pattern=args.pof_pattern)
            if pof.metadata is not None
            and pof.metadata.coordinate_space == "raw"
            and pof.metadata.artifact_kind == "run"
            and pof.metadata.frame_id == "all"
        ]
        if not pofs:
            raise ValueError("no metadata-bearing raw run POFs found")

        expected_repetitions = tuple(range(31))
        if args.final_config is not None:
            payload = json.loads(args.final_config.read_text(encoding="utf-8"))
            expected_repetitions = (
                tuple(
                    int(item["repetition"]) for item in payload.get("repetitions", ())
                )
                or expected_repetitions
            )
        if args.repetitions == "common":
            groups: dict[tuple[object, ...], set[int]] = {}
            for pof in pofs:
                metadata = pof.metadata
                assert metadata is not None
                key = (
                    raw_scenario_key(pof, args.grouping),
                    metadata.moea,
                    metadata.candidate_id,
                    metadata.configuration_id,
                    metadata.budget_id,
                )
                groups.setdefault(key, set()).add(int(metadata.run_id))
            common = set(expected_repetitions)
            for observed in groups.values():
                common.intersection_update(observed)
            expected_repetitions = tuple(
                repetition
                for repetition in expected_repetitions
                if repetition in common
            )
            if not expected_repetitions:
                raise ValueError("raw POFs have no complete common repetitions")
            pofs = [
                pof
                for pof in pofs
                if pof.metadata is not None and int(pof.metadata.run_id) in common
            ]

        pofs_by_budget: dict[str, list[PofFile]] = {}
        for pof in pofs:
            if pof.metadata is not None:
                pofs_by_budget.setdefault(str(pof.metadata.budget_id), []).append(pof)
        budgets = sorted(pofs_by_budget)
        table_state.update(
            started_at=datetime.now(timezone.utc).isoformat(),
            pof_root=str(args.pof_root),
            output=str(args.out),
            grouping=args.grouping,
            raw_pofs=len(pofs),
            expected_repetitions=list(expected_repetitions),
            budgets_total=len(budgets),
            budgets_completed=[],
        )
        save_table_state("running")
        _write_progress(
            progress_path,
            f"MOHH | BENCHMARK TABLES | RUNNING\nBudgets 0 / {len(budgets)}\n"
            f"Raw POFs {len(pofs):,}\nIndicators pending",
        )
        for index, budget in enumerate(budgets, start=1):
            budget_pofs = pofs_by_budget[budget]
            records, references = evaluate_raw(
                budget_pofs,
                expected_repetitions=expected_repetitions,
                workers=0,
                grouping=args.grouping,
            )
            artifacts = write_candidate_comparison_report(
                records,
                references,
                args.out / "budgets" / budget,
                expected_repetitions=expected_repetitions,
            )
            print(f"budget={budget}: analyzed {len(records)} raw run POFs")
            for name, paths in artifacts.items():
                print(f"  {name}: {paths}")
            completed_budgets = table_state["budgets_completed"]
            assert isinstance(completed_budgets, list)
            completed_budgets.append(
                {
                    "budget_id": budget,
                    "raw_pofs": len(budget_pofs),
                    "records": len(records),
                    "artifacts": {
                        name: (
                            [str(path) for path in paths]
                            if isinstance(paths, (list, tuple))
                            else str(paths)
                        )
                        for name, paths in artifacts.items()
                    },
                }
            )
            save_table_state("running")
            _write_progress(
                progress_path,
                f"MOHH | BENCHMARK TABLES | RUNNING\nBudgets {index} / {len(budgets)}\n"
                f"Completed {budget}\nRaw POFs {len(budget_pofs):,}\n"
                f"Repetitions {len(expected_repetitions)}\n"
                f"Indicators HV/Riesz written for this budget",
            )
        save_table_state("complete")
        _write_progress(
            progress_path,
            f"MOHH | BENCHMARK TABLES | COMPLETE\n"
            f"Budgets {len(budgets)} / {len(budgets)}\n"
            f"Raw POFs {len(pofs):,}\n"
            f"Repetitions {len(expected_repetitions)}\n"
            f"Indicators HV/Riesz written",
        )
    except BaseException as error:
        save_table_state("failed", f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
