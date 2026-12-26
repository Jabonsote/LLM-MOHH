#!/usr/bin/env python3
"""Analyze raw final-evaluation POFs with the MOEA Benchmark protocol."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from mohh.analysis.pof.benchmark_raw import (
    evaluate_raw,
    write_candidate_comparison_report,
)
from mohh.analysis.pof.io import read_pof_directory


def _write_progress(path: Path | None, text: str) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze raw POF repetitions with MOEA Benchmark HV."
    )
    parser.add_argument(
        "pof_root", type=Path, help="Directory containing raw run POF files."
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
    args = parser.parse_args()
    progress_path = (
        Path(os.environ["MOHH_FINAL_ANALYSIS_PROGRESS_PATH"])
        if os.environ.get("MOHH_FINAL_ANALYSIS_PROGRESS_PATH")
        else None
    )

    pofs = [
        pof
        for pof in read_pof_directory(args.pof_root)
        if pof.metadata is not None
        and pof.metadata.coordinate_space == "raw"
        and pof.metadata.artifact_kind == "run"
    ]
    if not pofs:
        raise ValueError("no metadata-bearing raw run POFs found")

    expected_repetitions = tuple(range(31))
    if args.final_config is not None:
        payload = json.loads(args.final_config.read_text(encoding="utf-8"))
        expected_repetitions = tuple(
            int(item["repetition"]) for item in payload.get("repetitions", ())
        ) or expected_repetitions

    budgets = sorted({str(pof.metadata.budget_id) for pof in pofs if pof.metadata})
    _write_progress(
        progress_path,
        f"MOHH | BENCHMARK TABLES | RUNNING\nBudgets 0 / {len(budgets)}\n"
        f"Raw POFs {len(pofs):,}\nIndicators pending",
    )
    for index, budget in enumerate(budgets, start=1):
        budget_pofs = [
            pof
            for pof in pofs
            if pof.metadata and str(pof.metadata.budget_id) == budget
        ]
        records, references = evaluate_raw(
            budget_pofs, expected_repetitions=expected_repetitions, workers=0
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
        _write_progress(
            progress_path,
            f"MOHH | BENCHMARK TABLES | RUNNING\nBudgets {index} / {len(budgets)}\n"
            f"Completed {budget}\nIndicators HV/Riesz written for this budget",
        )
    _write_progress(
        progress_path,
        f"MOHH | BENCHMARK TABLES | COMPLETE\nBudgets {len(budgets)} / {len(budgets)}\n"
        f"Raw POFs {len(pofs):,}\nIndicators HV/Riesz written",
    )


if __name__ == "__main__":
    main()
