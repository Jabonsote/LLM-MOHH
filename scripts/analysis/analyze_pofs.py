#!/usr/bin/env python3
"""Analyze raw final-evaluation POFs with the MOEA Benchmark protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mohh.analysis.pof.benchmark_raw import (
    evaluate_raw,
    write_candidate_comparison_report,
)
from mohh.analysis.pof.io import read_pof_directory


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
    for budget in budgets:
        budget_pofs = [
            pof
            for pof in pofs
            if pof.metadata and str(pof.metadata.budget_id) == budget
        ]
        records, references = evaluate_raw(
            budget_pofs, expected_repetitions=expected_repetitions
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


if __name__ == "__main__":
    main()
