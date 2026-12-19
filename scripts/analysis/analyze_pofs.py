#!/usr/bin/env python3
"""Analyze raw final-evaluation POFs with the MOEA Benchmark protocol."""

from __future__ import annotations

import argparse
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

    records, references = evaluate_raw(pofs)
    artifacts = write_candidate_comparison_report(
        records,
        references,
        args.out,
        expected_repetitions=tuple(range(31)),
    )
    print(f"Analyzed {len(records)} raw run POFs with MOEA Benchmark HV.")
    for name, paths in artifacts.items():
        print(f"{name}: {paths}")


if __name__ == "__main__":
    main()
