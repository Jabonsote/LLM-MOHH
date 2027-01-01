#!/usr/bin/env python3
"""Run the strict raw-front moeas-BenchMarkApp-compatible analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from mohh.analysis.pof.benchmark_raw import evaluate_raw, write_raw_report
from mohh.analysis.pof.io import read_pof_directory
from mohh.analysis.pof.scenarios import DEFAULT_GROUPING


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze exactly 31 raw POF repetitions with MOEA Benchmark HV."
    )
    parser.add_argument("pof_root", type=Path, help="Raw run POF directory.")
    parser.add_argument("--out", type=Path, default=Path("benchmark-raw-analysis"))
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--configuration-id", required=True)
    parser.add_argument(
        "--grouping",
        choices=("design", "moea-benchmark"),
        default=DEFAULT_GROUPING,
    )
    args = parser.parse_args()

    pofs = read_pof_directory(args.pof_root)
    records, references = evaluate_raw(pofs, workers=0, grouping=args.grouping)
    written = write_raw_report(
        records,
        references,
        args.out,
        candidate_id=args.candidate_id,
        configuration_id=args.configuration_id,
    )
    print(f"Protocol: {written['protocol']}")
    for key, value in written.items():
        if key != "protocol":
            print(f"Wrote {key}: {value}")


if __name__ == "__main__":
    main()
