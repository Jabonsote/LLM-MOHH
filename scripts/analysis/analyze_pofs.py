#!/usr/bin/env python3
"""Analyze .pof files: compute HV and Riesz energy, write CSV + Markdown tables.

HV parameters from https://github.com/CibrianA04/moeas-BenchMarkApp
Riesz Energy parameters from https://github.com/jguillermofc

Usage:
    uv run python scripts/analysis/analyze_pofs.py <pof_root> [options]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mohh.analysis.pof import (
    build_indicator_table,
    build_performance_tables,
    evaluate_front,
    read_pof_directory,
    write_csv,
    write_markdown,
    write_performance_tables,
)
from mohh.analysis.pof.indicators import HV_MODOS, RIESZ_DISTANCES


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze .pof files with HV and Riesz Energy."
    )
    parser.add_argument(
        "pof_root",
        type=Path,
        help="Directory containing .pof files (recursive).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("pof_analysis"),
        help="Output directory for tables.",
    )

    # HV parameters (from moeas-BenchMarkApp)
    hv_group = parser.add_argument_group("HV parameters")
    hv_group.add_argument(
        "--hv-modo",
        choices=HV_MODOS,
        default="nadir_x1.1",
        help="HV reference point mode (default: nadir_x1.1).",
    )
    hv_group.add_argument(
        "--hv-punto-fijo",
        type=float,
        nargs="+",
        default=None,
        help="Fixed HV reference point (required if --hv-modo=fijo).",
    )

    # Riesz Energy parameters (from RSESubsetSelection)
    riesz_group = parser.add_argument_group("Riesz Energy parameters")
    riesz_group.add_argument(
        "--riesz-s",
        type=float,
        default=2.0,
        help="Riesz energy exponent s (default: 2.0).",
    )
    riesz_group.add_argument(
        "--riesz-distance",
        choices=RIESZ_DISTANCES,
        default="euclidean",
        help="Distance metric for Riesz Energy (default: euclidean).",
    )
    riesz_group.add_argument(
        "--riesz-no-normalize",
        action="store_true",
        help="Disable normalization before Riesz Energy computation.",
    )
    riesz_group.add_argument(
        "--riesz-p-minkowski",
        type=float,
        default=None,
        help="p value for minkowski distance (required if --riesz-distance=minkowski).",
    )

    # General options
    parser.add_argument(
        "--no-filter-nondominated",
        action="store_true",
        help="Do not filter dominated points before computing indicators.",
    )
    parser.add_argument(
        "--final-config",
        type=Path,
        default=None,
        help="Final evaluation config: order tables by its declared budgets.",
    )

    args = parser.parse_args()

    # Validate HV fixed point
    if args.hv_modo == "fijo" and args.hv_punto_fijo is None:
        parser.error("--hv-modo=fijo requires --hv-punto-fijo.")

    # Validate minkowski distance
    if args.riesz_distance == "minkowski" and args.riesz_p_minkowski is None:
        parser.error("--riesz-distance=minkowski requires --riesz-p-minkowski.")

    if args.final_config is not None:
        from mohh.analysis.pof.ordering import register_budgets

        declared = json.loads(args.final_config.read_text(encoding="utf-8"))
        register_budgets(
            {
                budget["budget_id"]: budget["evaluations"]
                for budget in declared.get("budgets", [])
            }
        )

    pofs = read_pof_directory(args.pof_root)
    if not pofs:
        print(f"No .pof files found under {args.pof_root}")
        return

    hv_punto_fijo = (
        np.asarray(args.hv_punto_fijo, dtype=np.float64) if args.hv_punto_fijo else None
    )

    print(f"Found {len(pofs)} .pof files. Computing indicators...")
    print(f"  HV mode: {args.hv_modo}")
    print(f"  Riesz s: {args.riesz_s}, distance: {args.riesz_distance}")

    results = [
        evaluate_front(
            pof,
            hv_modo=args.hv_modo,
            hv_punto_fijo=hv_punto_fijo,
            riesz_s=args.riesz_s,
            riesz_distance=args.riesz_distance,
            riesz_normalize=not args.riesz_no_normalize,
            riesz_p_minkowski=args.riesz_p_minkowski,
            filter_nondominated=not args.no_filter_nondominated,
        )
        for pof in pofs
    ]
    rows = build_indicator_table(pofs, results)

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = write_csv(rows, args.out / "indicators.csv")
    md_path = write_markdown(rows, args.out / "indicators.md")
    performance_tables = build_performance_tables(pofs, results)
    tables_path = write_performance_tables(
        performance_tables, args.out / "performance"
    )

    print(f"\nWrote {csv_path}")
    print(f"Wrote {md_path}")
    if performance_tables:
        for indicator, paths in sorted(tables_path.items()):
            for path in paths.values():
                print(f"Wrote {path}")
    else:
        print(
            "No performance tables written: no POF carries mohh-pof metadata "
            "(population size and MOEA are not inferred from filenames)."
        )

    print(f"\n{'Label':<60} {'HV':>14} {'Riesz':>14}")
    print("-" * 90)
    for r in rows:
        print(f"{r.label[:60]:<60} {r.hv:>14.6e} {r.riesz_energy:>14.6e}")


if __name__ == "__main__":
    main()
