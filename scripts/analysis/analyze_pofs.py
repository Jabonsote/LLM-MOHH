#!/usr/bin/env python3
"""Analyze .pof files: compute HV and final Riesz potential, write tables.

HV parameters from https://github.com/CibrianA04/moeas-BenchMarkApp. The Riesz
value is the final-protocol ``potential_energy`` (``s = m + 1``, unnormalized,
``log(1 + U)``), distinct from pymoo's Riesz reference directions.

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
    rescope_hv,
    runs_from_indicator_values,
    write_csv,
    write_global_rank_reports,
    write_markdown,
    write_performance_tables,
)
from mohh.analysis.pof.indicators import HV_MODOS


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

    # The final Riesz definition is fixed by the protocol (s = m + 1,
    # log(1 + U)); see mohh.indicators.riesz.potential_energy.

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
    print("  Riesz: potential_energy (s = m + 1, log(1 + U))")

    results = [
        evaluate_front(
            pof,
            hv_modo=args.hv_modo,
            hv_punto_fijo=hv_punto_fijo,
            filter_nondominated=not args.no_filter_nondominated,
        )
        for pof in pofs
    ]
    rows = build_indicator_table(pofs, results)

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = write_csv(rows, args.out / "indicators.csv")
    md_path = write_markdown(rows, args.out / "indicators.md")
    performance_tables = build_performance_tables(pofs, results)
    tables_path = write_performance_tables(performance_tables, args.out / "performance")
    report_results = rescope_hv(pofs, results)
    runs = runs_from_indicator_values(pofs, report_results)
    global_rank_paths = write_global_rank_reports(runs, args.out / "global-ranks")

    print(f"\nWrote {csv_path}")
    print(f"Wrote {md_path}")
    if performance_tables:
        for indicator, paths in sorted(tables_path.items()):
            for path in paths.values():
                print(f"Wrote {path}")
        for paths in global_rank_paths.values():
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
