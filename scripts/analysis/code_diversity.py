#!/usr/bin/env python
"""Write CrystalBLEU diversity statistics for the operators saved by a run.

Reads every ``*.py`` operator source under a run directory and writes
``code_diversity.json`` with the overall diversity and one point every
``--every`` codes. This is analysis only: the metric never feeds the LLM
prompt, the ranking or the evaluator.

Usage:
    uv run python scripts/analysis/code_diversity.py results/llm-search
    uv run python scripts/analysis/code_diversity.py results/llm-search --every 10
"""

import argparse
import json
from pathlib import Path

from mohh.analysis.code_diversity import diversity_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    sources = [
        path.read_text(encoding="utf-8")
        for path in sorted(args.run_directory.rglob("*.py"))
        if path.is_file()
    ]
    if not sources:
        raise SystemExit(f"no operator sources found under {args.run_directory}")
    report = diversity_report(sources, every=args.every)
    output = args.output or args.run_directory / "code_diversity.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
