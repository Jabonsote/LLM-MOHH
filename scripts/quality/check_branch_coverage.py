"""Fail CI when the measured branch coverage is below the project gate."""

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--minimum", type=float, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    measured = float(report["totals"]["percent_branches_covered"])
    if measured < args.minimum:
        raise SystemExit(
            f"branch coverage {measured:.2f}% is below {args.minimum:.2f}%"
        )
    print(f"branch coverage {measured:.2f}% meets {args.minimum:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
