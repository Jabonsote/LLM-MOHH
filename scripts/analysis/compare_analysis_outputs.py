#!/usr/bin/env python3
"""Check numerical equivalence between two completed analysis directories."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _normalise_csv(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    # POF paths are operational; numeric and categorical fields stay exact.
    return [
        {
            key: (Path(value).name if key == "pof" else value)
            for key, value in row.items()
        }
        for row in rows
    ]


def _json_value(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _compare_file(left: Path, right: Path) -> str | None:
    if left.suffix == ".csv":
        if _normalise_csv(_csv_rows(left)) != _normalise_csv(_csv_rows(right)):
            return "CSV rows differ"
        return None
    if left.suffix == ".json":
        if _json_value(left) != _json_value(right):
            return "JSON values differ"
        return None
    return None


def compare(left: Path, right: Path) -> list[str]:
    left_files = {
        path.relative_to(left)
        for path in left.rglob("*")
        if path.is_file() and path.suffix in {".csv", ".json"}
    }
    right_files = {
        path.relative_to(right)
        for path in right.rglob("*")
        if path.is_file() and path.suffix in {".csv", ".json"}
    }
    differences = [
        f"missing on right: {path}" for path in sorted(left_files - right_files)
    ]
    differences += [
        f"extra on right: {path}" for path in sorted(right_files - left_files)
    ]
    for relative in sorted(left_files & right_files):
        reason = _compare_file(left / relative, right / relative)
        if reason:
            differences.append(f"{relative}: {reason}")
    return differences


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    differences = compare(args.left, args.right)
    if differences:
        print("NOT EQUIVALENT")
        print("\n".join(differences))
        return 1
    print("NUMERICALLY EQUIVALENT: CSV/JSON analysis artifacts match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
