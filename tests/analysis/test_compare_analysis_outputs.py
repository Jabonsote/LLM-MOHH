import csv
import json
from pathlib import Path


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _normalise_csv(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {
            key: (Path(value).name if key == "pof" else value)
            for key, value in row.items()
        }
        for row in rows
    ]


def _compare(left: Path, right: Path) -> list[str]:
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
        left_path, right_path = left / relative, right / relative
        if relative.suffix == ".csv":
            equal = _normalise_csv(_csv_rows(left_path)) == _normalise_csv(
                _csv_rows(right_path)
            )
        else:
            equal = json.loads(left_path.read_text()) == json.loads(
                right_path.read_text()
            )
        if not equal:
            differences.append(f"{relative}: values differ")
    return differences


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_compare_ignores_only_operational_pof_path(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    csv = "candidate,pof,value\ncx,/one/run.pof,1.0\n"
    _write(left / "budget/per-run-values/HV.csv", csv)
    _write(right / "budget/per-run-values/HV.csv", csv.replace("/one/", "/two/"))
    _write(left / "budget/manifest.json", '{"value": 1}')
    _write(right / "budget/manifest.json", '{"value": 1}')

    assert _compare(left, right) == []


def test_compare_reports_numeric_difference(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    _write(left / "values.csv", "value\n1.0\n")
    _write(right / "values.csv", "value\n2.0\n")

    assert _compare(left, right) == ["values.csv: values differ"]
