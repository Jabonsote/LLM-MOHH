from pathlib import Path

from scripts.analysis.compare_analysis_outputs import compare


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

    assert compare(left, right) == []


def test_compare_reports_numeric_difference(tmp_path: Path) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    _write(left / "values.csv", "value\n1.0\n")
    _write(right / "values.csv", "value\n2.0\n")

    assert compare(left, right) == ["values.csv: CSV rows differ"]
