"""Tests for the lightweight code-size report."""

from pathlib import Path

from scripts.quality.check_code_size import collect


def test_collect_reports_modules_and_definitions(tmp_path: Path):
    source = tmp_path / "sample.py"
    source.write_text(
        "class Sample:\n    def run(self):\n        return 1\n",
        encoding="utf-8",
    )

    rows = collect(tmp_path)

    assert (str(source), "module", 3) in rows
    assert any(path.endswith(":Sample") and kind == "class" for path, kind, _ in rows)
    assert any(path.endswith(":run") and kind == "function" for path, kind, _ in rows)
