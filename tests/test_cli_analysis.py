"""CLI integration test for analysis report generation."""

import json

from mohh.cli.main import main


def test_cli_builds_analysis_report_from_persisted_observations(tmp_path, capsys):
    source = tmp_path / "observations.json"
    source.write_text(json.dumps({"hv": [1.0, None, 3.0]}), encoding="utf-8")
    assert (
        main(
            [
                "analysis-report",
                str(source),
                "--experiment-id",
                "exp-1",
                "--commit",
                "abc",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["summaries"]["hv"]["missing"] == 1
