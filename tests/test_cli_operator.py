"""CLI integration tests for semantic operator characterization."""

import json

import pytest

from mohh.cli import main


def test_cli_characterizes_operator_with_shared_semantic_benchmark(capsys):
    assert main(["operator", "characterize", "--operator", "cx"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["operator"] == "cx"
    assert result["calls"] == 8
    assert result["expected_offspring"] == 16


def test_cli_characterization_rejects_invalid_repetitions(capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["operator", "characterize", "--operator", "pmx", "--repetitions", "0"])
    assert "positive" in capsys.readouterr().err
