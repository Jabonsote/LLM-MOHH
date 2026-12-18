"""CLI tests for grammar inspection and validation."""

import json
from pathlib import Path

from mohh.cli.main import main


def test_cli_inspects_grammar(tmp_path, capsys):
    source = tmp_path / "grammar.bnf"
    source.write_text("<start> ::= cx | pmx\n", encoding="utf-8")
    assert main(["grammar", "inspect", str(source)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["production_count"] == 2


def test_cli_validates_grammar(tmp_path, capsys):
    source = tmp_path / "grammar.bnf"
    source.write_text("<start> ::= cx\n", encoding="utf-8")
    assert main(["grammar", "validate", str(source)]) == 0
    assert capsys.readouterr().out.strip() == "OK"


def test_cli_samples_grammar_and_persists_observations(tmp_path, capsys):
    source = tmp_path / "grammar.bnf"
    output = tmp_path / "sampling.json"
    source.write_text("<start> ::= cx | pmx\n", encoding="utf-8")
    assert (
        main(
            [
                "grammar",
                "sample",
                str(source),
                "--samples",
                "3",
                "--genome-length",
                "2",
                "--seed",
                "7",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["summary"]["attempts"] == 3
    assert len(result["observations"]) == 3
    assert output.exists()


def test_cli_samples_versioned_synthetic_composition_grammar(tmp_path, capsys):
    grammar = (
        Path(__file__).parents[1] / "fixtures/grammars/synthetic_composition_v1.bnf"
    )
    output = tmp_path / "composition-samples.json"
    assert (
        main(
            [
                "grammar",
                "sample",
                str(grammar),
                "--samples",
                "64",
                "--genome-length",
                "4",
                "--seed",
                "42",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["summary"]["attempts"] == 64
    assert result["summary"]["valid"] == 64
    assert result["grammar_id"]
    assert json.loads(output.read_text(encoding="utf-8")) == result


def test_cli_compares_grammar_metrics_and_probabilities(tmp_path, capsys):
    first = tmp_path / "first.bnf"
    second = tmp_path / "second.bnf"
    first.write_text("<start> ::= cx | pmx\n", encoding="utf-8")
    second.write_text("<start> ::= cx | pmx | ox\n", encoding="utf-8")
    assert main(["grammar", "compare", str(first), str(second)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["first"]["production_count"] == 2
    assert result["second"]["production_count"] == 3
    assert result["probabilities"]["start"]["second"] == [86 / 256, 85 / 256, 85 / 256]


def test_cli_runs_reproducible_grammar_random_walk(tmp_path, capsys):
    source = tmp_path / "grammar.bnf"
    source.write_text("<start> ::= cx | pmx\n", encoding="utf-8")
    arguments = [
        "grammar",
        "random-walk",
        str(source),
        "--genome",
        "1",
        "2",
        "3",
        "--steps",
        "2",
        "--seed",
        "9",
    ]
    assert main(arguments) == 0
    first = json.loads(capsys.readouterr().out)
    assert main(arguments) == 0
    second = json.loads(capsys.readouterr().out)
    assert first == second
    assert first["schema_version"] == 1
    assert len(first["observations"]) == 3


def test_cli_persists_random_walk_with_grammar_identity(tmp_path, capsys):
    grammar = (
        Path(__file__).parents[1] / "fixtures/grammars/synthetic_composition_v1.bnf"
    )
    output = tmp_path / "walk.json"
    assert (
        main(
            [
                "grammar",
                "random-walk",
                str(grammar),
                "--genome",
                "22",
                "198",
                "167",
                "112",
                "--steps",
                "5",
                "--seed",
                "42",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved == result
    assert result["grammar_id"]
    assert result["steps"] == 5
    assert len(result["observations"]) == 6
