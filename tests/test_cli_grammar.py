"""CLI tests for grammar inspection and validation."""

import json

from mohh.cli import main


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
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["summary"]["attempts"] == 3
    assert len(result["observations"]) == 3
