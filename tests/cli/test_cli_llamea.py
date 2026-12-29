"""Public command-line contract for configured LLaMEA experiments."""

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mohh.cli.main import main
from mohh.cli.parser import build_parser
from mohh.cli.llamea import _materialize_resume_configuration


def _configuration() -> dict[str, object]:
    return {
        "schema_version": "llamea-experiment-1",
        "profile": "smoke",
        "search": {"iterations": 2, "accept_equal": False, "generation_retries": 1},
        "generation": {
            "provider": "ollama",
            "model": "local-model",
            "parameters": {"temperature": 0},
            "max_requests": 3,
            "endpoint": "http://127.0.0.1:11434",
        },
        "instances": [
            {
                "id": "train-small",
                "problem": {"name": "mqap", "parameters": {"size": 4}},
            }
        ],
        "moea": {"name": "moead", "parameters": {"generations": 2}},
        "evaluation": {"context_id": "cli-llamea", "dataset_split": "synthetic"},
        "initial_source": "initial/crossover.py",
        "seed": 42,
        "feedback": {"policy": "disabled"},
        "sandbox": {
            "max_seconds": 2,
            "max_output_bytes": 16384,
            "max_memory_bytes": 256000000,
        },
    }


def _write_configuration(directory: Path) -> Path:
    source = directory / "initial" / "crossover.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "def crossover(parent_a, parent_b, random_seed):\n"
        "    return parent_a, parent_b\n",
        encoding="utf-8",
    )
    path = directory / "llamea.json"
    path.write_text(json.dumps(_configuration()), encoding="utf-8")
    return path


def test_parser_exposes_public_llamea_validate_and_run_commands(tmp_path):
    config = tmp_path / "experiment.json"
    parser = build_parser()

    validate = parser.parse_args(["search", "llamea", "validate", str(config)])
    run = parser.parse_args(
        ["search", "llamea", "run", str(config), "--output-dir", str(tmp_path)]
    )
    resume = parser.parse_args(
        [
            "search",
            "llamea",
            "resume",
            str(tmp_path / "source-run"),
            "--configuration",
            str(config),
            "--output-dir",
            str(tmp_path / "resumed"),
        ]
    )

    assert (validate.search_method, validate.llamea_action) == ("llamea", "validate")
    assert (run.search_method, run.llamea_action) == ("llamea", "run")
    assert run.output_dir == tmp_path
    assert (resume.search_method, resume.llamea_action) == ("llamea", "resume")
    assert resume.run_dir == tmp_path / "source-run"
    assert resume.configuration == config
    assert resume.output_dir == tmp_path / "resumed"


def test_parser_requires_output_directory_for_run():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["search", "llamea", "run", "experiment.json"])


def test_validate_checks_schema_and_inert_source_without_running_search(
    tmp_path, capsys, monkeypatch
):
    config_path = _write_configuration(tmp_path)
    original_import = builtins.__import__

    def reject_runner_import(name, *args, **kwargs):
        if name == "mohh.experiments.llamea":
            pytest.fail("validate must not import or start the runner")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_runner_import)

    assert main(["search", "llamea", "validate", str(config_path)]) == 0

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "configuration_valid"
    assert result["provider"] == "ollama"
    assert result["model"] == "local-model"
    assert result["dataset_split"] == "synthetic"
    assert len(result["initial_operator_sha256"]) == 64


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda value: value.update(unrecognized=True), "schema is invalid"),
        (
            lambda value: value["evaluation"].update(dataset_split="test"),
            "train or synthetic",
        ),
    ],
)
def test_validate_rejects_unknown_fields_and_test_split(
    tmp_path, capsys, change, message
):
    config_path = _write_configuration(tmp_path)
    values = _configuration()
    change(values)
    config_path.write_text(json.dumps(values), encoding="utf-8")

    with pytest.raises(SystemExit):
        main(["search", "llamea", "validate", str(config_path)])

    assert message in capsys.readouterr().err


def test_validate_rejects_duplicate_json_keys(tmp_path, capsys):
    config_path = _write_configuration(tmp_path)
    config_path.write_text('{"schema_version":"x","schema_version":"y"}')

    with pytest.raises(SystemExit):
        main(["search", "llamea", "validate", str(config_path)])

    assert "duplicate key" in capsys.readouterr().err


def test_validate_rejects_invalid_initial_operator_structure(tmp_path, capsys):
    config_path = _write_configuration(tmp_path)
    source = tmp_path / "initial" / "crossover.py"
    source.write_text(
        "import os\n"
        "def crossover(parent_a, parent_b, random_seed):\n"
        "    return parent_a, parent_b\n",
        encoding="utf-8",
    )

    with pytest.raises(SystemExit):
        main(["search", "llamea", "validate", str(config_path)])

    assert "import" in capsys.readouterr().err


def test_run_uses_json_config_and_prints_result_and_output_path(
    tmp_path, capsys, monkeypatch
):
    import mohh.experiments.llamea as llamea

    config_path = _write_configuration(tmp_path)
    output = tmp_path / "results"
    observed = {}

    def fake_run(config, **kwargs):
        observed["config"] = config
        observed.update(kwargs)
        return SimpleNamespace(
            iterations=2,
            incumbent=SimpleNamespace(artifact_sha256="a" * 64),
        )

    monkeypatch.setattr(llamea, "run_llamea_experiment", fake_run)

    assert (
        main(
            [
                "search",
                "llamea",
                "run",
                str(config_path),
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )

    result = json.loads(capsys.readouterr().out)
    assert observed["config"].generation.provider == "ollama"
    assert observed["config"].generation.model == "local-model"
    assert observed["configuration_directory"] == tmp_path
    assert observed["output_root"] == output
    assert result == {
        "incumbent_sha256": "a" * 64,
        "iterations": 2,
        "output_dir": str(output),
        "status": "completed",
    }


def test_resume_reuses_configuration_and_reports_source_run(
    tmp_path, capsys, monkeypatch
):
    import mohh.experiments.llamea as llamea

    config_path = _write_configuration(tmp_path)
    source_run = tmp_path / "source-run"
    output = tmp_path / "resumed"
    observed = {}

    def fake_run(config, **kwargs):
        observed["config"] = config
        observed.update(kwargs)
        return SimpleNamespace(
            iterations=2,
            incumbent=SimpleNamespace(artifact_sha256="b" * 64),
        )

    monkeypatch.setattr(llamea, "run_llamea_experiment", fake_run)

    assert (
        main(
            [
                "search",
                "llamea",
                "resume",
                str(source_run),
                "--configuration",
                str(config_path),
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )

    result = json.loads(capsys.readouterr().out)
    assert observed["configuration_directory"] == tmp_path
    assert observed["output_root"] == output
    assert observed["resume_from"] == source_run
    assert result["resumed_from"] == str(source_run)


def test_resume_materializes_sources_from_checkpoint(tmp_path):
    source_config = tmp_path / "saved.json"
    source_config.write_text(
        json.dumps(
            {
                "initial_source": "sources/initial.py",
                "strong_priors": ["sources/prior.py"],
                "initial_source_sha256": "a" * 64,
                "strong_prior_source_sha256": ["b" * 64],
            }
        ),
        encoding="utf-8",
    )
    run = tmp_path / "experiment" / "runs" / "seed-42"
    artifacts = run / "operators" / "generation-0000"
    artifacts.mkdir(parents=True)
    (artifacts / ("a" * 64 + ".py")).write_text("initial", encoding="utf-8")
    (artifacts / ("b" * 64 + ".py")).write_text("prior", encoding="utf-8")

    materialized = _materialize_resume_configuration(source_config, run)

    assert materialized.parent == run.parent.parent / "resume-sources"
    assert (materialized.parent / "sources/initial.py").read_text() == "initial"
    assert (materialized.parent / "sources/prior.py").read_text() == "prior"
