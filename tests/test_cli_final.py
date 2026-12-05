"""Focused CLI tests for configured final evaluation."""

import json
from pathlib import Path

import pytest

from mohh.cli import main
from mohh.datasets import build_manifest


def _configuration(operator_id: str = "cx") -> dict[str, object]:
    return {
        "dataset_root": "dataset",
        "manifest_path": "manifest.json",
        "dataset_split": "synthetic",
        "instance_ids": ["instance-1"],
        "candidates": [
            {
                "candidate_id": f"candidate-{method}",
                "method": method,
                "operator_id": (
                    operator_id
                    if method == "cx"
                    else method
                    if method == "pmx"
                    else f"{method}-op"
                ),
                "operator_artifact_id": f"artifact-{method}",
                **(
                    {"generator_moea_id": "moead", "representative": "Best"}
                    if method == "ge"
                    else {}
                ),
                **({"generator_model_id": "local-model"} if method == "llamea" else {}),
            }
            for method in ("ge", "llamea", "cx", "pmx")
        ],
        "evaluators": [
            {
                "evaluator_moea_id": "moead",
                "parameters": {"partitions": 1, "neighbors": 2, "generations": 1},
                "mutation_id": "none",
                "mutation_probability": 0.0,
                "crossover_probability": 1.0,
            }
        ],
        "repetitions": [{"repetition": 0, "seed": 42}],
        "budgets": [{"budget_id": "small", "evaluations": 2}],
        "sampling_configuration_id": "permutation-random-unique-v1",
        "paired_initial_population": True,
        "provenance": {},
    }


def _write_config(path: Path, operator_id: str = "cx") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset = path.parent / "dataset"
    dataset.mkdir(exist_ok=True)
    instance = dataset / "KC-small.txt"
    instance.write_text(
        "facilities: 3 objectives: 2\n0 1 2\n1 0 1\n2 1 0\n"
        "k=0\n0 2 1\n2 0 1\n1 1 0\n"
        "k=1\n0 1 3\n1 0 2\n3 2 0\n",
        encoding="utf-8",
    )
    manifest = build_manifest(
        dataset,
        [{"id": "instance-1", "path": instance.name, "split": "synthetic"}],
    )
    (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    path.write_text(json.dumps(_configuration(operator_id)), encoding="utf-8")
    return path


def test_final_validate_resolves_dataset_root_relative_to_config(tmp_path, capsys):
    config_path = _write_config(tmp_path / "design" / "final.json")

    assert main(["evaluate", "final", "validate", str(config_path)]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "configuration_valid"
    assert summary["validation_scope"] == (
        "schema, dataset, evaluator and declared matrix preflight"
    )
    assert summary["dataset_root"] == str((config_path.parent / "dataset").resolve())
    assert summary["candidates"] == 4


def test_final_validate_rejects_operator_id_mismatch(tmp_path, capsys):
    config_path = _write_config(tmp_path / "final.json", "module:arbitrary_code")

    with pytest.raises(SystemExit):
        main(["evaluate", "final", "validate", str(config_path)])

    assert "operator_id must match classical method 'cx'" in capsys.readouterr().err


def test_final_run_blocks_generated_candidates_without_trusted_resolver(
    tmp_path, capsys, monkeypatch
):
    import mohh.cli_final as cli_final

    config_path = _write_config(tmp_path / "design" / "final.json")
    monkeypatch.setattr(
        cli_final,
        "run_configured_final_evaluation",
        lambda *args, **kwargs: pytest.fail("runner must not receive unresolved code"),
    )
    with pytest.raises(SystemExit):
        main(
            [
                "evaluate",
                "final",
                "run",
                str(config_path),
                "--output-dir",
                str(tmp_path / "results"),
            ]
        )
    assert "will not treat a classical operator" in capsys.readouterr().err


def test_final_run_rejects_unavailable_operator_before_running(tmp_path, monkeypatch):
    import mohh.cli_final as cli_final

    config_path = _write_config(tmp_path / "final.json", "not-registered")
    monkeypatch.setattr(
        cli_final,
        "run_configured_final_evaluation",
        lambda *args, **kwargs: pytest.fail("runner must not be called"),
    )

    with pytest.raises(SystemExit):
        main(
            [
                "evaluate",
                "final",
                "run",
                str(config_path),
                "--output-dir",
                str(tmp_path / "results"),
            ]
        )


def test_cli_run_rejects_generated_candidate_without_resolver(tmp_path, capsys):
    config_path = _write_config(tmp_path / "final.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["candidates"][0]["method"] = "ge"
    config["candidates"][0]["generator_moea_id"] = "moead"
    config["candidates"][0]["representative"] = "Best"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(SystemExit):
        main(
            [
                "evaluate",
                "final",
                "run",
                str(config_path),
                "--output-dir",
                str(tmp_path / "results"),
            ]
        )

    assert "will not treat a classical operator" in capsys.readouterr().err
