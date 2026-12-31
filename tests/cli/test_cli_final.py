"""Focused CLI tests for configured final evaluation."""

import ast
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from mohh.cli.main import main
from mohh.data.datasets import build_manifest
from mohh.experiments.final_observation_reader import read_final_observations
from mohh.experiments.final_run_config import parse_final_run_config
from mohh.experiments.store import ExperimentRun
from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import SandboxCapability
from mohh.infrastructure.sandboxed_permutation import SandboxedPermutationCrossover
from mohh.infrastructure.sandboxed_permutation_protocol import RESULT_MARKER
from mohh.moea.checkpoints import MoeaCheckpoint
from mohh.moea.moead_contract import MoeadContractAdapter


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
        "workers": 1,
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


def test_final_run_requires_content_addressed_generated_artifacts(
    tmp_path, capsys, monkeypatch
):
    import mohh.cli.final as cli_final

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
    assert "requires an operator artifact directory" in capsys.readouterr().err


def test_final_run_resolves_ge_and_llamea_artifacts_before_dispatch(
    tmp_path, capsys, monkeypatch
):
    import mohh.cli.final as cli_final

    config_path = _write_config(tmp_path / "final.json")
    monkeypatch.setattr(
        cli_final,
        "resolve_final_design",
        lambda *_args: pytest.fail("the runner owns final-design resolution"),
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    ge_artifact = GEPermutationArtifact.create(("cx", "pmx"))
    llamea_artifact = PermutationSourceArtifact.create(
        "def crossover(parent_a, parent_b, random_seed):\n"
        "    return parent_a, parent_b\n"
    )
    config["candidates"][0]["operator_artifact_id"] = ge_artifact.artifact_sha256
    config["candidates"][1]["operator_artifact_id"] = llamea_artifact.artifact_sha256
    config_path.write_text(json.dumps(config), encoding="utf-8")
    artifact_root = tmp_path / "artifacts"
    operators = artifact_root / "operators"
    operators.mkdir(parents=True)
    for artifact in (ge_artifact, llamea_artifact):
        (operators / f"{artifact.artifact_sha256}.json").write_text(
            json.dumps(artifact.to_payload()), encoding="utf-8"
        )

    class UnusedSandbox:
        def execute(self, *_args):
            raise AssertionError("sandbox probe is stubbed for this CLI test")

    monkeypatch.setattr(cli_final, "sandbox_from_environment", lambda: UnusedSandbox())
    monkeypatch.setattr(
        cli_final, "probe_sandbox", lambda *_args: SandboxCapability(True, "test")
    )

    def dispatch(config, output_root, *, operator_resolver):
        ge_operator, llamea_operator, *_ = (
            operator_resolver(candidate) for candidate in config.candidates
        )
        assert callable(ge_operator)
        assert isinstance(llamea_operator, SandboxedPermutationCrossover)
        return SimpleNamespace(run=SimpleNamespace(directory=output_root))

    monkeypatch.setattr(cli_final, "run_configured_final_evaluation", dispatch)
    assert (
        main(
            [
                "evaluate",
                "final",
                "run",
                str(config_path),
                "--output-dir",
                str(tmp_path / "results"),
                "--operator-artifact-dir",
                str(artifact_root),
            ]
        )
        == 0
    )
    assert str(tmp_path / "results") in capsys.readouterr().out


def test_final_resume_cli_uses_persisted_config_and_artifact_roots(
    tmp_path, capsys, monkeypatch
):
    import mohh.cli.final as cli_final

    config = parse_final_run_config(_configuration())
    source = tmp_path / "source-run"
    output = tmp_path / "resume-output"
    artifact_root = tmp_path / "operators"
    resume_state = SimpleNamespace(config=config)
    calls = {}

    class UnusedSandbox:
        pass

    monkeypatch.setattr(cli_final, "load_partial_final_run", lambda path: resume_state)
    monkeypatch.setattr(cli_final, "sandbox_from_environment", lambda: UnusedSandbox())
    monkeypatch.setattr(
        cli_final, "probe_sandbox", lambda *_args: SandboxCapability(True, "test")
    )
    monkeypatch.setattr(
        cli_final,
        "build_final_operator_resolver",
        lambda candidates, **kwargs: (
            calls.update(candidates=candidates, artifact_roots=kwargs["artifact_roots"])
            or (lambda _candidate: lambda *_args: None)
        ),
    )
    monkeypatch.setattr(
        cli_final,
        "run_configured_final_evaluation",
        lambda received_config, output_root, **kwargs: (
            calls.update(
                config=received_config,
                output_root=output_root,
                resume_state=kwargs["resume_state"],
            )
            or SimpleNamespace(run=SimpleNamespace(directory=output))
        ),
    )

    assert (
        main(
            [
                "evaluate",
                "final",
                "resume",
                str(source),
                "--output-dir",
                str(output),
                "--operator-artifact-dir",
                str(artifact_root),
            ]
        )
        == 0
    )
    assert calls["config"] is config
    assert calls["output_root"] == output
    assert calls["resume_state"] is resume_state
    assert calls["artifact_roots"] == [artifact_root]
    assert str(output) in capsys.readouterr().out


def test_final_resume_cli_completes_a_real_partial_run(tmp_path, capsys, monkeypatch):
    import mohh.cli.final as cli_final

    config_path = _write_config(tmp_path / "final.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    ge_artifact = GEPermutationArtifact.create(("cx", "pmx"))
    llamea_artifact = PermutationSourceArtifact.create(
        "def crossover(parent_a, parent_b, random_seed):\n"
        "    return parent_a, parent_b\n"
    )
    config["candidates"][0]["operator_artifact_id"] = ge_artifact.artifact_sha256
    config["candidates"][1]["operator_artifact_id"] = llamea_artifact.artifact_sha256
    config_path.write_text(json.dumps(config), encoding="utf-8")
    artifact_root = tmp_path / "artifacts"
    operator_root = artifact_root / "operators"
    operator_root.mkdir(parents=True)
    for artifact in (ge_artifact, llamea_artifact):
        (operator_root / f"{artifact.artifact_sha256}.json").write_text(
            json.dumps(artifact.to_payload()), encoding="utf-8"
        )

    class DeterministicSandbox:
        def execute(self, payload, _policy):
            tree = ast.parse(payload)
            input_assignment = next(
                node
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "_inputs"
                    for target in node.targets
                )
            )
            inputs = ast.literal_eval(input_assignment.value)
            children = [(first, second) for first, second, _seed in inputs]
            stdout = f"{RESULT_MARKER}{children!r}\n".encode()
            return SimpleNamespace(returncode=0, stdout=stdout, stderr=b"")

    monkeypatch.setattr(
        cli_final, "sandbox_from_environment", lambda: DeterministicSandbox()
    )
    monkeypatch.setattr(
        cli_final, "probe_sandbox", lambda *_args: SandboxCapability(True, "test")
    )

    original_run = MoeadContractAdapter.run
    run_count = 0

    def run_with_one_missing_checkpoint(self, problem, seed):
        nonlocal run_count
        result = original_run(self, problem, seed)
        run_count += 1
        if run_count != 1:
            return result
        first = result.checkpoints[0]
        missing = MoeaCheckpoint(
            first.requested_evaluations, None, None, None, None, None, None
        )
        return replace(result, checkpoints=(missing, *result.checkpoints[1:]))

    monkeypatch.setattr(MoeadContractAdapter, "run", run_with_one_missing_checkpoint)
    assert (
        main(
            [
                "evaluate",
                "final",
                "run",
                str(config_path),
                "--output-dir",
                str(tmp_path / "partial-results"),
                "--operator-artifact-dir",
                str(artifact_root),
            ]
        )
        == 0
    )
    partial_path = Path(capsys.readouterr().out.strip())
    partial_state = cli_final.load_partial_final_run(partial_path)
    assert len(partial_state.history.completed_cell_keys) == 3

    assert (
        main(
            [
                "evaluate",
                "final",
                "resume",
                str(partial_path),
                "--output-dir",
                str(tmp_path / "resumed-results"),
                "--operator-artifact-dir",
                str(artifact_root),
            ]
        )
        == 0
    )
    resumed_path = Path(capsys.readouterr().out.strip())
    resumed_run = ExperimentRun(
        resumed_path.parent.parent.name, resumed_path.name, resumed_path
    )

    assert run_count == 4
    assert resumed_run.verify()
    assert (
        len(read_final_observations(resumed_path / "raw/final-observations.json")) == 4
    )
    lineage = json.loads(
        (resumed_path / "events/resume-lineage.json").read_text(encoding="utf-8")
    )
    assert lineage["source_run_id"] == partial_path.name
    assert lineage["reused_cell_count"] == 3
    assert lineage["retried_cell_count"] == 1


def test_final_run_rejects_unavailable_operator_before_running(tmp_path, monkeypatch):
    import mohh.cli.final as cli_final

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


def test_cli_run_requires_artifacts_for_generated_candidates(tmp_path, capsys):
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

    assert "requires an operator artifact directory" in capsys.readouterr().err
