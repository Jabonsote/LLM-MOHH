"""End-to-end tests for the configured GE CLI."""

import json
from pathlib import Path

import pytest

from mohh.cli.main import main
from mohh.core.identity import config_id
from mohh.evaluation import EvaluationContext
from mohh.experiments.ge_verification import artifact_hash, verify_run
from mohh.infrastructure.checkpoints import CheckpointIdentity, load_checkpoint
from mohh.infrastructure.checkpoints.codec import digest, encode
from mohh.search.ge import resolve_candidate_instance_result, resolve_initial_population


def _latest_checkpoint(directory: Path) -> Path:
    checkpoints = tuple(directory.glob("generation-*.json"))
    return max(checkpoints, key=lambda path: int(path.stem.removeprefix("generation-")))


def _configuration(tmp_path):
    grammar = tmp_path / "grammar.bnf"
    grammar.write_text("<start> ::= cx | pmx | ox\n", encoding="utf-8")
    config = {
        "grammar": "grammar.bnf",
        "profile": "smoke",
        "search": {
            "population_size": 2,
            "genome_length": 2,
            "generations": 1,
            "tournament_size": 1,
            "offspring_size": 1,
            "mutation_probability": 0.0,
            "reject_duplicate_phenotypes": False,
        },
        "instances": [
            {
                "id": "synthetic-2",
                "problem": {
                    "name": "mqap",
                    "parameters": {
                        "distance": [[0, 1], [1, 0]],
                        "flows": [[[0, 1], [1, 0]], [[0, 2], [2, 0]]],
                    },
                },
            }
        ],
        "moea": {
            "name": "moead",
            "parameters": {
                "partitions": 1,
                "neighbors": 2,
                "generations": 1,
            },
        },
        "evaluation": {"context_id": "ge-cli-test"},
        "seed": 42,
    }
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _create_run(tmp_path, capsys):
    config = _configuration(tmp_path)
    output = tmp_path / "integrity-run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    capsys.readouterr()
    return output


def _write_run(output, document):
    document["content_sha256"] = artifact_hash(document)
    (output / "run.json").write_text(json.dumps(document), encoding="utf-8")


def _rewrite_configuration(output, change):
    config_path = output / "config.resolved.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    change(config)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    run_path = output / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["configuration"] = config
    new_id = config_id({"configuration": config, "provenance": run["provenance"]})
    run["experiment_id"] = new_id
    checkpoint_path = output / run["checkpoint"]["path"]
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint.pop("checkpoint_sha256")
    checkpoint["identity"]["experiment_id"] = new_id
    checkpoint["checkpoint_sha256"] = digest(encode(checkpoint))
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    run["checkpoint"]["sha256"] = checkpoint["checkpoint_sha256"]
    run["content_sha256"] = artifact_hash(run)
    run_path.write_text(json.dumps(run), encoding="utf-8")


def _add_unknown_search_option(config):
    config["search"]["unrecognized_option"] = 7


def _replace_distance_integer_with_boolean(config):
    config["instances"][0]["problem"]["parameters"]["distance"][0][0] = True


def test_ge_cli_runs_and_verifies_a_persisted_search(tmp_path, capsys):
    config = _configuration(tmp_path)
    run = tmp_path / "result"
    assert main(["search", "ge", "run", str(config), "--output-dir", str(run)]) == 0
    assert main(["search", "ge", "verify", str(run)]) == 0
    result = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert result["result"]["generations"] == 1
    assert (run / "grammar.bnf").is_file()
    assert "OK" in capsys.readouterr().out


def test_versioned_ge_smoke_generates_composed_operators(tmp_path, capsys):
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "composed-ge"

    assert (
        main(
            [
                "search",
                "ge",
                "run",
                str(root / "tests/fixtures/ge-smoke.json"),
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    assert main(["search", "ge", "verify", str(output)]) == 0

    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    phenotypes = [item["phenotype"] for item in run["result"]["population"]]
    representatives = run["result"]["representatives"]
    assert phenotypes
    assert all(len(phenotype) > 1 for phenotype in phenotypes)
    assert run["schema"] == "ge-run-7"
    artifact_records = run["result"]["operator_artifacts"]
    assert set(artifact_records) == {"Best", "Middle", "Worst"}
    from mohh.infrastructure.operator_artifact_store import OperatorArtifactStore

    artifact_store = OperatorArtifactStore((output,))
    for record in artifact_records.values():
        artifact = artifact_store.load(record["operator_artifact_id"])
        assert list(artifact.phenotype) in phenotypes
    assert run["result"]["initial_population_plan_id"] is None
    checkpoint_path = output / run["checkpoint"]["path"]
    identity, checkpoint = load_checkpoint(
        checkpoint_path,
        expected_identity=CheckpointIdentity(run["experiment_id"], "ge-search-7"),
    )
    assert identity.experiment_id == run["experiment_id"]
    evaluator_context = checkpoint.evaluation_state["context"]
    context = EvaluationContext(
        evaluator_context["context_id"],
        tuple(evaluator_context["instance_ids"]),
        evaluator_context["moea_id"],
        evaluator_context["seed"],
        evaluator_context["budget_id"],
    )
    resolved = resolve_candidate_instance_result(
        checkpoint.evaluation_state,
        context,
        run["result"]["candidate_ids"][0],
        "synthetic-mqap-3",
    )
    assert resolved.solutions.ndim == 2
    initial = resolve_initial_population(
        checkpoint.evaluation_state, context, "synthetic-mqap-3"
    )
    assert initial.population.ndim == 2
    assert initial.objectives.ndim == 2
    assert len(checkpoint.evaluation_state["initial_populations"]) == 1
    assert resolved.weak_non_dominated == len(resolved.solutions)
    assert resolved.unique_solutions <= resolved.weak_non_dominated
    instance_result = run["result"]["instance_results"]["synthetic-mqap-3"]
    assert instance_result["seed"] == 42
    assert set(instance_result["ranks"]) == set(run["result"]["candidate_ids"])
    assert all("mapping" in item for item in run["result"]["population"])
    assert representatives["elite_size"] == 0
    assert representatives["best"] != representatives["worst"]
    checkpoint_document = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint_document.pop("checkpoint_sha256")
    saved_initial = checkpoint_document["state"]["evaluation_state"][
        "initial_populations"
    ]["synthetic-mqap-3"]
    saved_initial["population"][0][0] += 1
    checkpoint_document["checkpoint_sha256"] = digest(encode(checkpoint_document))
    checkpoint_path.write_text(json.dumps(checkpoint_document), encoding="utf-8")
    run["checkpoint"]["sha256"] = checkpoint_document["checkpoint_sha256"]
    run.pop("content_sha256")
    run["content_sha256"] = artifact_hash(run)
    (output / "run.json").write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["search", "ge", "verify", str(output)])
    capsys.readouterr()


def test_ge_verifier_rejects_modified_representative_operator_artifact(
    tmp_path, capsys
):
    from mohh.experiments.ge_verification import verify_run

    output = _create_run(tmp_path, capsys)
    document = json.loads((output / "run.json").read_text(encoding="utf-8"))
    artifact_id = document["result"]["operator_artifacts"]["Best"][
        "operator_artifact_id"
    ]
    generation = document["result"]["generations"]
    (
        output / "operators" / f"generation-{generation:04d}" / f"{artifact_id}.json"
    ).write_text("{}", encoding="utf-8")

    assert not verify_run(output)


def test_ge_verifier_rejects_unindexed_operator_artifacts(tmp_path, capsys):
    from mohh.experiments.ge_verification import verify_run

    output = _create_run(tmp_path, capsys)
    document = json.loads((output / "run.json").read_text(encoding="utf-8"))
    generation = document["result"]["generations"]
    (
        output / "operators" / f"generation-{generation:04d}" / "unindexed.json"
    ).write_text("{}", encoding="utf-8")

    assert not verify_run(output)


def test_ge_cli_rejects_existing_output_directory(tmp_path):
    config = _configuration(tmp_path)
    output = tmp_path / "occupied"
    output.mkdir()
    with pytest.raises(SystemExit):
        main(["search", "ge", "run", str(config), "--output-dir", str(output)])


def test_ge_cli_persists_failed_status_without_accepting_partial_run(
    tmp_path, monkeypatch
):
    import mohh.cli.ge as cli_ge

    config = _configuration(tmp_path)
    output = tmp_path / "failed-run"

    def fail_search(*args, **kwargs):
        checkpoint_dir = output / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "preserved.json").write_text("partial", encoding="utf-8")
        raise RuntimeError("synthetic search failure")

    monkeypatch.setattr(cli_ge, "run_configured_ge", fail_search)
    with pytest.raises(RuntimeError, match="synthetic search failure"):
        main(["search", "ge", "run", str(config), "--output-dir", str(output)])

    status = json.loads((output / "status.json").read_text(encoding="utf-8"))
    assert status == {
        "schema": "ge-run-status-1",
        "status": "failed",
        "stage": "search",
        "error": {
            "type": "RuntimeError",
            "message": "synthetic search failure",
        },
        "verifiable": False,
    }
    assert (output / "checkpoints" / "preserved.json").read_text() == "partial"
    assert not verify_run(output)


@pytest.mark.parametrize(
    "parameters",
    [
        {"population_size": 5},
        {"unknown_option": 1},
        {"partitions": 3, "neighbors": 5},
    ],
)
def test_ge_cli_rejects_invalid_effective_moea_config_before_output(
    tmp_path, parameters
):
    config = _configuration(tmp_path)
    value = json.loads(config.read_text(encoding="utf-8"))
    value["moea"]["parameters"] = parameters
    config.write_text(json.dumps(value), encoding="utf-8")
    output = tmp_path / "not-created"

    with pytest.raises(SystemExit):
        main(["search", "ge", "run", str(config), "--output-dir", str(output)])

    assert not output.exists()


def test_ge_validate_reports_dimensions_without_dumping_instance_matrices(
    tmp_path, capsys
):
    config = _configuration(tmp_path)

    assert main(["search", "ge", "validate", str(config)]) == 0

    output = capsys.readouterr().out
    assert '"objectives": 2' in output
    assert '"distance"' not in output


def test_ge_run_verification_detects_tampered_result(tmp_path):
    config = _configuration(tmp_path)
    output = tmp_path / "run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    artifact = output / "run.json"
    artifact.write_text(
        artifact.read_text(encoding="utf-8").replace(
            '"generations": 1', '"generations": 9'
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        main(["search", "ge", "verify", str(output)])


def test_ge_run_preserves_and_hashes_original_grammar_bytes(tmp_path, capsys):
    config = _configuration(tmp_path)
    grammar = tmp_path / "grammar.bnf"
    source = grammar.read_bytes().replace(b"\n", b"\r\n").rstrip(b"\r\n")
    grammar.write_bytes(source)
    output = tmp_path / "run"

    main(["search", "ge", "run", str(config), "--output-dir", str(output)])

    assert (output / "grammar.bnf").read_bytes() == source
    assert verify_run(output)
    capsys.readouterr()


@pytest.mark.parametrize(
    "artifact", ["grammar.bnf", "config.resolved.json", "provenance.json"]
)
def test_ge_run_verification_requires_every_referenced_artifact(
    tmp_path, artifact, capsys
):
    config = _configuration(tmp_path)
    output = tmp_path / "run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    capsys.readouterr()

    (output / artifact).unlink()

    assert not verify_run(output)


def test_ge_run_verification_rejects_inconsistent_content_even_with_new_checksum(
    tmp_path, capsys
):
    config = _configuration(tmp_path)
    output = tmp_path / "run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    artifact = output / "run.json"
    document = json.loads(artifact.read_text(encoding="utf-8"))
    document["result"]["fitness"][document["result"]["candidate_ids"][0]] = 99.0
    document["content_sha256"] = artifact_hash(document)
    artifact.write_text(json.dumps(document), encoding="utf-8")
    capsys.readouterr()

    assert not verify_run(output)


def test_ge_run_verification_rejects_checkpoint_path_traversal(tmp_path, capsys):
    config = _configuration(tmp_path)
    output = tmp_path / "run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    artifact = output / "run.json"
    document = json.loads(artifact.read_text(encoding="utf-8"))
    document["checkpoint"]["path"] = "../run.json"
    document["content_sha256"] = artifact_hash(document)
    artifact.write_text(json.dumps(document), encoding="utf-8")
    capsys.readouterr()

    assert not verify_run(output)


def test_ge_run_verification_rejects_symlinked_manifest_artifact(tmp_path, capsys):
    config = _configuration(tmp_path)
    output = tmp_path / "run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    capsys.readouterr()
    original = output / "config.resolved.json"
    moved = tmp_path / "config.resolved.json"
    original.rename(moved)
    original.symlink_to(moved)

    assert not verify_run(output)


def test_ge_run_verification_rejects_symlinked_checkpoint_file(tmp_path, capsys):
    config = _configuration(tmp_path)
    output = tmp_path / "run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    capsys.readouterr()
    checkpoint = _latest_checkpoint(output / "checkpoints")
    copied = checkpoint.with_name("checkpoint-copy.json")
    copied.write_bytes(checkpoint.read_bytes())
    checkpoint.unlink()
    checkpoint.symlink_to(copied.name)

    assert not verify_run(output)


def test_ge_run_verification_rejects_checkpoint_search_config_mismatch(
    tmp_path, capsys
):
    config = _configuration(tmp_path)
    output = tmp_path / "run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    capsys.readouterr()
    run_path = output / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    checkpoint = output / run["checkpoint"]["path"]
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    saved["state"]["search_config"]["mutation_probability"] = 0.5
    unsigned = {
        key: value for key, value in saved.items() if key != "checkpoint_sha256"
    }
    saved["checkpoint_sha256"] = digest(encode(unsigned))
    checkpoint.write_text(json.dumps(saved), encoding="utf-8")
    run["checkpoint"]["sha256"] = saved["checkpoint_sha256"]
    run["content_sha256"] = artifact_hash(run)
    run_path.write_text(json.dumps(run), encoding="utf-8")

    assert not verify_run(output)


def test_ge_run_verification_rejects_unknown_resolved_option_with_rehashed_artifacts(
    tmp_path, capsys
):
    output = _create_run(tmp_path, capsys)
    _rewrite_configuration(output, _add_unknown_search_option)
    assert not verify_run(output)


def test_ge_run_verification_rejects_boolean_inside_problem_matrix_when_rehashed(
    tmp_path, capsys
):
    output = _create_run(tmp_path, capsys)
    _rewrite_configuration(output, _replace_distance_integer_with_boolean)
    assert not verify_run(output)


def test_ge_run_verification_rejects_boolean_generation(tmp_path, capsys):
    config = _configuration(tmp_path)
    output = tmp_path / "run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    capsys.readouterr()
    run_path = output / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["result"]["generations"] = True
    run["content_sha256"] = artifact_hash(run)
    run_path.write_text(json.dumps(run), encoding="utf-8")

    assert not verify_run(output)


@pytest.mark.parametrize("field", ("checkpoint_generation", "objective_evaluations"))
def test_ge_run_verification_rejects_boolean_budget_counters(tmp_path, capsys, field):
    config = _configuration(tmp_path)
    output = tmp_path / "run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    capsys.readouterr()
    run_path = output / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    key = "generation" if field == "checkpoint_generation" else field
    section = "checkpoint" if field == "checkpoint_generation" else "result"
    run[section][key] = True
    run["content_sha256"] = artifact_hash(run)
    run_path.write_text(json.dumps(run), encoding="utf-8")

    assert not verify_run(output)


def test_ge_run_verification_rejects_boolean_codon(tmp_path, capsys):
    config = _configuration(tmp_path)
    output = tmp_path / "run"
    main(["search", "ge", "run", str(config), "--output-dir", str(output)])
    capsys.readouterr()
    run_path = output / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["result"]["population"][0]["genome"][0] = False
    run["content_sha256"] = artifact_hash(run)
    run_path.write_text(json.dumps(run), encoding="utf-8")

    assert not verify_run(output)


def test_ge_run_verification_rejects_invalid_schema_with_valid_checksum(
    tmp_path, capsys
):
    output = _create_run(tmp_path, capsys)
    run_path = output / "run.json"
    document = json.loads(run_path.read_text(encoding="utf-8"))
    document["schema"] = "ge-run-unknown"
    _write_run(output, document)

    assert not verify_run(output)


@pytest.mark.parametrize("section", ["checkpoint", "result"])
def test_ge_run_verification_rejects_unknown_nested_fields_with_valid_checksum(
    tmp_path, capsys, section
):
    output = _create_run(tmp_path, capsys)
    run_path = output / "run.json"
    document = json.loads(run_path.read_text(encoding="utf-8"))
    document[section]["unversioned_extension"] = {"value": 1}
    _write_run(output, document)

    assert not verify_run(output)


def test_ge_run_verification_rejects_missing_manifest_field_with_valid_checksum(
    tmp_path, capsys
):
    output = _create_run(tmp_path, capsys)
    run_path = output / "run.json"
    document = json.loads(run_path.read_text(encoding="utf-8"))
    del document["provenance"]
    _write_run(output, document)

    assert not verify_run(output)


@pytest.mark.parametrize(
    ("artifact", "replacement"),
    [
        ("config.resolved.json", {"seed": 100}),
        ("provenance.json", {"code_sha256": "0" * 64}),
    ],
)
def test_ge_run_verification_rejects_artifact_divergent_from_manifest(
    tmp_path, capsys, artifact, replacement
):
    output = _create_run(tmp_path, capsys)
    path = output / artifact
    document = json.loads(path.read_text(encoding="utf-8"))
    document.update(replacement)
    path.write_text(json.dumps(document), encoding="utf-8")

    assert not verify_run(output)


@pytest.mark.parametrize("field", ("configuration", "provenance"))
def test_ge_run_verification_rejects_embedded_identity_divergence_with_new_checksum(
    tmp_path, capsys, field
):
    output = _create_run(tmp_path, capsys)
    run_path = output / "run.json"
    document = json.loads(run_path.read_text(encoding="utf-8"))
    if field == "configuration":
        document[field]["seed"] = 100
    else:
        document[field]["code_sha256"] = "0" * 64
    _write_run(output, document)

    assert not verify_run(output)


def test_ge_run_verification_rejects_grammar_hash_divergence_with_new_checksum(
    tmp_path, capsys
):
    output = _create_run(tmp_path, capsys)
    run_path = output / "run.json"
    document = json.loads(run_path.read_text(encoding="utf-8"))
    document["grammar_sha256"] = "0" * 64
    _write_run(output, document)

    assert not verify_run(output)


def test_ge_run_verification_rejects_changed_grammar_bytes(tmp_path, capsys):
    output = _create_run(tmp_path, capsys)
    grammar = output / "grammar.bnf"
    grammar.write_bytes(grammar.read_bytes() + b"# changed\n")

    assert not verify_run(output)
