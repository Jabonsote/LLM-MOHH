"""Edge cases for persisted GE result and checkpoint consistency."""

import json
import shutil
from pathlib import Path
from typing import Any, Callable

import pytest

from mohh.cli import main
from mohh.experiments.ge_verification import artifact_hash, verify_run
from mohh.infrastructure.checkpoints.codec import digest, encode


def _write_configuration(directory: Path) -> Path:
    grammar = directory / "grammar.bnf"
    grammar.write_text("<start> ::= cx | pmx | ox\n", encoding="utf-8")
    config: dict[str, Any] = {
        "grammar": "grammar.bnf",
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
                        "flows": [
                            [[0, 1], [1, 0]],
                            [[0, 2], [2, 0]],
                        ],
                    },
                },
            }
        ],
        "moea": {
            "name": "moead",
            "parameters": {"partitions": 1, "neighbors": 2, "generations": 1},
        },
        "evaluation": {"context_id": "result-validation-edge-test"},
        "seed": 42,
    }
    path = directory / "experiment.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def valid_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("ge-result-validation-base")
    config = _write_configuration(directory)
    output = directory / "run"
    assert main(["search", "ge", "run", str(config), "--output-dir", str(output)]) == 0
    assert verify_run(output)
    return output


@pytest.fixture
def run_copy(valid_run: Path, tmp_path: Path) -> Path:
    output = tmp_path / "run"
    shutil.copytree(valid_run, output)
    return output


def _read_run(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "run.json").read_text(encoding="utf-8"))


def _write_run(directory: Path, document: dict[str, Any]) -> None:
    document["content_sha256"] = artifact_hash(document)
    (directory / "run.json").write_text(json.dumps(document), encoding="utf-8")


def _rewrite_checkpoint(
    directory: Path, document: dict[str, Any], change: Callable[[dict[str, Any]], None]
) -> None:
    checkpoint_path = directory / document["checkpoint"]["path"]
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    change(checkpoint)
    unsigned = {
        key: value for key, value in checkpoint.items() if key != "checkpoint_sha256"
    }
    checkpoint["checkpoint_sha256"] = digest(encode(unsigned))
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    document["checkpoint"]["sha256"] = checkpoint["checkpoint_sha256"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("generations", True),
        ("objective_evaluations", False),
    ],
)
def test_result_counters_require_exact_integer_types(
    run_copy: Path, field: str, value: bool
) -> None:
    document = _read_run(run_copy)
    document["result"][field] = value
    _write_run(run_copy, document)

    assert not verify_run(run_copy)


def test_checkpoint_generation_requires_exact_integer_type(run_copy: Path) -> None:
    document = _read_run(run_copy)
    document["checkpoint"]["generation"] = True
    _write_run(run_copy, document)

    assert not verify_run(run_copy)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda result: result.update(candidate_ids="not-a-list"),
        lambda result: result.update(
            candidate_ids=[result["candidate_ids"][0]] * len(result["candidate_ids"])
        ),
        lambda result: result["candidate_ids"].reverse(),
        lambda result: result.update(ranking_snapshot_id="different-snapshot"),
    ],
    ids=(
        "candidate-container-type",
        "duplicate-candidate-id",
        "cohort-order",
        "snapshot-id",
    ),
)
def test_result_requires_the_exact_ranked_cohort(
    run_copy: Path, mutate: Callable[[dict[str, Any]], None]
) -> None:
    document = _read_run(run_copy)
    mutate(document["result"])
    _write_run(run_copy, document)

    assert not verify_run(run_copy)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ranks", {"replace": True}),
        ("fitness", {"replace": False}),
    ],
)
def test_result_rejects_boolean_ranking_numbers(
    run_copy: Path, field: str, value: dict[str, bool]
) -> None:
    document = _read_run(run_copy)
    candidate = document["result"]["candidate_ids"][0]
    document["result"][field][candidate] = next(iter(value.values()))
    _write_run(run_copy, document)

    assert not verify_run(run_copy)


def test_result_rejects_fitness_that_differs_from_checkpoint(run_copy: Path) -> None:
    document = _read_run(run_copy)
    candidate = document["result"]["candidate_ids"][0]
    document["result"]["fitness"][candidate] += 0.25
    _write_run(run_copy, document)

    assert not verify_run(run_copy)


def test_result_rejects_representatives_that_do_not_match_elite_indices(
    run_copy: Path,
) -> None:
    document = _read_run(run_copy)
    document["result"]["representatives"]["middle"] = "not-the-elite-middle"
    _write_run(run_copy, document)

    assert not verify_run(run_copy)


def test_verifier_keeps_ge_run_v1_compatibility(run_copy: Path) -> None:
    document = _read_run(run_copy)
    document["schema"] = "ge-run-1"
    document["result"].pop("representatives")
    document["result"].pop("instance_results")
    for individual in document["result"]["population"]:
        individual.pop("mapping")
    _write_run(run_copy, document)

    assert verify_run(run_copy)


def test_verifier_keeps_ge_run_v2_compatibility(run_copy: Path) -> None:
    document = _read_run(run_copy)
    document["schema"] = "ge-run-2"
    document["result"].pop("instance_results")
    for individual in document["result"]["population"]:
        individual.pop("mapping")
    _write_run(run_copy, document)

    assert verify_run(run_copy)


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("seed",), True),
        (("archive_id",), "wrong-archive"),
        (("ranks",), {"not-a-candidate": 1}),
        (("nadir",), [True, 2.0]),
    ),
)
def test_instance_results_are_checked_against_checkpoint(
    run_copy: Path, path: tuple[str, ...], value: Any
) -> None:
    document = _read_run(run_copy)
    instance = next(iter(document["result"]["instance_results"].values()))
    field = path[0]
    instance[field] = value
    _write_run(run_copy, document)

    assert not verify_run(run_copy)


def test_population_mapping_diagnostics_are_verified(run_copy: Path) -> None:
    document = _read_run(run_copy)
    mapping = document["result"]["population"][0]["mapping"]
    mapping["depth"] += 1
    _write_run(run_copy, document)

    assert not verify_run(run_copy)


def test_result_rejects_checkpoint_generation_divergence(run_copy: Path) -> None:
    document = _read_run(run_copy)

    def change_generation(checkpoint: dict[str, Any]) -> None:
        state = checkpoint["state"]
        state["generation"] += 1

    _rewrite_checkpoint(
        run_copy,
        document,
        change_generation,
    )
    _write_run(run_copy, document)

    assert not verify_run(run_copy)


@pytest.mark.parametrize("field", ("genome", "phenotype"))
def test_population_rejects_genotype_or_phenotype_divergence(
    run_copy: Path, field: str
) -> None:
    document = _read_run(run_copy)
    individual = document["result"]["population"][0]
    if field == "genome":
        individual[field][0] += 1
    else:
        individual[field] = ["different", "phenotype"]
    _write_run(run_copy, document)

    assert not verify_run(run_copy)


def test_population_rejects_boolean_codon_and_fitness(run_copy: Path) -> None:
    document = _read_run(run_copy)
    individual = document["result"]["population"][0]
    individual["genome"][0] = True
    _write_run(run_copy, document)
    assert not verify_run(run_copy)

    document = _read_run(run_copy)
    document["result"]["population"][0]["fitness"] = True
    _write_run(run_copy, document)
    assert not verify_run(run_copy)
