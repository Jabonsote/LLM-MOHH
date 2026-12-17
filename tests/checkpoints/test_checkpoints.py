"""Round-trip and integrity tests for versioned GE checkpoints."""

import json
from dataclasses import replace

import numpy as np
import pytest

from mohh.grammar import parse_bnf
from mohh.infrastructure.checkpoints import (
    CheckpointIdentity,
    CheckpointState,
    checkpoint_state,
    generation_snapshot,
    load_checkpoint,
    save_checkpoint,
)
from mohh.infrastructure.checkpoints.codec import (
    digest,
    encode,
    json_value,
    read_object,
)
from mohh.infrastructure.checkpoints.ge import load_checkpoint_for_verification
from mohh.infrastructure.checkpoints.validation import read_identity, read_state
from mohh.search.ge import (
    GEGenerationSnapshot,
    GESearchConfig,
    GEVariationEvent,
    Individual,
    initialize,
    resume_ge,
    run_ge,
)


def _search_config(**values):
    values.setdefault("population_size", 6)
    values.setdefault("genome_length", 16)
    values.setdefault("generations", 2)
    values.setdefault("offspring_size", 2)
    values.setdefault("reject_duplicate_phenotypes", False)
    return GESearchConfig(**values)


def _state() -> CheckpointState:
    grammar = parse_bnf("<start> ::= cx | pmx")
    population = initialize(
        grammar,
        size=2,
        genome_length=3,
        rng=np.random.default_rng(7),
        codon_values=16,
    )
    return CheckpointState(
        generation=3,
        population=population,
        rng_state=np.random.default_rng(11).bit_generator.state,
        evaluations=7,
        completed_tasks=("train-0",),
        pending_tasks=("train-1",),
        variation_events=tuple(
            GEVariationEvent(index, ((1, 2),), ((2, 1),)) for index in range(3)
        ),
        seed=11,
        codon_values=16,
    )


def test_checkpoint_round_trip_preserves_state(tmp_path):
    identity = CheckpointIdentity("experiment-1")
    path = tmp_path / "run.checkpoint.json"
    digest = save_checkpoint(path, identity=identity, state=_state())

    restored_identity, restored = load_checkpoint(path, expected_identity=identity)

    assert restored_identity == identity
    assert digest == json.loads(path.read_text())["checkpoint_sha256"]
    assert restored.generation == 3
    assert restored.evaluations == 7
    assert restored.population == _state().population
    assert restored.rng_state == _state().rng_state
    assert restored.seed == 11
    assert restored.codon_values == 16
    assert restored.search_config is None
    assert restored.completed_tasks == ("train-0",)
    assert restored.variation_events == _state().variation_events


@pytest.mark.parametrize(
    "variation_profile", ["modern", "morales-operator-distributions-v1"]
)
def test_checkpoint_round_trip_preserves_variation_profile(tmp_path, variation_profile):
    config = _search_config(
        population_size=2,
        genome_length=3,
        generations=4,
        rejection_attempt_factor=7,
        reject_duplicate_phenotypes=True,
        variation_profile=variation_profile,
    )
    state = replace(_state(), search_config=config)
    identity = CheckpointIdentity("variation-profile", "ge-search-7")
    path = tmp_path / "variation-profile.checkpoint.json"

    save_checkpoint(path, identity=identity, state=state)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["schema"] == "ge-checkpoint-14"
    assert saved["identity"]["protocol_version"] == "ge-search-7"
    assert saved["state"]["search_config"]["variation_profile"] == variation_profile
    _, restored = load_checkpoint(path, expected_identity=identity)

    assert restored.search_config == config


def test_legacy_checkpoint_verification_migrates_profile_to_modern(tmp_path):
    config = _search_config(population_size=2, genome_length=3, generations=4)
    state = replace(_state(), search_config=config)
    identity = CheckpointIdentity("legacy-profile", "ge-search-6")
    path = tmp_path / "legacy-profile.checkpoint.json"
    save_checkpoint(path, identity=identity, state=state)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["schema"] = "ge-checkpoint-13"
    document["identity"]["protocol_version"] = "ge-search-6"
    del document["state"]["search_config"]["variation_profile"]
    unsigned = {
        key: value for key, value in document.items() if key != "checkpoint_sha256"
    }
    document["checkpoint_sha256"] = digest(encode(unsigned))
    path.write_text(json.dumps(document), encoding="utf-8")

    restored_identity, restored = load_checkpoint_for_verification(
        path, expected_identity=identity
    )

    assert restored_identity == identity
    assert restored.search_config is not None
    assert restored.search_config.variation_profile == "modern"


def test_checkpoint_round_trip_preserves_large_codon_domain(tmp_path):
    grammar = parse_bnf("<start> ::= cx | pmx")
    population = initialize(
        grammar,
        size=2,
        genome_length=3,
        rng=np.random.default_rng(7),
        codon_values=512,
    )
    state = CheckpointState(
        generation=1,
        population=population,
        rng_state=np.random.default_rng(11).bit_generator.state,
        evaluations=2,
        variation_events=(GEVariationEvent(0, ((1, 2),), ((2, 1),)),),
        seed=11,
        codon_values=512,
    )
    identity = CheckpointIdentity("large-codon")
    path = tmp_path / "large-codon.checkpoint.json"
    save_checkpoint(path, identity=identity, state=state)
    _, restored = load_checkpoint(path, expected_identity=identity)
    assert restored.codon_values == 512
    assert all(item.codon_values == 512 for item in restored.population)


def test_checkpoint_rejects_wrong_identity_without_mutating_file(tmp_path):
    path = tmp_path / "run.checkpoint.json"
    save_checkpoint(path, identity=CheckpointIdentity("experiment-1"), state=_state())

    with pytest.raises(ValueError, match="identity"):
        load_checkpoint(path, expected_identity=CheckpointIdentity("experiment-2"))


def test_checkpoint_rejects_tampering(tmp_path):
    path = tmp_path / "run.checkpoint.json"
    save_checkpoint(path, identity=CheckpointIdentity("experiment-1"), state=_state())
    payload = json.loads(path.read_text())
    payload["state"]["generation"] = 4
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        load_checkpoint(path, expected_identity=CheckpointIdentity("experiment-1"))


@pytest.mark.parametrize("generations", [(0, 2), (1,), (1, 0)])
def test_checkpoint_rejects_incomplete_or_unordered_variation_history(generations):
    events = tuple(
        GEVariationEvent(value, ((1, 2),), ((2, 1),)) for value in generations
    )
    with pytest.raises(ValueError, match="history"):
        CheckpointState(
            generation=2,
            population=_state().population,
            rng_state=np.random.default_rng(1).bit_generator.state,
            variation_events=events,
        )


def test_checkpoint_is_exclusive(tmp_path):
    path = tmp_path / "run.checkpoint.json"
    identity = CheckpointIdentity("experiment-1")
    save_checkpoint(path, identity=identity, state=_state())

    with pytest.raises(FileExistsError):
        save_checkpoint(path, identity=identity, state=_state())


def test_checkpoint_rejects_structurally_invalid_state_with_valid_hash(tmp_path):
    path = tmp_path / "run.checkpoint.json"
    identity = CheckpointIdentity("experiment-1")
    save_checkpoint(path, identity=identity, state=_state())
    payload = json.loads(path.read_text())
    payload["state"]["population"][0]["fitness"] = "not-a-number"
    unsigned = {
        key: value for key, value in payload.items() if key != "checkpoint_sha256"
    }
    payload["checkpoint_sha256"] = digest(encode(unsigned))
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="fitness"):
        load_checkpoint(path, expected_identity=identity)


def test_checkpoint_rejects_unrestorable_rng_state_with_valid_hash(tmp_path):
    path = tmp_path / "run.checkpoint.json"
    identity = CheckpointIdentity("experiment-1")
    save_checkpoint(path, identity=identity, state=_state())
    payload = json.loads(path.read_text())
    payload["state"]["rng_state"] = {"bit_generator": "unknown"}
    unsigned = {
        key: value for key, value in payload.items() if key != "checkpoint_sha256"
    }
    payload["checkpoint_sha256"] = digest(encode(unsigned))
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="RNG state"):
        load_checkpoint(path, expected_identity=identity)


def test_checkpoint_rejects_invalid_search_config_with_valid_hash(tmp_path):
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(population_size=2, genome_length=3, generations=2)
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=8,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )
    identity = CheckpointIdentity("invalid-search-config")
    path = tmp_path / "invalid-search-config.json"
    save_checkpoint(path, identity=identity, state=checkpoint_state(snapshots[0]))
    payload = json.loads(path.read_text())
    payload["state"]["search_config"]["mutation_probability"] = 2.0
    unsigned = {
        key: value for key, value in payload.items() if key != "checkpoint_sha256"
    }
    payload["checkpoint_sha256"] = digest(encode(unsigned))
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="search configuration"):
        load_checkpoint(path, expected_identity=identity)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("mapping", {"invalid": True}),
        ("mapping", {"unique_codon_positions_used": [99]}),
        ("mapping", {"genome": [9]}),
        ("mapping", {"used_codons": 0}),
        ("mapping", {"failure_reason": ""}),
    ),
)
def test_checkpoint_rejects_inconsistent_mapping_with_valid_hash(
    tmp_path, field, value
):
    path = tmp_path / "run.checkpoint.json"
    identity = CheckpointIdentity("experiment-1")
    save_checkpoint(path, identity=identity, state=_state())
    payload = json.loads(path.read_text())
    payload["state"]["population"][0][field].update(value)
    unsigned = {
        key: item for key, item in payload.items() if key != "checkpoint_sha256"
    }
    payload["checkpoint_sha256"] = digest(encode(unsigned))
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="individual"):
        load_checkpoint(path, expected_identity=identity)


def test_checkpoint_rejects_non_list_variation_events(tmp_path):
    path = tmp_path / "run.checkpoint.json"
    identity = CheckpointIdentity("experiment-1")
    save_checkpoint(path, identity=identity, state=_state())
    payload = json.loads(path.read_text())
    payload["state"]["variation_events"] = {}
    unsigned = {
        key: value for key, value in payload.items() if key != "checkpoint_sha256"
    }
    payload["checkpoint_sha256"] = digest(encode(unsigned))
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="state values"):
        load_checkpoint(path, expected_identity=identity)


def test_checkpoint_rejects_events_ahead_of_generation(tmp_path):
    path = tmp_path / "run.checkpoint.json"
    identity = CheckpointIdentity("experiment-1")
    save_checkpoint(path, identity=identity, state=_state())
    payload = json.loads(path.read_text())
    payload["state"]["generation"] = 0
    payload["state"]["variation_events"][0]["generation"] = 1
    unsigned = {
        key: value for key, value in payload.items() if key != "checkpoint_sha256"
    }
    payload["checkpoint_sha256"] = digest(encode(unsigned))
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="history"):
        load_checkpoint(path, expected_identity=identity)


def test_checkpoint_models_reject_impossible_states():
    with pytest.raises(ValueError, match="identity"):
        CheckpointIdentity("")
    with pytest.raises(ValueError, match="population"):
        CheckpointState(0, (), {})
    with pytest.raises(ValueError, match="evaluations"):
        CheckpointState(0, _state().population, {}, evaluations=-1)
    with pytest.raises(ValueError, match="tasks"):
        CheckpointState(
            0,
            _state().population,
            {},
            completed_tasks=("x",),
            pending_tasks=("x",),
        )


def test_checkpoint_rejects_generation_beyond_saved_search_budget():
    state = _state()
    events = tuple(GEVariationEvent(index, ((1, 2),), ((2, 1),)) for index in range(4))
    with pytest.raises(ValueError, match="original budget"):
        replace(
            state,
            generation=4,
            variation_events=events,
            search_config=_search_config(
                population_size=2,
                genome_length=3,
                generations=3,
                codon_values=16,
            ),
        )


def test_checkpoint_rng_state_is_defensively_frozen():
    state = _state()
    with pytest.raises(TypeError):
        state.rng_state["new"] = 1


@pytest.mark.parametrize(
    ("generation", "rng_state"),
    ((-1, {}), (True, {}), (0, None)),
)
def test_checkpoint_models_reject_invalid_generation_and_rng(generation, rng_state):
    with pytest.raises(ValueError):
        CheckpointState(generation, _state().population, rng_state)


def test_checkpoint_identity_and_tasks_are_strict():
    with pytest.raises(ValueError, match="experiment ID"):
        CheckpointIdentity(" ")
    with pytest.raises(ValueError, match="tasks must be strings"):
        CheckpointState(
            0,
            _state().population,
            _state().rng_state,
            completed_tasks=(1,),
        )


@pytest.mark.parametrize(
    "value",
    [None, {}, {"experiment_id": "x"}, {"experiment_id": 1, "protocol_version": "v1"}],
)
def test_read_identity_rejects_invalid_payloads(value):
    with pytest.raises(ValueError, match="identity"):
        read_identity(value)


@pytest.mark.parametrize(
    "field_value",
    [
        {"generation": -1},
        {"generation": True},
        {"evaluations": -1},
        {"completed_tasks": [1]},
        {"pending_tasks": [None]},
        {"rng_state": []},
        {"variation_events": {}},
        {"population": {}},
    ],
)
def test_read_state_rejects_invalid_structural_values(field_value):
    state = {
        "generation": 0,
        "evaluations": 0,
        "population": [],
        "rng_state": {},
        "completed_tasks": [],
        "pending_tasks": [],
        "variation_events": [],
    }
    state.update(field_value)
    with pytest.raises(ValueError):
        read_state(state)


def test_checkpoint_encoding_rejects_non_finite_values():
    with pytest.raises(ValueError):
        encode({"metric": float("nan")})


def test_checkpoint_codec_rejects_duplicate_keys_and_non_object(tmp_path):
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema": 1, "schema": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read"):
        read_object(duplicate)
    root = tmp_path / "list.json"
    root.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="root"):
        read_object(root)


def test_checkpoint_codec_converts_array_like_values_and_rejects_objects():
    assert json_value(np.int64(4)) == 4
    assert json_value(np.asarray([1, 2])) == [1, 2]
    with pytest.raises(TypeError, match="unsupported"):
        json_value(object())


def test_ge_snapshot_bridge_preserves_resume_state():
    grammar = parse_bnf("<start> ::= cx | pmx")
    population = initialize(
        grammar, size=2, genome_length=3, rng=np.random.default_rng(7)
    )
    population = tuple(
        Individual(item.genome, item.mapping, float(index))
        for index, item in enumerate(population)
    )
    events = tuple(
        GEVariationEvent(index, (population[0].genome,), (population[1].genome,))
        for index in range(2)
    )
    snapshot = GEGenerationSnapshot(
        generation=2,
        population=population,
        evaluations=6,
        rng_state=np.random.default_rng(11).bit_generator.state,
        variation_events=events,
    )
    restored = generation_snapshot(checkpoint_state(snapshot))
    assert restored == snapshot


def test_persisted_ge_snapshot_resumes_identically(tmp_path):
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(population_size=4, genome_length=3, generations=4)

    def evaluate(population):
        return tuple(float(index) for index, _ in enumerate(population))

    continuous = run_ge(grammar, config, seed=19, evaluate=evaluate)
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=19,
        evaluate=evaluate,
        on_generation=snapshots.append,
    )
    assert snapshots[0].generation == 0
    assert snapshots[0].variation_events == ()
    assert len(snapshots[0].population) == config.population_size
    identity = CheckpointIdentity("ge-reproducibility")
    path = tmp_path / "ge.checkpoint.json"
    save_checkpoint(
        path,
        identity=identity,
        state=checkpoint_state(snapshots[0]),
    )
    _, state = load_checkpoint(path, expected_identity=identity)
    assert state.search_config == config
    assert state.generation == 0
    assert state.grammar_fingerprint == snapshots[0].grammar_fingerprint
    resumed = resume_ge(
        grammar,
        config,
        generation_snapshot(state),
        seed=19,
        evaluate=evaluate,
    )
    assert resumed == continuous
