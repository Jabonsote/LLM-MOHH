"""Reproducible dynamic grammar sampling tests."""

import json

import pytest

from mohh.characterization.sampling import (
    load_sampling,
    sample_genomes,
    sampling_payload,
    save_sampling,
)
from mohh.characterization.sampling_validation import validate_payload
from mohh.grammar import parse_bnf


def test_sampling_is_reproducible_and_reports_failures():
    grammar = parse_bnf("<start> ::= cx | <start>")
    first, first_summary = sample_genomes(
        grammar, samples=20, genome_length=2, seed=7, max_wraps=0
    )
    second, second_summary = sample_genomes(
        grammar, samples=20, genome_length=2, seed=7, max_wraps=0
    )
    assert [item.genome for item in first] == [item.genome for item in second]
    assert first_summary == second_summary
    assert first_summary.attempts == 20
    assert first_summary.invalid == sum(first_summary.failure_counts.values())


def test_sampling_rejects_empty_profiles():
    grammar = parse_bnf("<start> ::= cx")
    try:
        sample_genomes(grammar, samples=0, genome_length=2, seed=1)
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("empty sampling profile must be rejected")


@pytest.mark.parametrize("field", ["max_wraps", "max_depth"])
def test_sampling_rejects_invalid_mapping_limits_before_sampling(field):
    grammar = parse_bnf("<start> ::= cx")
    values = {"samples": 2, "genome_length": 2, "seed": 1, field: -1}
    with pytest.raises(ValueError, match="limits"):
        sample_genomes(grammar, **values)


def test_sampling_observer_does_not_change_results():
    grammar = parse_bnf("<start> ::= cx | pmx")
    observed = []
    plain, _ = sample_genomes(grammar, samples=4, genome_length=3, seed=9)
    traced, summary = sample_genomes(
        grammar, samples=4, genome_length=3, seed=9, observer=observed.append
    )
    assert traced == plain
    assert tuple(observed) == traced
    assert summary.attempts == 4


def test_sampling_supports_explicit_codon_domain():
    grammar = parse_bnf("<start> ::= cx")
    observations, _ = sample_genomes(
        grammar, samples=8, genome_length=2, seed=3, codon_values=16
    )
    assert all(0 <= codon < 16 for item in observations for codon in item.genome)
    payload = sampling_payload(
        observations,
        sample_genomes(grammar, samples=8, genome_length=2, seed=3, codon_values=16)[1],
        grammar_id="g1",
        seed=3,
        genome_length=2,
        codon_values=16,
    )
    assert payload["codon_values"] == 16


def test_sampling_summary_failure_counts_are_immutable():
    grammar = parse_bnf("<start> ::= cx")
    _, summary = sample_genomes(grammar, samples=2, genome_length=1, seed=3)
    try:
        summary.failure_counts["NEW"] = 1
    except TypeError:
        pass
    else:
        raise AssertionError("failure counts must not be mutable")


def test_sampling_summary_rejects_inconsistent_direct_construction():
    from mohh.characterization.sampling_models import SamplingSummary

    with pytest.raises(ValueError, match="inconsistent"):
        SamplingSummary(2, 2, 1, 1, 1, {})


def test_mapping_sample_rejects_mismatched_genome():
    from mohh.characterization.sampling_models import MappingSample

    grammar = parse_bnf("<start> ::= cx")
    observations, _ = sample_genomes(grammar, samples=1, genome_length=2, seed=3)
    with pytest.raises(ValueError, match="must match"):
        MappingSample((0, 0), observations[0].result)


def test_sampling_payload_preserves_individual_mapping_evidence():
    grammar = parse_bnf("<start> ::= cx")
    observations, summary = sample_genomes(grammar, samples=2, genome_length=2, seed=3)
    payload = sampling_payload(
        observations, summary, grammar_id="g1", seed=3, genome_length=2
    )
    assert payload["schema_version"] == 1
    assert len(payload["observations"]) == 2
    assert payload["observations"][0]["genome"] == list(observations[0].genome)


@pytest.mark.parametrize("field", ["grammar_id", "seed", "genome_length"])
def test_sampling_payload_rejects_ambiguous_configuration(field):
    grammar = parse_bnf("<start> ::= cx")
    observations, summary = sample_genomes(grammar, samples=1, genome_length=2, seed=3)
    values = {"grammar_id": "g1", "seed": 3, "genome_length": 2}
    values[field] = " " if field == "grammar_id" else True
    with pytest.raises(ValueError):
        sampling_payload(observations, summary, **values)


def test_sampling_payload_rejects_invalid_codon_domain():
    grammar = parse_bnf("<start> ::= cx")
    observations, summary = sample_genomes(grammar, samples=1, genome_length=2, seed=3)
    with pytest.raises(ValueError):
        sampling_payload(
            observations,
            summary,
            grammar_id="g1",
            seed=3,
            genome_length=2,
            codon_values=0,
        )


def test_sampling_rejects_invalid_codon_domain_before_rng():
    grammar = parse_bnf("<start> ::= cx")
    with pytest.raises(ValueError, match="positive"):
        sample_genomes(grammar, samples=1, genome_length=2, seed=3, codon_values=0)


def test_save_sampling_publishes_once(tmp_path):
    grammar = parse_bnf("<start> ::= cx")
    observations, summary = sample_genomes(grammar, samples=1, genome_length=2, seed=3)
    payload = sampling_payload(
        observations, summary, grammar_id="g1", seed=3, genome_length=2
    )
    path = tmp_path / "sampling.json"
    save_sampling(path, payload)
    assert '"grammar_id": "g1"' in path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        save_sampling(path, payload)
    assert load_sampling(path) == payload


def test_load_sampling_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read"):
        load_sampling(path)


def test_load_sampling_rejects_non_object_root(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="object"):
        load_sampling(path)


def test_load_sampling_rejects_inconsistent_observations(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text(
        '{"schema_version": 1, "grammar_id": "g", "seed": 1, '
        '"genome_length": 2, "codon_values": 256, '
        '"summary": {"attempts": 1}, '
        '"observations": []}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="summary"):
        load_sampling(path)


def test_save_sampling_rejects_inconsistent_summary_and_observation(tmp_path):
    grammar = parse_bnf("<start> ::= cx")
    observations, summary = sample_genomes(grammar, samples=1, genome_length=2, seed=3)
    payload = sampling_payload(
        observations, summary, grammar_id="g1", seed=3, genome_length=2
    )
    invalid_summary = json.loads(json.dumps(payload))
    invalid_summary["summary"]["valid"] = 0
    with pytest.raises(ValueError, match="summary counts"):
        save_sampling(tmp_path / "summary.json", invalid_summary)
    invalid_observation = json.loads(json.dumps(payload))
    invalid_observation["observations"][0]["genome"] = [0]
    with pytest.raises(ValueError, match="observation"):
        save_sampling(tmp_path / "observation.json", invalid_observation)


def _sampling_payload():
    grammar = parse_bnf("<start> ::= cx")
    observations, summary = sample_genomes(grammar, samples=1, genome_length=2, seed=3)
    return sampling_payload(
        observations, summary, grammar_id="g1", seed=3, genome_length=2
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 2),
        ("grammar_id", ""),
        ("seed", True),
        ("genome_length", 0),
        ("observations", {}),
    ],
)
def test_validate_sampling_payload_rejects_invalid_top_level_fields(field, value):
    payload = _sampling_payload()
    payload[field] = value
    with pytest.raises(ValueError):
        validate_payload(payload)


def test_sampling_rejects_whitespace_identity_and_ambiguous_seed():
    payload = _sampling_payload()
    payload["grammar_id"] = " "
    with pytest.raises(ValueError):
        validate_payload(payload)
    grammar = parse_bnf("<start> ::= cx")
    with pytest.raises(ValueError):
        sample_genomes(grammar, samples=1, genome_length=2, seed=True)


def test_validate_sampling_payload_rejects_inconsistent_observation_status():
    payload = _sampling_payload()
    observation = payload["observations"][0]
    observation["invalid"] = True
    observation["failure_reason"] = None
    with pytest.raises(ValueError, match="status"):
        validate_payload(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [("used_codons", 0), ("failure_reason", "")],
)
def test_validate_sampling_payload_rejects_impossible_mapping_counters(field, value):
    payload = _sampling_payload()
    payload["observations"][0][field] = value
    with pytest.raises(ValueError):
        validate_payload(payload)
