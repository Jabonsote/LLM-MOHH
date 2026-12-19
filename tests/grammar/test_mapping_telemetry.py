"""Integration test for mapper observations and scientific persistence."""

import json

import pytest

from mohh.grammar import map_genome, parse_bnf
from mohh.telemetry import EventLog, record_mapping_event


def test_mapper_events_can_be_persisted_without_changing_mapping(tmp_path):
    grammar = parse_bnf("<start> ::= <op>\n<op> ::= cx | pmx")
    log = EventLog("experiment", "run")
    result = map_genome(
        grammar,
        (1, 0),
        observer=lambda event: record_mapping_event(log, event, mapping_id="mapping-1"),
        mapping_id="mapping-1",
        grammar_id="grammar-v1",
    )
    assert result == map_genome(grammar, (1, 0))

    target = tmp_path / "events.jsonl"
    log.publish(target)
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert result.phenotype == ("cx",)
    assert rows[0]["event_type"] == "mapping_started"
    assert rows[0]["data"]["mapping_id"] == "mapping-1"
    assert rows[0]["data"]["grammar_id"] == "grammar-v1"
    assert rows[0]["data"]["grammar_fingerprint"]
    assert rows[0]["data"]["genotype_id"]
    selected = next(row for row in rows if row["event_type"] == "production_selected")
    assert selected["data"]["consumed"] == 1
    assert selected["data"]["codon_cursor"] == 1
    assert selected["data"]["wraps"] == 0
    assert selected["data"]["depth"] == 0
    assert selected["data"]["alternative_count"] == 1
    assert selected["data"]["production"] == ["<op>"]
    assert rows[-1]["event_type"] == "mapping_completed"
    assert rows[-1]["data"]["phenotype_id"]


def test_mapper_rejects_empty_observation_identities():
    grammar = parse_bnf("<start> ::= x")
    with pytest.raises(ValueError, match="mapping identity"):
        map_genome(grammar, (0,), mapping_id=" ")


def test_morales_mapper_emits_audit_lifecycle_events():
    grammar = parse_bnf("<start> ::= x")
    log = EventLog("experiment", "run")
    from mohh.grammar import map_genome_morales

    map_genome_morales(
        grammar,
        (0,),
        max_wraps=0,
        max_depth=90,
        observer=lambda event: record_mapping_event(log, event, mapping_id="m-1"),
        mapping_id="m-1",
    )
    assert [event.event_type for event in log.snapshot()] == [
        "mapping_started",
        "mapping_completed",
    ]
