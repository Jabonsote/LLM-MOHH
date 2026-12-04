"""Integration test for mapper observations and scientific persistence."""

import json

from mohh.grammar import map_genome, parse_bnf
from mohh.telemetry import EventLog, record_mapping_event


def test_mapper_events_can_be_persisted_without_changing_mapping(tmp_path):
    grammar = parse_bnf("<start> ::= <op>\n<op> ::= cx | pmx")
    log = EventLog("experiment", "run")
    result = map_genome(
        grammar,
        (1, 0),
        observer=lambda event: record_mapping_event(log, event, mapping_id="mapping-1"),
    )

    target = tmp_path / "events.jsonl"
    log.publish(target)
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert result.phenotype == ("cx",)
    assert rows[0]["event_type"] == "mapping_started"
    selected = next(row for row in rows if row["event_type"] == "production_selected")
    assert selected["data"]["consumed"] == 1
    assert selected["data"]["codon_cursor"] == 1
    assert selected["data"]["wraps"] == 0
    assert selected["data"]["depth"] == 0
    assert rows[-1]["event_type"] == "mapping_completed"
