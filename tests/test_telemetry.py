"""Tests for immutable, ordered scientific event artifacts."""

import json

import pytest

from mohh.telemetry import EventLog


def test_event_log_preserves_order_and_publishes_jsonl(tmp_path):
    log = EventLog("experiment", "run")
    log.append("mapping_started", "e1", {"genotype": "g1"})
    log.append("mapping_completed", "e2", {"valid": True})
    target = tmp_path / "events.jsonl"

    log.publish(target)

    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert [row["sequence"] for row in rows] == [0, 1]
    assert rows[0]["experiment_id"] == "experiment"
    assert rows[1]["event_type"] == "mapping_completed"
    with pytest.raises(FileExistsError):
        log.publish(target)


def test_event_log_rejects_missing_identity():
    with pytest.raises(ValueError, match="required"):
        EventLog("", "run")


def test_event_log_rejects_non_json_data():
    log = EventLog("experiment", "run")
    with pytest.raises(ValueError, match="JSON-compatible"):
        log.append("event", "e1", {"value": object()})
