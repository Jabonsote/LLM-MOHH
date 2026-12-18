"""Tests for the shared operator/instance progress ledger."""

from mohh.search.llamea.evaluation_progress import (
    progress_snapshot,
    record_progress_event,
    write_progress_snapshot,
)


def test_progress_snapshot_counts_attempts_failures_and_cache_hits(tmp_path):
    events = tmp_path / "evaluation-progress.jsonl"
    record_progress_event(
        events,
        candidate_id="operator-a",
        instance_id="instance-1",
        status="started",
    )
    record_progress_event(
        events,
        candidate_id="operator-a",
        instance_id="instance-1",
        status="completed",
        objective_evaluations=12,
        elapsed_seconds=0.5,
    )
    record_progress_event(
        events,
        candidate_id="operator-a",
        instance_id="instance-2",
        status="cache_hit",
        cache_hit=True,
    )

    snapshot = progress_snapshot(
        __import__("json").loads(line) for line in events.read_text().splitlines()
    )

    assert snapshot["totals"] == {
        "cells": 2,
        "completed": 1,
        "running": 0,
        "failed": 0,
        "cached": 1,
        "attempts": 1,
        "objective_evaluations": 12,
    }
    assert snapshot["operators"]["operator-a"] == {
        "instances": 2,
        "completed": 1,
        "running": 0,
        "failed": 0,
        "cached": 1,
    }
    assert write_progress_snapshot(events).is_file()
