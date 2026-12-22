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
        "evaluation_retries": 0,
        "behavior_profile_retries": 0,
    }
    assert snapshot["operators"]["operator-a"] == {
        "instances": 2,
        "completed": 1,
        "running": 0,
        "failed": 0,
        "cached": 1,
    }
    assert write_progress_snapshot(events).is_file()


def test_progress_counts_cohort_retries_without_creating_fake_cells(tmp_path):
    events = tmp_path / "evaluation-progress.jsonl"
    record_progress_event(
        events,
        candidate_id="",
        instance_id="",
        status="retry",
        retry_number=2,
        candidate_ids=("incumbent", "proposal"),
        error="OSError",
    )

    snapshot = progress_snapshot(
        __import__("json").loads(line) for line in events.read_text().splitlines()
    )

    assert snapshot["totals"]["cells"] == 0
    assert snapshot["totals"]["evaluation_retries"] == 1


def test_recording_events_does_not_rewrite_the_snapshot_per_event(tmp_path):
    events = tmp_path / "evaluation-progress.jsonl"
    record_progress_event(
        events,
        candidate_id="operator-a",
        instance_id="instance-1",
        status="started",
    )

    assert not events.with_suffix(".json").exists()
    write_progress_snapshot(events)
    assert events.with_suffix(".json").exists()


def test_final_progress_key_keeps_evaluators_and_repetitions_separate(tmp_path):
    events = tmp_path / "evaluation-progress.jsonl"
    for evaluator, repetition in (("moead-a", 0), ("moead-b", 1)):
        record_progress_event(
            events,
            candidate_id="generated",
            instance_id="instance-1",
            evaluator_id=evaluator,
            repetition=repetition,
            budget_id="budget-1",
            status="completed",
        )

    snapshot = progress_snapshot(
        __import__("json").loads(line) for line in events.read_text().splitlines()
    )

    assert snapshot["totals"]["cells"] == 2
    assert {cell["evaluator_id"] for cell in snapshot["cells"]} == {
        "moead-a",
        "moead-b",
    }
