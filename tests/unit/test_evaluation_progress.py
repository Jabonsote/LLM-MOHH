"""Tests for the shared operator/instance progress ledger."""

import json

import mohh.search.llamea.evaluation_progress as evaluation_progress
from mohh.search.llamea.evaluation_progress import (
    progress_snapshot,
    record_progress_event,
    record_progress_events,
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
        json.loads(line) for line in events.read_text().splitlines()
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


def test_started_and_completed_events_share_the_same_cell_key(tmp_path):
    events = tmp_path / "evaluation-progress.jsonl"
    for status in ("started", "completed"):
        record_progress_event(
            events,
            candidate_id="proposal",
            instance_id="instance-1",
            evaluator_id="parallel_moead",
            seed=42,
            status=status,
        )

    snapshot = progress_snapshot(
        json.loads(line) for line in events.read_text().splitlines()
    )

    assert snapshot["totals"]["cells"] == 1
    assert snapshot["totals"]["completed"] == 1
    assert snapshot["totals"]["running"] == 0
    assert snapshot["operators"]["proposal"]["instances"] == 1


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
        json.loads(line) for line in events.read_text().splitlines()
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


def test_progress_batch_preserves_event_order_and_fields(tmp_path):
    events = tmp_path / "evaluation-progress.jsonl"
    record_progress_events(
        events,
        (
            {"candidate_id": "a", "instance_id": "x", "status": "started"},
            {
                "candidate_id": "a",
                "instance_id": "x",
                "status": "completed",
                "objective_evaluations": 7,
            },
        ),
    )

    rows = [json.loads(line) for line in events.read_text().splitlines()]
    assert [(row["status"], row["candidate_id"]) for row in rows] == [
        ("started", "a"),
        ("completed", "a"),
    ]
    assert rows[1]["objective_evaluations"] == 7


def test_progress_failure_fields_keep_worker_cause_and_batch_timing(tmp_path):
    events = tmp_path / "evaluation-progress.jsonl"
    record_progress_event(
        events,
        candidate_id="proposal",
        instance_id="instance-2",
        evaluator_id="moead",
        status="failed",
        error="CircuitBreaker:OSError",
        error_detail="aborted after worker task 3 failed: OSError",
        elapsed_seconds=12.0,
        elapsed_scope="queue_batch",
        worker_task_index=8,
        failure_origin_task_index=3,
        failure_worker_host="node-a",
        failure_worker_pid=42,
    )

    row = json.loads(events.read_text())
    assert row["error_detail"] == "aborted after worker task 3 failed: OSError"
    assert row["elapsed_scope"] == "queue_batch"
    assert row["worker_task_index"] == 8
    assert row["failure_origin_task_index"] == 3
    assert row["failure_worker_host"] == "node-a"
    assert row["failure_worker_pid"] == 42
    cell = progress_snapshot([row])["cells"][0]
    assert cell["error"] == "CircuitBreaker:OSError"
    assert cell["failure_origin_task_index"] == 3


def test_progress_batch_completes_short_writes(tmp_path, monkeypatch):
    events = tmp_path / "evaluation-progress.jsonl"
    original_write = evaluation_progress.os.write
    calls = 0

    def short_write(descriptor, content):
        nonlocal calls
        calls += 1
        return original_write(descriptor, content[: max(1, len(content) // 2)])

    monkeypatch.setattr(evaluation_progress.os, "write", short_write)
    record_progress_events(
        events,
        (
            {"candidate_id": "a", "instance_id": "x", "status": "started"},
            {"candidate_id": "b", "instance_id": "y", "status": "completed"},
        ),
    )

    assert calls > 1
    assert [
        json.loads(line)["candidate_id"] for line in events.read_text().splitlines()
    ] == [
        "a",
        "b",
    ]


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
        json.loads(line) for line in events.read_text().splitlines()
    )

    assert snapshot["totals"]["cells"] == 2
    assert {cell["evaluator_id"] for cell in snapshot["cells"]} == {
        "moead-a",
        "moead-b",
    }
