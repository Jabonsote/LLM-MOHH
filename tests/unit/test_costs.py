"""Reusable computational-cost tracker: progress lines and summaries."""

import json

from mohh.core.costs import CostSample, CostTracker


def test_tracker_records_progress_and_summary(tmp_path) -> None:
    tracker = CostTracker(tmp_path)
    sample = tracker.record(
        1,
        llm_calls=2,
        llm_input_tokens=100,
        llm_output_tokens=250,
        llm_thinking_tokens=80,
        objective_evaluations=1000,
        moea_evaluations=1000,
        moea_evaluation_seconds=2.5,
        moea_operations=4000,
        terms_per_evaluation=4,
        note="incumbent=llamea:initial",
    )
    assert sample.objective_operations == 4000
    assert sample.moea_operations == 4000
    assert sample.cpu_count >= 1
    assert sample.operations_per_second is None or sample.operations_per_second >= 0
    lines = (tmp_path / "progress.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("gen=1 ")
    assert "llm_calls=2" in lines[0]
    assert "llm_thinking_tokens=80" in lines[0]
    assert "objective_operations=4000" in lines[0]
    assert "moea_evaluations=1000" in lines[0]
    assert "cpu_count=" in lines[0]

    tracker.record_llm_tokens(
        2,
        [
            {"input_tokens": 10, "output_tokens": 20, "thinking_tokens": 5},
            {"input_tokens": None, "output_tokens": 30},
        ],
        objective_evaluations=500,
    )
    summary = tracker.summary()
    assert summary["llm_calls"] == 4
    assert summary["llm_input_tokens"] == 110
    assert summary["llm_output_tokens"] == 300
    assert summary["llm_thinking_tokens"] == 85
    assert summary["objective_evaluations"] == 1500
    path = tracker.write_summary()
    assert path is not None and path.exists()


def test_tracker_without_directory_still_summarizes() -> None:
    tracker = CostTracker(None)
    tracker.record(0, objective_evaluations=10)
    assert tracker.summary()["samples"] == 1
    assert tracker.write_summary() is None


def test_cost_sample_defaults_are_explicit() -> None:
    sample = CostSample(
        generation=0,
        elapsed_seconds=0.0,
        cpu_seconds=0.0,
        rss_bytes=None,
        system_memory_used_bytes=None,
        disk_used_bytes=None,
        disk_free_bytes=None,
        gpu_memory_used_bytes=None,
        gpu_utilization_percent=None,
        gpu_power_watts=None,
    )
    assert sample.llm_calls == 0
    assert sample.llm_thinking_tokens is None


def test_write_summary_accepts_cumulative_ledger_totals(tmp_path) -> None:
    tracker = CostTracker(tmp_path)
    tracker.record(1, llm_calls=1, llm_input_tokens=10, llm_output_tokens=20)

    tracker.write_summary(
        llm_totals={
            "llm_calls": 3,
            "llm_input_tokens": 30,
            "llm_output_tokens": 60,
            "llm_thinking_tokens": None,
        }
    )

    summary = json.loads((tmp_path / "costs.json").read_text())
    assert summary["llm_calls"] == 3
    assert summary["llm_input_tokens"] == 30
    assert summary["llm_output_tokens"] == 60
