"""Regression tests for bounded LLaMEA state and incremental persistence."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from mohh.experiments.llamea_behavior import _insensitive_parents
from mohh.infrastructure.checkpoints.codec import digest, encode
from mohh.infrastructure.checkpoints.llamea_delta import CheckpointSeries, read_series
from mohh.search.llamea.evaluation_progress import (
    ProgressProjection,
    progress_snapshot,
    read_progress_events,
    record_progress_event,
)
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.loop_helpers import _with_prompt_history


def test_truncation_keeps_task_and_two_recent_entries_per_block():
    from mohh.search.llamea.feedback import add_repair_context
    from mohh.search.llamea.prompt import bounded_prompt

    feedback = FeedbackArtifact(
        "disabled",
        None,
        {},
        history=("old", "h1", "h2"),
        mechanisms=("old", "m1", "m2"),
    )
    retry = add_repair_context(
        feedback, "provider", "LLM_TRUNCATED", response_received=True
    )
    prompt = bounded_prompt(
        lambda f: f"COMBINE {f.history} {f.mechanisms}", retry, 4096, ()
    )
    assert "token limit" in prompt and "COMBINE" in prompt and "old" not in prompt
    assert all(entry in prompt for entry in ("h1", "h2", "m1", "m2"))


def test_missing_assignments_are_not_proof_of_insensitivity():
    from mohh.search.llamea.prompt import render_with_feedback
    from mohh.search.llamea.prompt_templates import render_template

    feedback = FeedbackArtifact(
        "disabled",
        None,
        {},
        history=("create; behavior=Child 1 inherited no distinct B assignments.",),
    )
    prompt = render_with_feedback(render_template, None, feedback)
    assert "explain how parent B influences child 1" in prompt
    assert "Direct copying is optional" in prompt
    assert "No separate mutation" in prompt and "in place" in prompt
    assert "absent from both parents" in prompt


def test_retry_drops_oversized_memory_but_keeps_recent_observation():
    from mohh.search.llamea.prompt import bounded_prompt, token_count

    feedback = FeedbackArtifact(
        "disabled", None, {}, history=("x" * 200, "recent"), truncated=True
    )
    prompt = bounded_prompt(lambda f: " ".join(f.history), feedback, 720, ())
    assert "recent" in prompt and "xxx" not in prompt
    assert token_count(prompt) <= 720 - 360 - 256


def test_comparison_ranks_use_the_opponent_before_acceptance():
    from mohh.experiments.llamea_persistence import _comparison_ranks

    values = {"llamea:proposal:7": 1.0, "llamea:proposal:3": 2.0}
    assert _comparison_ranks(values, 7) == {
        "incumbent_rank": 2.0,
        "proposal_rank": 1.0,
        "ranking_delta": -1.0,
    }
    assert _comparison_ranks(values, 8)["ranking_delta"] is None


def test_rejected_ranking_adds_an_actionable_structural_constraint():
    from mohh.search.llamea.prompt import render_with_feedback
    from mohh.search.llamea.prompt_templates import render_template

    feedback = FeedbackArtifact(
        "ranking",
        "snapshot",
        {"incumbent": 1.0, "proposal": 2.0},
        incumbent_id="incumbent",
        proposal_id="proposal",
        accepted=False,
    )
    prompt = render_with_feedback(render_template, None, feedback)
    assert "The proposal was worse" in prompt
    assert "one concrete structural decision" in prompt


def test_repeated_truncation_requests_compact_output():
    from mohh.search.llamea.prompt import bounded_prompt

    feedback = FeedbackArtifact(
        "disabled", None, {}, truncated=True, truncation_retries=2
    )
    prompt = bounded_prompt(lambda _: "CONTRACT", feedback, 4096, ())

    assert "complete implementation" in prompt
    assert "no prose" in prompt


def test_prompt_budget_supports_ollama_num_predict():
    from mohh.search.llamea.prompt import fit_generation_parameters

    parameters = fit_generation_parameters(
        "short prompt", 2048, (("num_predict", 4096),)
    )

    assert dict(parameters)["num_predict"] < 4096


def test_behavior_feedback_becomes_an_actionable_constraint():
    from mohh.search.llamea.prompt import render_with_feedback
    from mohh.search.llamea.prompt_templates import render_template

    prompt = render_with_feedback(
        render_template,
        None,
        FeedbackArtifact(
            "disabled",
            None,
            {},
            history=("create; behavior=Changing parent B had no effect on child 1.",),
        ),
    )

    assert "RECENT BEHAVIORAL EVIDENCE" in prompt
    assert "make parent B affect child 1" in prompt
    assert prompt.index("RECENT BEHAVIORAL EVIDENCE") < prompt.index(
        "STOCHASTIC DESIGN"
    )


def test_lineage_keeps_rejected_transition_and_filters_unrelated_sources():
    from mohh.search.llamea.mechanism_memory import DesignMemory

    memory = DesignMemory(4)
    memory.advance(
        [
            {"source_id": "a", "modification": "change A"},
            {"source_id": "b", "modification": "change B"},
        ],
        [False, True],
        2,
    )
    assert memory.related(("a",)) == ("Source: reference; change: change A; rejected",)
    assert not memory.related(("c",))


def test_lazy_front_snapshot_skips_historical_rows():
    from mohh.search.llamea.evaluation_state import FrontView
    from mohh.search.llamea.state import _freeze

    fronts = FrontView({"old": object(), "new": np.array([[1.0, 2.0]])})
    assert _freeze(fronts) is fronts
    assert fronts["new"] == ((1.0, 2.0),)


def test_repair_reserves_completion_and_preserves_format():
    from mohh.search.llamea.prompt import fit_repair, token_count
    from mohh.search.llamea.prompt_templates import render_repair_template

    contract = render_repair_template()
    prompt = fit_repair(contract, "diagnostic\n" + "x " * 50000, 2048)
    assert token_count(prompt) <= 2048 - 768
    assert (
        prompt.index("diagnostic")
        < prompt.index("[truncated]")
        < prompt.index("# Code:")
    )
    assert prompt.endswith("```")


def test_annotation_parser_ignores_code_and_preserves_first_header():
    from mohh.search.llamea.proposal_notes import annotations

    assert annotations("# Name: First\n# NAME: second\n```python\n# Name: fake") == {
        "name": "First"
    }


def test_annotation_parser_keeps_multiline_decisions():
    from mohh.search.llamea.proposal_notes import annotations

    notes = annotations(
        "# Mechanism: Preserve cycles\n"
        "# and complete remaining positions in forward order.\n"
        "# Modification: Forward completion\n"
        "# -> reverse completion.\n"
        "```python\nreturn None"
    )
    assert notes["mechanism"] == (
        "Preserve cycles and complete remaining positions in forward order."
    )
    assert notes["modification"] == "Forward completion -> reverse completion."


def test_full_decision_survives_restore_memory_and_prompt():
    from mohh.infrastructure.llm import MockProvider
    from mohh.infrastructure.llm_contracts import LlmResponse
    from mohh.search.llamea.mechanism_memory import DesignMemory, memory_note
    from mohh.search.llamea.provider import LlmProposalGenerator

    change = "forward " * 220 + "→ reverse completion."
    response = (
        f"# Mechanism: fill\n# Modification: {change}\n# Code:\n```python\nx\n```"
    )
    generator = LlmProposalGenerator(
        MockProvider(LlmResponse(response, "mock")),
        "mock",
        str,
        str,
        configuration_id="notes",
    )
    generator("parent", 0)
    generator.restore_state(generator.snapshot_state())
    note = generator.snapshot_state()["proposal_notes"][0]
    assert note["modification"] == change
    note["source_id"] = "a"
    memory = DesignMemory(8)
    memory.advance([note], [True], 1)
    assert change in memory.related(("a",))[0]
    assert change in memory_note(8, memory.entries())
    assert memory.entries()[0].startswith("modification=")
    memory.advance(
        [note, note, {"modification": change + " other"}], [True, False, False], 3
    )
    assert len(memory.entries()) == 1


def test_probe_match_requires_a_new_construction_decision():
    from mohh.search.llamea.prompt import _behavior_constraint

    prompt = _behavior_constraint(
        ("create; behavior=Probe match with an earlier proposal.",)
    )
    assert "replace that decision in the next proposal" in prompt


def test_delta_chain_replays_and_rejects_tampering(tmp_path):
    series = CheckpointSeries()
    for i in range(5):
        doc = {
            "identity": {},
            "schema": "llamea-checkpoint-1",
            "state": {
                "values": list(range(i)),
                "typed": [[1, True, 1.0, -0.0, 0.0][i]],
                "archive": {str(j): [j] for j in range(i)},
            },
        }
        doc["checkpoint_sha256"] = digest(encode(doc))
        path = tmp_path / f"checkpoint-{i:06d}.json"
        path.write_bytes(series.serialize(doc, final=i == 4))
        assert encode(read_series(path)) == encode(doc)
    base = tmp_path / "checkpoint-000000.json"
    base.write_text(base.read_text().replace('"values":[]', '"values":[1]'))
    with pytest.raises(ValueError, match="hash"):
        read_series(tmp_path / "checkpoint-000003.json")
    assert read_series(path) == doc


def test_projection_handles_partial_tail_and_retry(tmp_path):
    path = tmp_path / "evaluation-progress.jsonl"
    projection = ProgressProjection()
    for status in ("started", "failed", "started", "completed", "cache_hit"):
        record_progress_event(path, candidate_id="a", instance_id="b", status=status)
        projection.refresh(path)
        expected = progress_snapshot(read_progress_events(path))
        assert projection.totals == expected["totals"]
        assert projection.snapshot()["cells"] == expected["cells"]
    offset = projection.offset
    with path.open("ab") as stream:
        stream.write(b'{"schema":')
    target = projection.refresh(path, final=True)
    assert projection.offset == offset
    assert json.loads(target.read_text())["totals"] == expected["totals"]


def test_history_preserves_complete_notes_and_result():
    artifact = FeedbackArtifact("disabled", None, {})
    state = SimpleNamespace(
        accepted=[False, True],
        generation_failures=[],
        feedback=[
            artifact,
            SimpleNamespace(values={"llamea:proposal:1": 1.8, "a": 1.2}),
        ],
        generation_state={
            "proposal_notes": [
                dict.fromkeys(("mechanism", "modification", "behavior"), "x" * 180)
            ]
        },
    )
    entry = _with_prompt_history(
        artifact, state, SimpleNamespace(prompt_history=2)
    ).history[0]
    assert entry.count("x" * 180) == 2
    assert "decision=rejected" in entry and "delta=+0.6" in entry


def test_prompt_keeps_winner_and_match_outside_recent_history_on_tie():
    from mohh.search.llamea.prompt import render_with_feedback

    artifact = FeedbackArtifact(
        "ranking",
        "comparison",
        {"a": 1.5, "b": 1.5},
        incumbent_id="a",
        proposal_id="b",
        accepted=False,
    )
    state = SimpleNamespace(
        incumbent_id="llamea:proposal:1",
        accepted=[True, False, False],
        generation_failures=[],
        feedback=[],
        generation_state={
            "proposal_notes": [
                {"modification": "Shuffle residuals"},
                {"behavior_sha256": "same", "modification": "Select positions"},
                {
                    "behavior_sha256": "same",
                    "behavior": "Probe match with an earlier proposal.",
                },
            ]
        },
    )
    prompt = render_with_feedback(
        lambda _: "task",
        None,
        _with_prompt_history(artifact, state, SimpleNamespace(prompt_history=1)),
    )
    assert "Shuffle residuals" in prompt
    assert "iteration 2 (rejected). Earlier change: Select positions" in prompt
    assert "tied the incumbent" in prompt and "proposal was worse" not in prompt


def test_prompt_uses_proposal_ids_for_winner_and_rejected_decisions():
    from mohh.search.llamea.loop_helpers import _with_prompt_history

    artifact = FeedbackArtifact(
        "ranking",
        "comparison",
        {"llamea:proposal:4": 1, "llamea:proposal:5": 2},
        incumbent_id="llamea:proposal:4",
        proposal_id="llamea:proposal:5",
        accepted=False,
    )
    notes = [
        {"proposal_id": "llamea:proposal:4", "modification": "winning change"},
        {"proposal_id": "llamea:proposal:5", "modification": "rejected one"},
        {"proposal_id": "llamea:proposal:6", "modification": "rejected two"},
        {"proposal_id": "llamea:proposal:7", "modification": "rejected three"},
        {"proposal_id": "llamea:proposal:8", "modification": "rejected four"},
    ]
    state = SimpleNamespace(
        incumbent_id="llamea:proposal:4",
        accepted=[True, False, False, False, False],
        generation_failures=[],
        feedback=[],
        generation_state={"proposal_notes": notes, "proposal_contexts": []},
    )
    result = _with_prompt_history(artifact, state, SimpleNamespace(prompt_history=1))
    assert "proposal_id=llamea:proposal:4" in result.incumbent_change
    assert result.rejected_decisions == (
        "llamea:proposal:6: rejected two",
        "llamea:proposal:7: rejected three",
        "llamea:proposal:8: rejected four",
    )


def test_history_preserves_the_modification_that_won():
    artifact = FeedbackArtifact("disabled", None, {})
    state = SimpleNamespace(
        accepted=[True],
        generation_failures=[],
        feedback=[artifact, artifact],
        generation_state={
            "proposal_notes": [
                {
                    "mechanism": "cycles",
                    "modification": "Forward completion -> reverse completion.",
                }
            ],
            "proposal_contexts": [{"strategy": "refine"}],
        },
    )
    entry = _with_prompt_history(
        artifact, state, SimpleNamespace(prompt_history=1)
    ).history[0]
    assert "modification=Forward completion -> reverse completion." in entry


def test_behavior_constraint_uses_recent_observations():
    from mohh.search.llamea.prompt import _behavior_constraint

    prompt = _behavior_constraint(
        (
            "proposal=llamea:proposal:1; behavior=Changing parent B had no effect "
            "on child 1.",
            "proposal=llamea:proposal:2; behavior=Child 2 inherited no distinct A "
            "assignments.",
            "proposal=llamea:proposal:3; decision=rejected",
        )
    )
    assert "Changing parent B had no effect on child 1." in prompt
    assert "Child 2 inherited no distinct A assignments." in prompt


def test_probe_holds_seed_fixed_when_changing_one_parent():
    class IgnoresB:
        def cross_batch(self, pairs, rng):
            return [(np.roll(a, rng.integers(7)), a[::-1]) for a, _ in pairs]

    pairs = ((np.arange(7), np.arange(7)[::-1]),)
    assert _insensitive_parents(IgnoresB(), pairs) == [(0, "B"), (1, "B")]


def test_independent_transformations_are_detected_per_child():
    class Independent:
        def cross_batch(self, pairs, rng):
            return [(np.roll(a, 1), np.roll(b, 1)) for a, b in pairs]

    pairs = ((np.arange(7), np.arange(7)[::-1]),)
    assert _insensitive_parents(Independent(), pairs) == [(1, "A"), (0, "B")]


def test_behavior_profile_batches_baseline_and_parent_sensitivity(monkeypatch):
    import mohh.experiments.llamea_behavior as behavior
    from mohh.infrastructure.permutation_source_artifact import (
        PermutationSourceArtifact,
    )
    from mohh.infrastructure.sandbox import SandboxPolicy

    calls = []

    class EchoOperator:
        def __init__(self, *_args):
            pass

        def cross_batch(self, pairs, _rng):
            calls.append(len(pairs))
            return tuple((first.copy(), second.copy()) for first, second in pairs)

        def close(self):
            pass

    monkeypatch.setattr(behavior, "SandboxedPermutationCrossover", EchoOperator)
    candidate = PermutationSourceArtifact.create(
        "def crossover(parent_a, parent_b, random_seed):\n"
        "    return parent_a, parent_b\n"
    )

    behavior.behavior_profile(candidate, object(), SandboxPolicy())

    assert calls == [4, 12, 12, 4, 4, 4, 4]


def test_behavior_profile_keeps_bounded_sandbox_stderr(monkeypatch):
    import mohh.experiments.llamea_behavior as behavior
    from mohh.infrastructure.permutation_source_artifact import (
        PermutationSourceArtifact,
    )
    from mohh.infrastructure.sandbox import SandboxPolicy
    from mohh.infrastructure.sandboxed_permutation import SandboxedOperatorError
    from mohh.search.llamea.errors import ProbeFailure

    class BrokenOperator:
        def __init__(self, *_args):
            pass

        def cross_batch(self, *_args):
            raise SandboxedOperatorError(1, b"IndexError: bad position")

        def close(self):
            pass

    monkeypatch.setattr(behavior, "SandboxedPermutationCrossover", BrokenOperator)
    candidate = PermutationSourceArtifact.create(
        "def crossover(parent_a, parent_b, random_seed):\n"
        "    return parent_a, parent_b\n"
    )

    with pytest.raises(ProbeFailure, match="IndexError: bad position"):
        behavior.behavior_profile(candidate, object(), SandboxPolicy())


def test_attempts_are_consumed_once_even_with_retries(tmp_path):
    from mohh.experiments.llamea_experiment_search import _recent_llm_attempts

    run = SimpleNamespace(directory=tmp_path)
    path = tmp_path / "llm" / "events.jsonl"
    path.parent.mkdir()
    line = b'{"event_type":"llm.attempt","payload":{"attempt":1}}\n'
    path.write_bytes(line * 2 + line[:10])
    attempts, offset = _recent_llm_attempts(run, 0)
    assert len(attempts) == 2
    with path.open("ab") as stream:
        stream.write(line[10:])
    attempts, offset = _recent_llm_attempts(run, offset)
    assert len(attempts) == 1
    assert _recent_llm_attempts(run, offset) == ([], offset)


def test_memory_tracks_repeated_rejections_and_removes_on_success():
    from mohh.search.llamea.mechanism_memory import DesignMemory

    notes = [{"modification": "Alternate cycles"}] * 3
    memory = DesignMemory(12)
    memory.advance(notes, [False, False, True], 2)
    memory.advance(notes, [False, False, True], 2)
    assert memory.entries() == ("Repeatedly rejected: alternate cycles",)
    memory.advance(notes, [False, False, True], 3)
    assert memory.entries() == ("modification=Alternate cycles",)


def test_memory_surfaces_repeated_rejected_mechanisms():
    from mohh.search.llamea.mechanism_memory import DesignMemory

    memory = DesignMemory(12)
    notes = [
        {"mechanism": "Random segment completion", "modification": "change A"},
        {"mechanism": "Random segment completion", "modification": "change B"},
    ]
    memory.advance(notes, [False, False], 2)

    assert memory.entries() == ()


def test_immutable_history_shares_completed_blocks():
    from mohh.search.llamea.history_trace import append_trace

    first = append_trace(tuple(range(63)), 63)
    second = append_trace(first, 64)
    assert first.blocks[0] is second.blocks[0]
    assert first[-1] == 63 and second[-2:] == (63, 64)


def test_behavioral_rejections_are_grouped_by_digest_and_cleared_on_acceptance():
    from mohh.search.llamea.mechanism_memory import DesignMemory

    memory = DesignMemory(6)
    notes = [{"behavior_sha256": value} for value in ("a", "b", "a", "a")]
    decisions = (False, False, False, True)
    memory.advance(notes, decisions, 2)
    assert not memory.entries()
    memory.advance(notes, decisions, 3)
    assert "synthetic outputs" in memory.entries()[0]
    memory.advance(notes, decisions, 4)
    assert not memory.entries()


def test_final_progress_throttles_and_counts_reused(tmp_path, monkeypatch):
    from mohh.experiments import _final_progress as module

    monkeypatch.setattr(module, "monotonic", lambda: 0)
    progress = module.FinalProgress(tmp_path, 3, 1, 2)
    progress.record()
    assert "25.00%" in progress.path.read_text()
    monkeypatch.setattr(module, "monotonic", lambda: 11)
    progress.record()
    assert "75.00%" in progress.path.read_text()
    progress.record()
    progress.publish("COMPLETE")
    assert "100.00%" in progress.path.read_text()
    assert "Remaining   0" in progress.path.read_text()


def test_global_final_progress_waits_for_all_shards(tmp_path, monkeypatch):
    from mohh.experiments import _final_progress as module

    monkeypatch.setenv("MOHH_FINAL_PROGRESS_PATH", str(tmp_path / "progress.txt"))
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_TOTAL", "10")
    first = module.FinalProgress(tmp_path, 5, 0, 2)
    second = module.FinalProgress(tmp_path, 5, 0, 2)

    for _ in range(5):
        first.record()
    first.publish("COMPLETE")
    text = first.path.read_text()
    assert "RUNNING" in text
    assert "50.00%" in text
    assert "Remaining   5" in text

    for _ in range(5):
        second.record()
    second.publish("COMPLETE")
    text = second.path.read_text()
    assert "COMPLETE" in text
    assert "100.00%" in text
    assert "Remaining   0" in text


def test_global_final_progress_includes_reused_cells(tmp_path, monkeypatch):
    from mohh.experiments import _final_progress as module

    monkeypatch.setenv("MOHH_FINAL_PROGRESS_PATH", str(tmp_path / "progress.txt"))
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_TOTAL", "10")
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_REUSED", "6")
    progress = module.FinalProgress(tmp_path, 4, 6, 1)
    progress.publish("RUNNING")
    text = progress.path.read_text()
    assert "60.00%" in text
    assert "Remaining   4" in text


def test_global_final_progress_repairs_reused_count_after_worker_startup(
    tmp_path, monkeypatch
):
    from mohh.experiments import _final_progress as module

    monkeypatch.setenv("MOHH_FINAL_PROGRESS_PATH", str(tmp_path / "progress.txt"))
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_TOTAL", "10")
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_REUSED", "0")
    first = module.FinalProgress(tmp_path, 10, 0, 1)
    first.record(count=3)

    monkeypatch.setenv("MOHH_FINAL_PROGRESS_REUSED", "6")
    resumed = module.FinalProgress(tmp_path, 4, 6, 1)

    text = resumed.path.read_text()
    assert "Completed   9 / 10 cells (90.00%)" in text
    assert "Remaining   1" in text


def test_global_final_progress_publishes_heartbeat_and_active_task(
    tmp_path, monkeypatch
):
    from mohh.experiments import _final_progress as module

    monkeypatch.setenv("MOHH_FINAL_PROGRESS_PATH", str(tmp_path / "progress.txt"))
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_TOTAL", "10")
    progress = module.FinalProgress(tmp_path, 10, 0, 2)
    progress.heartbeat(2, "ge/instance/nsga2/rep-0")
    text = progress.path.read_text()
    assert "Active 2" in text
    assert "Active task ge/instance/nsga2/rep-0" in text


def test_global_final_progress_reports_active_tasks_per_shard(tmp_path, monkeypatch):
    from mohh.experiments import _final_progress as module

    monkeypatch.setenv("MOHH_FINAL_PROGRESS_PATH", str(tmp_path / "progress.txt"))
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_TOTAL", "4")
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_SHARD_COUNT", "2")
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_SHARD", "0")
    first = module.FinalProgress(tmp_path, 4, 0, 2)
    first.heartbeat(2, "shard-0-task")
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_SHARD", "1")
    second = module.FinalProgress(tmp_path, 4, 0, 2)
    second.heartbeat(1, "shard-1-task")

    text = second.path.read_text()
    assert "Workers     2   Active 3   Queued 1" in text
    assert "Shard 0    Active 2   Task shard-0-task" in text
    assert "Shard 1    Active 1   Task shard-1-task" in text


def test_global_final_progress_counts_completed_cells_by_instance(
    tmp_path, monkeypatch
):
    from mohh.experiments import _final_progress as module

    monkeypatch.setenv("MOHH_FINAL_PROGRESS_PATH", str(tmp_path / "progress.txt"))
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_TOTAL", "4")
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_INSTANCE_TOTALS", "a=2;b=2")
    progress = module.FinalProgress(tmp_path, 4, 0, 1)
    progress.record(instance_id="a")
    progress.publish("RUNNING")
    payload = json.loads((tmp_path / "progress-by-instance.json").read_text())
    assert payload["instances"]["a"]["completed"] == 1
    assert payload["instances"]["a"]["total"] == 2


def test_final_progress_counts_completed_cells_by_evaluator(tmp_path, monkeypatch):
    from mohh.experiments import _final_progress as module

    monkeypatch.setenv("MOHH_FINAL_PROGRESS_PATH", str(tmp_path / "progress.txt"))
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_TOTAL", "4")
    monkeypatch.setenv("MOHH_FINAL_PROGRESS_EVALUATOR_TOTALS", "moead=2;smsemoa=2")
    progress = module.FinalProgress(tmp_path, 4, 0, 2)
    progress.record(evaluator_id="smsemoa")
    progress.publish("RUNNING")
    text = progress.path.read_text()
    assert "MOEA progress" in text
    assert "smsemoa      1/2 failed 0" in text
    assert "moead        0/2 failed 0" in text
