"""Experimental cluster-style prompt history and search summary."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mohh.analysis.pof.io import PofFile
from mohh.core.pof_format import PofMetadata
from mohh.experiments.llamea_persistence import (
    persist_search_summary,
    write_progress_status,
)
from mohh.experiments.store import ExperimentStore
from mohh.infrastructure.permutation_source_artifact import PermutationSourceArtifact
from mohh.search.llamea.feedback import FeedbackArtifact, build_feedback
from mohh.search.llamea.loop_helpers import _with_prompt_history
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.prompt import (
    bounded_prompt,
    fit_generation_parameters,
    render_with_feedback,
)
from mohh.search.llamea.state import LLaMEASearchState, ProposalGenerationFailure

SOURCE_A = (
    "def crossover(parent_a, parent_b, random_seed):\n    return parent_a, parent_b\n"
)
SOURCE_B = (
    "def crossover(parent_a, parent_b, random_seed):\n    return parent_b, parent_a\n"
)


def _artifact(source: str) -> PermutationSourceArtifact:
    return PermutationSourceArtifact.create(source)


def _state(completed: int = 1) -> LLaMEASearchState[PermutationSourceArtifact]:
    initial = _artifact(SOURCE_A)
    proposal = _artifact(SOURCE_B)
    fingerprints = (initial.artifact_sha256,) + (proposal.artifact_sha256,) * completed
    # The proposal was rejected, so the incumbent remains the initial
    # candidate and its score is the last score in the trace.
    return LLaMEASearchState(
        target_iterations=50,
        accept_equal=False,
        initial_candidate=initial,
        initial_fingerprint=initial.artifact_sha256,
        completed_iterations=completed,
        incumbent=initial,
        incumbent_id="llamea:initial",
        incumbent_score=1.5 if completed else 1.0,
        candidate_fingerprints=fingerprints,
        scores=(1.0,) + (1.5,) * completed,
        accepted=(False,) * completed,
        proposals=(proposal,) * completed,
        feedback=(FeedbackArtifact("disabled", None, {}),) * completed,
        generation_failures=(
            ProposalGenerationFailure(0, 0, "validation", "BadSource", "r-0", True),
        ),
        operator_families=("cycle",) * completed,
        best_score=1.0 if completed else 1.0,
        best_iteration=0,
    )


@pytest.mark.parametrize("accepted", [True, False])
def test_prompt_uses_only_pair_ranks_for_both_decisions(accepted):
    from mohh.ranking import rank_cohort
    from mohh.search.llamea.generation import attach_comparison_context

    snapshot = replace(
        rank_cohort({"a": [[1, 2]], "b": [[2, 1]]}),
        instance_ranks={
            "x": {"a": 1, "b": 2},
            "y": {"a": 1.5, "b": 1.5},
            "z": {"a": 1, "b": 2},
        },
    )
    feedback = attach_comparison_context(
        build_feedback("ranking", snapshot), "a", snapshot, accepted
    )
    prompt = render_with_feedback(lambda _: "BASE", None, feedback)
    assert feedback.proposal_id == ("a" if accepted else "b")
    assert f"accepted={str(accepted).lower()}" in prompt
    assert "incumbent_mean_rank=" in prompt and "proposal_mean_rank=" in prompt
    assert all(key not in prompt for key in ("wins=", "ties=", "losses="))


def test_prompt_history_is_disabled_by_default() -> None:
    state = _state()
    artifact = FeedbackArtifact("disabled", None, {})
    assert _with_prompt_history(artifact, state, LLaMEAConfig()) is artifact


def test_prompt_history_rendering_and_last_error() -> None:
    state = _state()
    config = LLaMEAConfig(prompt_history=2)
    artifact = _with_prompt_history(
        FeedbackArtifact("disabled", None, {}), state, config
    )
    prompt = render_with_feedback(lambda _: "BASE", None, artifact)
    assert "Recent attempts" in prompt
    assert "decision=rejected" in prompt
    assert "estimated_family=cycle" not in prompt
    assert "Last error" not in prompt


def test_history_keeps_outcome_without_duplicating_current_ranking():
    feedback = FeedbackArtifact(
        "ranking", "snapshot", {"llamea:proposal:1": 1.8, "llamea:initial": 1.2}
    )
    artifact = _with_prompt_history(feedback, _state(), LLaMEAConfig(prompt_history=1))
    assert len(artifact.history) == 1
    assert "decision=rejected" in artifact.history[0]
    assert "estimated_family=cycle" not in artifact.history[0]
    assert "incumbent=1.2 proposal=1.8" not in artifact.history[0]


def test_configured_ranking_renderer_includes_history() -> None:
    from mohh.experiments.llamea_generation import render_ranking_feedback

    artifact = FeedbackArtifact(
        "ranking",
        "ctx",
        {"llamea:initial": 1.0},
        history=("iter 1: cycle mean_rank=1.5 rejected",),
        last_error="iter 1: validation BadSource",
    )
    prompt = render_ranking_feedback(None, artifact, template="compact")
    assert "Recent attempts" in prompt
    assert "cycle mean_rank=1.5 rejected" in prompt
    assert "Last error:" in prompt
    assert "Reminder:" not in prompt


def test_prompt_compaction_drops_optional_memory_before_output_contract():
    feedback = FeedbackArtifact(
        "disabled",
        None,
        {},
        history=("recent",),
        mechanisms=("old observation " * 2000,),
    )
    compacted = bounded_prompt(
        lambda item: (
            "CORE CONTRACT "
            + str(item.history)
            + str(item.mechanisms)
            + " Answer in exactly this format:"
        ),
        feedback,
        4096,
        (("max_tokens", 4096),),
    )
    assert "recent" in compacted
    assert "old observation" not in compacted
    assert "CORE CONTRACT" in compacted
    assert "Answer in exactly this format:" in compacted
    parameters = fit_generation_parameters(compacted, 4096, (("max_tokens", 4096),))
    assert dict(parameters)["max_tokens"] < 4096


def test_ranking_feedback_explains_incumbent_proposal_mean_rank() -> None:
    from mohh.search.llamea.prompt import render_with_feedback

    prompt = render_with_feedback(
        lambda _: "BASE",
        None,
        FeedbackArtifact(
            "ranking",
            "ctx",
            {"llamea:initial": 1.24, "llamea:proposal:1": 1.58},
            incumbent_id="llamea:initial",
            proposal_id="llamea:proposal:1",
            accepted=False,
        ),
    )

    assert "incumbent_mean_rank=1.24 proposal_mean_rank=1.58 delta=+0.34" in prompt
    assert "direction=proposal_worse" in prompt
    assert "scope=previous_evaluated_cohort_only" in prompt
    assert "accepted=false" in prompt
    assert "direction=proposal_worse" in prompt
    assert "best_score_so_far" not in prompt
    assert "proposal_beats_best_so_far" not in prompt


def test_feedback_history_validation_rejects_multiline_entries() -> None:
    with pytest.raises(ValueError, match="single-line"):
        build_feedback("disabled", history=("two\nlines",))


def test_search_config_accepts_cluster_history_options() -> None:
    config = LLaMEAConfig(prompt_history=8, summary_every=10)
    assert config.prompt_history == 8
    assert config.summary_every == 10


def test_persist_search_summary_writes_diversity_and_timeline(tmp_path) -> None:
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=1)
    persist_search_summary(
        run, _state(), target_iterations=50,
        latest_ranks={"llamea:initial": 1.5, "llamea:proposal:1": 1.5},
    )
    record = next(
        item
        for item in run.verify_artifacts()
        if item["path"].endswith("search-summary-000001.json")
    )
    payload = __import__("json").loads((run.directory / record["path"]).read_text())
    assert payload["completed_iterations"] == 1
    assert payload["incumbent_iteration"] == 0
    assert payload["score_scope"] == "local_cohort"
    assert (
        payload["best_score_scope"]
        == "incumbent_proposal_cohort_at_last_acceptance"
    )
    assert payload["improvements"] == 0
    assert payload["operator_families"] == ["cycle"]
    assert payload["code_diversity"]["unique_codes"] == 2
    assert payload["timeline"][0]["accepted"] is False
    assert payload["timeline"][0]["incumbent_rank"] == 1.5
    assert payload["timeline"][0]["proposal_rank"] == 1.5
    assert payload["timeline"][0]["ranking_delta"] == 0


def test_search_summary_reports_behavioral_and_family_diversity(tmp_path) -> None:
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=1)
    state = replace(
        _state(completed=2),
        generation_state={
            "proposal_notes": (
                {"behavior_sha256": "same"},
                {"behavior_sha256": "same"},
            )
        },
    )
    persist_search_summary(run, state, target_iterations=50)

    record = next(
        item
        for item in run.verify_artifacts()
        if item["path"].endswith("search-summary-000002.json")
    )
    payload = __import__("json").loads((run.directory / record["path"]).read_text())
    assert payload["behavior_diversity"] == {
        "profiles_recorded": 2,
        "unique_profiles": 1,
        "duplicate_profiles": 1,
        "coverage": 1.0,
    }
    assert payload["family_outcomes"]["cycle"] == {"proposals": 2, "accepted": 0}


def test_persist_state_sources_mirrors_best_py(tmp_path) -> None:
    from mohh.experiments.llamea_persistence import persist_state_sources

    run = ExperimentStore(tmp_path).create_run({}, {}, seed=1)
    state = _state()
    persist_state_sources(run, state)
    best = run.directory / "operators" / "best.py"
    assert best.exists()
    assert best.read_bytes() == state.incumbent.source.encode("utf-8")
    # Every distinct individual source is also present as .py.
    assert (
        run.directory
        / "operators"
        / "generation-0000"
        / f"{state.initial_candidate.source_sha256}.py"
    ).exists()

    changed = replace(state, incumbent=state.proposals[0])
    persist_state_sources(run, changed)
    assert best.read_bytes() == changed.incumbent.source.encode("utf-8")
    run.verify()


def test_llamea_progress_status_contains_operator_and_ranking(tmp_path) -> None:
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=1)
    state = _state()

    class Snapshot:
        indicator = "hypervolume"
        snapshot_id = "ranking-snapshot-test"
        ranks = {"llamea:initial": 1.0, "llamea:proposal:1": 2.0}
        fitness = {"llamea:initial": 1.0, "llamea:proposal:1": 1.5}

    write_progress_status(
        run,
        state,
        target_iterations=50,
        ranking_snapshot=Snapshot(),
    )
    status = (run.directory / "progress.status.txt").read_text(encoding="utf-8")
    view = (run.directory / "progress.view.txt").read_text(encoding="utf-8")
    assert "phase=running" in status
    assert "iteration=1" in status
    assert "operator_id=llamea:proposal:1" in status
    assert "operator_family=cycle" in status
    assert "accepted=false" in status
    assert "incumbent_rank=1.0" in status
    assert "proposal_rank=2.0" in status
    assert "ranking_snapshot=ranking-snapshot-test" in status
    assert "generation=1" in status
    assert "best_file=operators/best.py" in status
    assert f"best_sha256={state.incumbent.source_sha256}" in status
    assert "source_preview=" in status
    assert "accept_reason=rejected" in status
    assert "MOHH | LLaMEA SEARCH" in view
    assert "generation   : 1 / 50" in view
    assert "incumbent" in view
    assert "incumbent_changed=false" in status


def test_llamea_progress_status_compares_accepted_proposal_to_previous_incumbent(
    tmp_path,
) -> None:
    run = ExperimentStore(tmp_path).create_run({}, {}, seed=1)
    state = replace(
        _state(),
        completed_iterations=1,
        incumbent=_artifact(SOURCE_B),
        incumbent_id="llamea:proposal:1",
        incumbent_score=1.0,
        candidate_fingerprints=(
            _artifact(SOURCE_A).artifact_sha256,
            _artifact(SOURCE_B).artifact_sha256,
        ),
        scores=(2.0, 1.0),
        accepted=(True,),
        proposals=(_artifact(SOURCE_B),),
    )

    class Snapshot:
        indicator = "hypervolume"
        snapshot_id = "ranking-snapshot-test"
        ranks = {"llamea:initial": 2.0, "llamea:proposal:1": 1.0}
        fitness = {"llamea:initial": 2.0, "llamea:proposal:1": 1.0}

    write_progress_status(
        run,
        state,
        target_iterations=50,
        ranking_snapshot=Snapshot(),
        previous_incumbent_id="llamea:initial",
    )
    status = (run.directory / "progress.status.txt").read_text(encoding="utf-8")
    assert "ranking_delta=-1" in status
    assert "ranking_direction=proposal_better" in status


def test_explicit_metadata_from_pof_is_available_to_analysis() -> None:
    metadata = PofMetadata("P1", 2, 105, "moead", "0", "all", "budget", "candidate")
    pof = PofFile(Path("x.pof"), 2, 2, np.array([[0.0, 1.0], [1.0, 0.0]]), metadata)
    assert pof.metadata == metadata
