"""Persistence helpers for configured LLaMEA experiments."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mohh.configuration_llamea import LLaMEAExperimentConfig
from mohh.experiments.store import ExperimentRun
from mohh.infrastructure.checkpoints import CheckpointIdentity, save_llamea_checkpoint
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.search.llamea.models import LLaMEAResult
from mohh.search.llamea.priors import PriorScreening
from mohh.search.llamea.state import LLaMEASearchState


def persist_configured_provenance(
    run: ExperimentRun,
    config: LLaMEAExperimentConfig,
    provenance: Mapping[str, Any],
) -> None:
    """Save the effective run context as an immutable raw artifact."""
    run.write_artifact(
        "raw",
        "resolved-run.json",
        json_bytes(
            {
                "schema": "llamea-run-1",
                "dataset_split": config.dataset_split,
                "context_id": config.context_id,
                "seed": config.seed,
                "provenance": dict(provenance),
            }
        ),
    )


def persist_operator(run: ExperimentRun, artifact: PermutationSourceArtifact) -> None:
    """Store operator source and its structured, content-addressed record."""
    run.write_artifact(
        "operators", f"{artifact.source_sha256}.py", artifact.source.encode("utf-8")
    )
    run.write_artifact(
        "operators",
        f"{artifact.artifact_sha256}.json",
        json_bytes(artifact.to_payload()),
    )


def persist_prior_screening(
    run: ExperimentRun,
    screening: PriorScreening[PermutationSourceArtifact],
    objective_evaluations: int,
) -> None:
    """Persist joint prior scores and their shared ranking context."""
    if type(objective_evaluations) is not int or objective_evaluations < 0:
        raise ValueError("prior screening evaluation count must be non-negative")
    run.write_artifact(
        "events",
        "strong-prior-screening.json",
        json_bytes(
            {
                "schema": "llamea-prior-screening-1",
                "snapshot_id": screening.snapshot_id,
                "selected_candidate_id": screening.selected_candidate_id,
                "selected_fingerprint": screening.selected_fingerprint,
                "objective_evaluations": objective_evaluations,
                "evaluations": [
                    {
                        "candidate_id": item.candidate_id,
                        "fingerprint": item.fingerprint,
                        "score": item.score,
                        "selected": (
                            item.candidate_id == screening.selected_candidate_id
                        ),
                    }
                    for item in screening.evaluations
                ],
            }
        ),
    )


def persist_state_sources(
    run: ExperimentRun,
    state: LLaMEASearchState[PermutationSourceArtifact],
) -> None:
    """Ensure every source referenced by a checkpoint is persisted."""
    candidates = (state.initial_candidate, state.incumbent, *state.proposals)
    for candidate in candidates:
        if not isinstance(candidate, PermutationSourceArtifact):
            raise TypeError("LLaMEA candidates must be permutation source artifacts")
        persist_operator(run, candidate)


def checkpoint_bytes(
    experiment_id: str,
    state: LLaMEASearchState[PermutationSourceArtifact],
) -> bytes:
    """Serialize a search-state checkpoint without leaving temporary files."""
    identity = CheckpointIdentity(experiment_id, protocol_version="llamea-source-1")
    with tempfile.TemporaryDirectory(prefix="llamea-checkpoint-") as directory:
        path = Path(directory) / "checkpoint.json"
        save_llamea_checkpoint(
            path,
            identity=identity,
            state=state,
            encode_candidate=lambda candidate: _as_artifact(candidate).to_payload(),
        )
        return path.read_bytes()


def persist_result(
    run: ExperimentRun,
    result: LLaMEAResult[PermutationSourceArtifact],
) -> None:
    """Save the immutable summary of the completed LLaMEA search."""
    run.write_artifact(
        "results",
        "llamea-result.json",
        json_bytes(
            {
                "schema": "llamea-result-2",
                "iterations": result.iterations,
                "target_iterations": result.target_iterations,
                "proposal_strategy_seed": (
                    result.checkpoint_state.proposal_strategy_seed
                    if result.checkpoint_state is not None
                    else None
                ),
                "proposal_generation": _proposal_contexts(result),
                "scores": list(result.scores),
                "accepted": list(result.accepted),
                "incumbent_id": result.incumbent_id,
                "incumbent_sha256": result.incumbent.artifact_sha256,
                "proposals": [item.artifact_sha256 for item in result.proposals],
                "feedback": [
                    {
                        "policy": item.policy,
                        "context_id": item.context_id,
                        "values": dict(item.values),
                        "reason": item.reason,
                        "repair_stage": item.repair_stage,
                        "repair_cause_type": item.repair_cause_type,
                    }
                    for item in result.feedback
                ],
            }
        ),
    )


def persist_llm_ledger(run: ExperimentRun, ledger_path: Path | None) -> None:
    """Index the durable provider ledger in the experiment artifact store."""
    if ledger_path is None or not ledger_path.is_file():
        return
    run.write_artifact("llm", ledger_path.name, ledger_path.read_bytes())


def json_bytes(value: Mapping[str, Any]) -> bytes:
    """Encode deterministic, finite JSON for experiment artifacts."""
    return (
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")


def _proposal_contexts(
    result: LLaMEAResult[PermutationSourceArtifact],
) -> list[dict[str, object]]:
    state = (
        result.checkpoint_state.generation_state
        if result.checkpoint_state is not None
        else None
    )
    if state is None:
        return []
    contexts = state.get("proposal_contexts", ())
    if not isinstance(contexts, (tuple, list)):
        raise ValueError("LLaMEA proposal context trace must be a sequence")
    expected = {
        "iteration",
        "strategy",
        "prompt_source_candidate_id",
        "prompt_source_fingerprint",
        "compared_incumbent_id",
        "compared_incumbent_fingerprint",
    }
    if any(not isinstance(item, Mapping) or set(item) != expected for item in contexts):
        raise ValueError("LLaMEA proposal context trace is invalid")
    if (
        result.checkpoint_state is not None
        and result.checkpoint_state.proposal_strategy_seed is not None
        and len(contexts) != result.iterations
    ):
        raise ValueError("LLaMEA proposal context trace is incomplete")
    return [dict(item) for item in contexts]


def _as_artifact(candidate: object) -> PermutationSourceArtifact:
    if not isinstance(candidate, PermutationSourceArtifact):
        raise TypeError("LLaMEA candidates must be permutation source artifacts")
    return candidate
