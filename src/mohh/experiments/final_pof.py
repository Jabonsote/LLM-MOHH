"""Canonical POF fronts and offline verification for final frames.

The ``.pof`` format itself lives in :mod:`mohh.core.pof_format`, shared by
every generator; this module names the final-evaluation artifacts.
"""

import numpy as np

from mohh.core.pof_format import PofMetadata
from mohh.core.pof_format import pof_bytes as pof_bytes
from mohh.core.pof_format import pof_rows as pof_rows
from mohh.evaluation.final import FinalFrameResult, FinalMedianFront
from mohh.evaluation.final_contracts import FinalObservation


def _median_metadata(
    frame: FinalFrameResult, median: FinalMedianFront, coordinate_space: str
) -> PofMetadata | None:
    """Return the real population recorded for the median run, if unique."""
    populations = {
        observation.population_size
        for observation in frame.observations
        if observation.instance_id == median.instance_id
        and observation.candidate_id == median.candidate_id
        and observation.evaluator_moea_id == median.evaluator_moea_id
        and observation.repetition == median.repetition
    }
    if len(populations) != 1:
        return None
    return PofMetadata(
        mop=median.instance_id,
        n_obj=int(median.raw_front.shape[1]),
        population_size=populations.pop(),
        moea=median.evaluator_moea_id,
        run_id=str(median.repetition),
        frame_id=frame.frame_id,
        budget_id=frame.budget_id,
        candidate_id=median.candidate_id,
        configuration_id=median.evaluation_configuration_id,
        coordinate_space=coordinate_space,
        artifact_kind="median",
        selection_indicator=median.indicator,
    )


def _observation_metadata(
    frame: FinalFrameResult, observation: FinalObservation, coordinate_space: str
) -> PofMetadata:
    return PofMetadata(
        mop=observation.instance_id,
        n_obj=int(observation.front.shape[1]),
        population_size=observation.population_size,
        moea=observation.evaluator_moea_id,
        run_id=str(observation.repetition),
        frame_id=frame.frame_id,
        budget_id=frame.budget_id,
        candidate_id=observation.candidate_id,
        configuration_id=observation.evaluation_configuration_id,
        coordinate_space=coordinate_space,
        artifact_kind="run",
    )


def _normalized_front(frame: FinalFrameResult, observation: FinalObservation):
    low, high = (
        np.asarray(values, dtype=np.float64)
        for values in frame.instance_bounds[observation.instance_id]
    )
    return (observation.front - low) / (high - low)


def final_pof_artifacts(frame: FinalFrameResult) -> tuple[tuple[str, bytes], ...]:
    """Build raw and normalized POF files for one final frame snapshot.

    Median fronts carry explicit metadata derived from their recorded
    observation. Consolidated fronts aggregate runs and therefore remain in
    the legacy flat layout; consumers must not invent a population size for
    them from the number of consolidated points.
    """
    budget = artifact_component(frame.budget_id)
    artifacts = []
    for instance_id, front in sorted(frame.consolidated_fronts.items()):
        prefix = (
            f"{artifact_component(frame.frame_id)}-{budget}-"
            f"{artifact_component(instance_id)}"
        )
        normalized = frame.normalized_consolidated_fronts[instance_id]
        artifacts.append((f"{prefix}.pof", pof_bytes(front)))
        artifacts.append((f"{prefix}_norm.pof", pof_bytes(normalized)))
    for observation in sorted(frame.observations, key=_observation_sort):
        if observation.instance_id not in frame.instance_bounds:
            continue
        prefix = _observation_prefix(frame, budget, observation)
        metadata = _observation_metadata(frame, observation, "raw")
        normalized = _normalized_front(frame, observation)
        artifacts.append((f"{prefix}.pof", pof_bytes(observation.front, metadata)))
        norm_metadata = _observation_metadata(frame, observation, "normalized")
        artifacts.append((f"{prefix}_norm.pof", pof_bytes(normalized, norm_metadata)))
    for median in _all_medians(frame):
        prefix = _median_prefix(frame, budget, median)
        metadata = _median_metadata(frame, median, "raw")
        artifacts.append((f"{prefix}.pof", pof_bytes(median.raw_front, metadata)))
        artifacts.append(
            (
                f"{prefix}_norm.pof",
                pof_bytes(
                    median.normalized_front,
                    _median_metadata(frame, median, "normalized"),
                ),
            )
        )
    return tuple(artifacts)


def pof_layout(frame: FinalFrameResult) -> tuple[tuple[str, bytes], ...]:
    """Place a frame's POFs under ``budgets/<budget>/<raw|norm>/<instance>/``.

    Relative paths are sorted by (instance, kind, frame, budget, candidate,
    MOEA, repetition), so the layout is dynamic: any instance, operator or
    MOEA produced by any generator lands in its own ordered place without
    code changes. Consolidated fronts sort before median fronts of the same
    instance. The budget folder name is the readable ``budget_id``.
    """
    budget = artifact_component(frame.budget_id)
    placed: list[tuple[tuple[str, int, str, str, str, str, int], str, bytes]] = []
    for instance_id, front in frame.consolidated_fronts.items():
        instance = artifact_component(instance_id)
        prefix = f"{artifact_component(frame.frame_id)}-{budget}-{instance}"
        normalized = frame.normalized_consolidated_fronts[instance_id]
        key = (instance, 0, frame.frame_id, frame.budget_id, "", "", 0)
        placed.append(
            (key, f"budgets/{budget}/raw/{instance}/{prefix}.pof", pof_bytes(front))
        )
        placed.append(
            (
                key,
                f"budgets/{budget}/norm/{instance}/{prefix}.pof",
                pof_bytes(normalized),
            )
        )
    for observation in frame.observations:
        if observation.instance_id not in frame.instance_bounds:
            continue
        instance = artifact_component(observation.instance_id)
        prefix = _observation_prefix(frame, budget, observation)
        metadata = _observation_metadata(frame, observation, "raw")
        normalized = _normalized_front(frame, observation)
        key = (
            instance,
            1,
            frame.frame_id,
            frame.budget_id,
            observation.candidate_id,
            observation.evaluator_moea_id,
            observation.repetition,
        )
        placed.append(
            (
                key,
                f"budgets/{budget}/raw/{instance}/{prefix}.pof",
                pof_bytes(observation.front, metadata),
            )
        )
        placed.append(
            (
                key,
                f"budgets/{budget}/norm/{instance}/{prefix}.pof",
                pof_bytes(
                    normalized, _observation_metadata(frame, observation, "normalized")
                ),
            )
        )
    for median in _all_medians(frame):
        instance = artifact_component(median.instance_id)
        prefix = _median_prefix(frame, budget, median)
        metadata = _median_metadata(frame, median, "raw")
        key = (
            instance,
            2,
            frame.frame_id,
            frame.budget_id,
            median.candidate_id,
            median.evaluator_moea_id,
            median.repetition,
        )
        placed.append(
            (
                key,
                f"budgets/{budget}/raw/{instance}/{prefix}.pof",
                pof_bytes(median.raw_front, metadata),
            )
        )
        placed.append(
            (
                key,
                f"budgets/{budget}/norm/{instance}/{prefix}.pof",
                pof_bytes(
                    median.normalized_front,
                    _median_metadata(frame, median, "normalized"),
                ),
            )
        )
    placed.sort(key=lambda item: item[0])
    return tuple((relative, content) for _, relative, content in placed)


def artifact_component(value: str) -> str:
    """Return a safe artifact-name component for arbitrary identities."""
    return "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in value)


def _all_medians(frame: FinalFrameResult) -> tuple[FinalMedianFront, ...]:
    """Return all indicator-specific medians in deterministic order."""
    medians = [
        median
        for indicator in sorted(frame.median_fronts_by_indicator)
        for median in frame.median_fronts_by_indicator[indicator]
    ]
    return tuple(sorted(medians, key=_median_sort))


def _observation_sort(observation: FinalObservation) -> tuple[str, str, str, int]:
    return (
        observation.instance_id,
        observation.candidate_id,
        observation.evaluator_moea_id,
        observation.repetition,
    )


def _median_sort(median: FinalMedianFront) -> tuple[str, str, str, str, int]:
    return (
        median.instance_id,
        median.candidate_id,
        median.evaluator_moea_id,
        median.indicator,
        median.repetition,
    )


def _observation_prefix(
    frame: FinalFrameResult, budget: str, observation: FinalObservation
) -> str:
    return (
        f"{artifact_component(frame.frame_id)}-{budget}-"
        f"{artifact_component(observation.instance_id)}-run-"
        f"{artifact_component(observation.candidate_id)}-"
        f"{artifact_component(observation.evaluator_moea_id)}-"
        f"{observation.repetition}"
    )


def _median_prefix(
    frame: FinalFrameResult, budget: str, median: FinalMedianFront
) -> str:
    return (
        f"{artifact_component(frame.frame_id)}-{budget}-"
        f"{artifact_component(median.instance_id)}-median-"
        f"{artifact_component(median.candidate_id)}-"
        f"{artifact_component(median.evaluator_moea_id)}-"
        f"{artifact_component(median.indicator)}-{median.repetition}"
    )
