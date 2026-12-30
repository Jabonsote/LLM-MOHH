"""Continue an interrupted GE search from its latest valid checkpoint."""

import hashlib
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]

from mohh.evaluation import EvaluationContext
from mohh.experiments.ge import (
    GESearchExperimentResult,
    moea_budget_id,
    resume_configured_ge,
)
from mohh.experiments.ge_artifacts import (
    publish_checkpoint,
    publish_run,
    record_failure,
)
from mohh.experiments.ge_external_archive import GEExternalArchive
from mohh.experiments.ge_result_payload import result_payload
from mohh.experiments.ge_resume_output import prepare_resume_output
from mohh.experiments.ge_resume_state import (
    InterruptedRun,
    load_interrupted_run,
)
from mohh.infrastructure.checkpoints import CheckpointIdentity
from mohh.operators.primitives import default_primitive_registry
from mohh.search.ge.core import Individual
from mohh.search.ge.historical_evaluator import HistoricalPermutationEvaluator


def resume_ge_run(source: Path, output: Path) -> GESearchExperimentResult:
    """Restore an interrupted run and publish a new, independently verifiable run."""
    run = load_interrupted_run(source)
    config = run.config
    prepare_resume_output(output, run.grammar_bytes, config, run.provenance)
    _copy_prior_archive(source, output)
    context = EvaluationContext(
        config.context_id,
        tuple(run.instances),
        config.moea_strategy.name if config.moea_strategy else config.moea.name,
        config.seed,
        (
            f"strategy:{config.moea_strategy.name}"
            if config.moea_strategy
            else moea_budget_id(config.moea)
        ),
    )
    identity = CheckpointIdentity(run.experiment_id, "ge-search-7")
    result, checkpoint = _resume_search(run, output, context, identity)
    _publish_resumed_run(run, output, result, checkpoint)
    return result


def _copy_prior_archive(source: Path, output: Path) -> None:
    """Copy the source archive into the resumed run without following symlinks."""
    archive = source / "archive"
    if not archive.is_dir() or archive.is_symlink():
        raise ValueError("resume source is missing a safe archive directory")
    for current, directories, files in os.walk(archive):
        for name in (*directories, *files):
            if Path(current, name).is_symlink():
                raise ValueError("resume archive contains a symlink")
    shutil.copytree(archive, output / "archive", symlinks=False)


def _resume_search(
    run: InterruptedRun,
    output: Path,
    context: EvaluationContext,
    identity: CheckpointIdentity,
) -> tuple[GESearchExperimentResult, tuple[int, str]]:
    checkpoints: list[tuple[int, str]] = []
    archive = GEExternalArchive(
        output / "archive",
        size=run.config.search.external_archive_size,
        seed=run.config.seed,
        generations=run.config.search.generations,
    )
    historical_selection: dict[str, object] = {}

    def observe_cohort(
        generation: int,
        cohort: tuple[Individual, ...],
        evaluator: HistoricalPermutationEvaluator,
    ) -> None:
        ranking = evaluator.ranking_snapshot
        if ranking is None:
            raise RuntimeError("GE resumed cohort observer received no active ranking")
        cohort_ids = tuple(item.candidate_id for item in cohort)
        missing = set(cohort_ids) - set(ranking.fitness)
        if missing:
            raise RuntimeError("GE resumed active ranking is missing cohort candidates")
        archive.update(
            generation,
            cohort,
            ranking,
            evaluator.candidate_instance_results,
            evaluator.objective_evaluations,
            context,
        )
        if (
            generation == run.config.search.generations
            and run.config.search.effective_elite_size() == 0
        ):
            finalist_ranking = evaluator.rank_candidates(archive.selection_ids)
            archive.publish_final_ranking(finalist_ranking, context)
            historical_selection.update(
                ranking=finalist_ranking,
                representatives=archive.representative_artifacts(finalist_ranking),
            )

    try:
        result = resume_configured_ge(
            run.grammar,
            run.config.search,
            run.snapshot,
            run.instances,
            context,
            run.config.moea,
            seed=run.config.seed,
            primitives=default_primitive_registry(),
            sampling=PermutationRandomSampling(),
            on_generation=lambda item: checkpoints.append(
                publish_checkpoint(output, identity, item)
            ),
            on_cohort=observe_cohort,
            moea_strategy=run.config.moea_strategy,
        )
    except Exception as error:
        record_failure(output, "resume", error)
        raise
    if isinstance(historical_selection, dict):
        selection = cast(dict[str, Any], historical_selection)
        result = replace(
            result,
            historical_selection_ranking=selection["ranking"],
            historical_representatives=selection["representatives"],
        )
    return result, checkpoints[-1]


def _publish_resumed_run(
    run: InterruptedRun,
    output: Path,
    result: GESearchExperimentResult,
    checkpoint: tuple[int, str],
) -> None:
    resolved = run.config.resolved(hashlib.sha256(run.grammar_bytes).hexdigest())
    payload = result_payload(
        run.experiment_id, resolved, run.provenance, result, checkpoint
    )
    publish_run(output, payload)
