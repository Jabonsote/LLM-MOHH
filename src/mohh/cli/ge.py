"""CLI orchestration for configured GE runs."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]

from mohh.configuration.ge import GEExperimentConfig
from mohh.evaluation import EvaluationContext
from mohh.experiments.ge import (
    GESearchExperimentResult,
    moea_budget_id,
    run_configured_ge,
)
from mohh.experiments.ge_artifacts import (
    make_candidate_observer,
    prepare_run,
    publish_checkpoint,
    publish_run,
    record_failure,
)
from mohh.experiments.ge_configuration import load_ge_configuration
from mohh.experiments.ge_external_archive import GEExternalArchive
from mohh.experiments.ge_result_payload import result_payload
from mohh.experiments.ge_resume import resume_ge_run
from mohh.experiments.ge_verification import verify_run
from mohh.grammar import Grammar
from mohh.grammar.observability import MappingEvent
from mohh.infrastructure.checkpoints import CheckpointIdentity
from mohh.operators.primitives import default_primitive_registry
from mohh.problems.contracts import Problem
from mohh.search.ge.core import Individual
from mohh.search.ge.historical_evaluator import HistoricalPermutationEvaluator
from mohh.telemetry import EventLog, record_mapping_event


def run_ge_command(args: argparse.Namespace) -> None:
    if args.search_action == "verify":
        if not verify_run(args.run_dir):
            raise ValueError("GE run verification failed")
        print("OK")
        return
    if args.search_action == "resume":
        resume_ge_run(args.run_dir, args.output_dir)
        print(args.output_dir)
        return
    if args.search_action == "run" and args.configuration.is_dir():
        resume_ge_run(args.configuration, args.output_dir)
        print(args.output_dir)
        return
    config, grammar, source, instances = load_ge_configuration(args.configuration)
    if args.search_action == "validate":
        print(json.dumps(_validation_summary(config, source, instances), indent=2))
        return
    _execute(args.output_dir, config, grammar, source, instances)


def _execute(
    output: Path,
    config: GEExperimentConfig,
    grammar: Grammar,
    source: bytes,
    instances: dict[str, Problem],
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    stage = "prepare_artifacts"
    try:
        resolved, provenance, experiment_id = prepare_run(output, config, source)
        identity = CheckpointIdentity(experiment_id, "ge-search-7")
        stage = "search"
        result, checkpoint = _run_search(output, config, grammar, instances, identity)
        stage = "publish_result"
        publish_run(
            output,
            result_payload(experiment_id, resolved, provenance, result, checkpoint),
        )
    except Exception as error:
        record_failure(output, stage, error)
        raise
    print(output)


def _run_search(
    output: Path,
    config: GEExperimentConfig,
    grammar: Grammar,
    instances: dict[str, Problem],
    identity: CheckpointIdentity,
) -> tuple[GESearchExperimentResult, tuple[int, str]]:
    checkpoints: list[tuple[int, str]] = []
    context = EvaluationContext(
        config.context_id,
        tuple(instances),
        config.moea_strategy.name if config.moea_strategy else config.moea.name,
        config.seed,
        (
            f"strategy:{config.moea_strategy.name}"
            if config.moea_strategy
            else moea_budget_id(config.moea)
        ),
    )
    archive = GEExternalArchive(
        output / "archive",
        size=config.search.external_archive_size,
        seed=config.seed,
        generations=config.search.generations,
    )
    historical_selection: dict[str, Any] = {}

    def observe_cohort(
        generation: int,
        cohort: tuple[Individual, ...],
        evaluator: HistoricalPermutationEvaluator,
    ) -> None:
        ranking = evaluator.ranking_snapshot
        if ranking is None:
            raise RuntimeError("GE cohort observer received no active ranking")
        cohort_ids = tuple(item.candidate_id for item in cohort)
        missing = set(cohort_ids) - set(ranking.fitness)
        if missing:
            raise RuntimeError("GE active ranking is missing cohort candidates")
        archive.update(
            generation,
            cohort,
            ranking,
            evaluator.candidate_instance_results,
            evaluator.objective_evaluations,
            context,
        )
        if (
            generation == config.search.generations
            and config.search.effective_elite_size() == 0
        ):
            finalist_ranking = evaluator.rank_candidates(archive.selection_ids)
            archive.publish_final_ranking(finalist_ranking, context)
            historical_selection.update(
                ranking=finalist_ranking,
                representatives=archive.representative_artifacts(finalist_ranking),
            )

    mapping_log = EventLog(experiment_id=identity.experiment_id, run_id=output.name)

    def observe_mapping(event: MappingEvent) -> None:
        try:
            record_mapping_event(
                mapping_log,
                event,
                mapping_id=event.mapping_id or "unidentified",
            )
        except Exception:  # noqa: BLE001 - audit must not stop GE
            return

    try:
        result = run_configured_ge(
            grammar,
            config.search,
            instances,
            context,
            config.moea,
            seed=config.seed,
            primitives=default_primitive_registry(),
            sampling=PermutationRandomSampling(),
            on_generation=lambda snap: checkpoints.append(
                publish_checkpoint(output, identity, snap)
            ),
            on_candidate=make_candidate_observer(output),
            on_cohort=observe_cohort,
            progress_path=output / "evaluation-progress.jsonl",
            mapping_observer=observe_mapping,
            moea_strategy=config.moea_strategy,
        )
    finally:
        try:
            mapping_log.publish(output / "events" / "mapping.jsonl")
        except Exception:  # noqa: BLE001 - audit must not stop GE
            pass
    if historical_selection:
        result = replace(
            result,
            historical_selection_ranking=historical_selection["ranking"],
            historical_representatives=historical_selection["representatives"],
        )
    return result, checkpoints[-1]


def _validation_summary(
    config: GEExperimentConfig, source: bytes, instances: dict[str, Problem]
) -> dict[str, Any]:
    grammar_sha256 = hashlib.sha256(source).hexdigest()
    return {
        "schema_version": "ge-validation-1",
        "grammar_sha256": grammar_sha256,
        "search": config.resolved(grammar_sha256)["search"],
        "instances": [
            {
                "id": key,
                "problem": type(problem).__name__,
                "variables": problem.n_var,
                "objectives": problem.n_obj,
            }
            for key, problem in instances.items()
        ],
        "moea": config.moea.name,
        "moea_strategy": (
            None if config.moea_strategy is None else config.moea_strategy.to_mapping()
        ),
        "seed": config.seed,
        "context_id": config.context_id,
    }
