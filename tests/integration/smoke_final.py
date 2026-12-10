"""Persist a small GE/LLaMEA and four-frame real-test-set smoke run."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from mohh.core.provenance import package_provenance
from mohh.evaluation.final import evaluate_final_budget_series
from mohh.experiments.final_evaluation import publish_final_evaluation_series
from mohh.experiments.store import ExperimentStore
from mohh.infrastructure.llm import OllamaProvider
from mohh.problems.kc import load_kc
from mohh.search.llamea import LlmGenerationConfig
from tests.integration.smoke_configuration import (
    DATASET_MANIFEST_PATH,
    GRAMMAR_PATH,
    LLM_CONFIG_PATH,
    TEST_DIRECTORY,
    read_json,
    resolved_config,
    selected_test_instances,
)
from tests.integration.smoke_evaluation import evaluate_real_instances
from tests.integration.smoke_searches import (
    generate_ge_candidate,
    generate_llamea_candidate,
)


def run_final_smoke(
    model: str, output_root: Path, test_directory: Path = TEST_DIRECTORY
) -> dict[str, Any]:
    """Use synthetic training search and two real held-out KC instances."""
    workflow_started = perf_counter_ns()
    files = selected_test_instances(test_directory)
    grammar_source = GRAMMAR_PATH.read_bytes()
    manifest_source = DATASET_MANIFEST_PATH.read_bytes()
    llm_config = replace(
        LlmGenerationConfig.from_mapping(read_json(LLM_CONFIG_PATH)), model=model
    )
    configuration = resolved_config(files, llm_config)
    resources = {path.name: path for path in files}
    resources["grammar/ge-final-smoke.bnf"] = GRAMMAR_PATH
    resources["datasets/mqap-original-test-smoke.json"] = DATASET_MANIFEST_PATH
    provenance = package_provenance(Path("src/mohh"), resources=resources)
    run = ExperimentStore(output_root).create_run(configuration, provenance, seed=42)
    run.publish_status("running", {"split": "test", "instance_count": len(files)})
    run.write_artifact("resources", "ge-final-smoke.bnf", grammar_source)
    run.write_artifact("resources", "mqap-original-test-smoke.json", manifest_source)

    try:
        observations, candidates, provider, timings = _execute(
            files, grammar_source, llm_config
        )
        frames = evaluate_final_budget_series(observations)
        timings["workflow_through_scoring_ns"] = perf_counter_ns() - workflow_started
        run.write_artifact("resources", "phase-timings.json", _json_bytes(timings))
        run.write_artifact("operators", "candidates.json", _json_bytes(candidates))
        run.write_artifact(
            "llm",
            "requests.json",
            _json_bytes([asdict(item) for item in provider.request_records]),
        )
        run.write_artifact(
            "llm",
            "attempts.json",
            _json_bytes([asdict(item) for item in provider.attempt_records]),
        )
        run.write_artifact(
            "llm",
            "responses.json",
            _json_bytes([asdict(item) for item in provider.response_records]),
        )
        publish_final_evaluation_series(run, observations, frames)
        summary = _summary(run, files, observations, frames, model, timings)
        run.write_artifact("reports", "smoke-summary.json", _json_bytes(summary))
        summary["verified_artifact_count"] = len(run.verify())
        run.publish_status("completed", summary)
        return summary
    except Exception as error:
        run.publish_status(
            "failed", {"error_type": type(error).__name__, "message": str(error)}
        )
        raise


def _execute(files, grammar_source, llm_config):
    timings: dict[str, Any] = {
        "kc_parse_ns": {},
        "training_stage_ns": {},
    }
    ge_started = perf_counter_ns()
    ge_operator, ge_details = generate_ge_candidate(grammar_source.decode("utf-8"))
    timings["training_stage_ns"]["ge_search_and_evaluation"] = (
        perf_counter_ns() - ge_started
    )
    provider = OllamaProvider(
        llm_config.model, llm_config.endpoint or "http://127.0.0.1:11434"
    )
    llm_started = perf_counter_ns()
    llm_operator, llm_details = generate_llamea_candidate(
        provider, llm_config.model, LLM_CONFIG_PATH
    )
    timings["training_stage_ns"]["llamea_iteration_end_to_end"] = (
        perf_counter_ns() - llm_started
    )
    instances = {}
    for path in files:
        load_started = perf_counter_ns()
        instances[path.name] = load_kc(path)
        timings["kc_parse_ns"][path.name] = perf_counter_ns() - load_started
    observations = evaluate_real_instances(
        files, instances, ge_operator, llm_operator, llm_config.model
    )
    candidates = {
        "ge": ge_details,
        "llamea": llm_details,
        "classics": ["cx", "pmx"],
    }
    return observations, candidates, provider, timings


def _summary(run, files, observations, frames, model, timings):
    run_evaluations = {}
    for item in observations:
        run_evaluations[item.run_id] = max(
            item.objective_evaluations,
            run_evaluations.get(item.run_id, 0),
        )
    frame_snapshots = {
        f"{budget_id}:{frame_id}": frame.snapshot_id
        for (budget_id, frame_id), frame in frames.items()
    }
    return {
        "experiment_id": run.experiment_id,
        "run_id": run.run_id,
        "run_directory": str(run.directory),
        "model": model,
        "dataset_split": "test",
        "instances": [path.name for path in files],
        "candidate_runs": len(run_evaluations),
        "budget_observations": len(observations),
        "objective_evaluations": sum(run_evaluations.values()),
        "timings": timings,
        "frame_snapshot_ids": frame_snapshots,
        "frame_ids": sorted({frame_id for _, frame_id in frames}),
        "budget_ids": sorted({budget_id for budget_id, _ in frames}),
        "median_front_count": sum(
            len(frame.median_fronts) for frame in frames.values()
        ),
    }


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
