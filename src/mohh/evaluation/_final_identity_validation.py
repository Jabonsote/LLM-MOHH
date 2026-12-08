"""Cross-observation identity checks for final-evaluation observations."""

from mohh.evaluation.final_contracts import FinalObservation


def validate_observation_identities(
    observations: tuple[FinalObservation, ...],
) -> None:
    """Reject inconsistent candidate, configuration or run identities."""
    candidates: dict[str, tuple[object, ...]] = {}
    configurations: dict[tuple[str, str], tuple[object, ...]] = {}
    for item in observations:
        candidate = _candidate_identity(item)
        if candidates.setdefault(item.candidate_id, candidate) != candidate:
            raise ValueError(
                f"candidate identity {item.candidate_id} refers to different methods "
                "or different generator or operator provenance"
            )
        key = (item.evaluator_moea_id, item.evaluation_configuration_id)
        identity = _configuration_identity(item)
        if configurations.setdefault(key, identity) != identity:
            raise ValueError(
                "evaluation configuration identity refers to different settings"
            )


def _candidate_identity(item: FinalObservation) -> tuple[object, ...]:
    return (
        item.method,
        item.generator_moea_id,
        item.generator_model_id,
        item.operator_artifact_id,
        item.representative,
    )


def _configuration_identity(item: FinalObservation) -> tuple[object, ...]:
    return (
        item.mutation_id,
        item.crossover_probability,
        item.mutation_probability,
        item.sampling_configuration_id,
    )


def validate_shared_context(observations: tuple[FinalObservation, ...]) -> None:
    """Reject mixed datasets, budgets, instance content, seeds or run IDs."""
    contexts = {(item.dataset_split, item.budget_id) for item in observations}
    if len(contexts) != 1:
        raise ValueError("final observations mix datasets or budgets")
    instances: dict[str, str] = {}
    seeds: dict[tuple[str, int], int] = {}
    run_ids: set[tuple[str, str]] = set()
    for item in observations:
        if (
            instances.setdefault(item.instance_id, item.instance_sha256)
            != item.instance_sha256
        ):
            raise ValueError("an instance identity refers to different content")
        key = (item.instance_id, item.repetition)
        if seeds.setdefault(key, item.seed) != item.seed:
            raise ValueError("paired candidates must use the same seed")
        run_key = (item.run_id, item.budget_id)
        if run_key in run_ids:
            raise ValueError("run identities must be unique within a budget")
        run_ids.add(run_key)
