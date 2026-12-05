"""Identity and pairing checks for final-evaluation observations."""

from typing import Any

from numpy.typing import NDArray

from mohh.evaluation.final_contracts import FinalObservation


def validate_observations(observations: tuple[FinalObservation, ...]) -> None:
    if not observations:
        raise ValueError("at least one final observation is required")
    if len({item.front.shape[1] for item in observations}) != 1:
        raise ValueError("all final fronts must have the same objective count")
    identities = [
        (
            item.candidate_id,
            item.evaluator_moea_id,
            item.evaluation_configuration_id,
            item.instance_id,
            item.repetition,
            item.budget_id,
        )
        for item in observations
    ]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate candidate/instance/repetition observation")
    if len({item.paired_initial_population for item in observations}) != 1:
        raise ValueError("final observations mix paired and unpaired designs")
    _validate_candidate_and_configuration_identities(observations)
    _validate_shared_context(observations)


def _validate_candidate_and_configuration_identities(
    observations: tuple[FinalObservation, ...],
) -> None:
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


def validate_frame_balance(
    frame_id: str, observations: tuple[FinalObservation, ...]
) -> None:
    configurations = {
        (item.candidate_id, item.evaluator_moea_id, item.evaluation_configuration_id)
        for item in observations
    }
    _validate_configuration_coverage(frame_id, configurations)
    repetitions = {item.repetition for item in observations}
    expected_runs = len(configurations) * len(repetitions)
    instances: dict[str, list[FinalObservation]] = {}
    for item in observations:
        instances.setdefault(item.instance_id, []).append(item)
    for instance_id, members in sorted(instances.items()):
        # Rows are unique and drawn from the frame-wide configuration and repetition
        # sets, so the expected count guarantees every cell is present.
        if len(members) != expected_runs or not _has_paired_schedule(members):
            raise ValueError(
                f"frame {frame_id} has incomplete or unpaired repetitions for "
                f"{instance_id}"
            )
        _validate_initial_population_groups(members, instance_id, frame_id)


def _validate_configuration_coverage(
    frame_id: str, configurations: set[tuple[str, str, str]]
) -> None:
    candidates = {candidate for candidate, _, _ in configurations}
    evaluators = {evaluator for _, evaluator, _ in configurations}
    pairs = {(candidate, evaluator) for candidate, evaluator, _ in configurations}
    if len(pairs) != len(candidates) * len(evaluators):
        raise ValueError(
            f"frame {frame_id} has incomplete or unpaired evaluator coverage"
        )

    defaults = {
        (candidate, evaluator)
        for candidate, evaluator, name in configurations
        if name == "default"
    }
    if len(defaults) != len(candidates) * len({evaluator for _, evaluator in defaults}):
        raise ValueError(f"frame {frame_id} requires explicit candidate configurations")


def _has_paired_schedule(members: list[FinalObservation]) -> bool:
    schedules: dict[tuple[int, str, str], tuple[object, ...]] = {}
    # Different MOEAs may use different population sizes; pair within each
    # repetition, sampler, and size stratum.
    paired_groups: dict[tuple[int, int], tuple[str, str | None, int]] = {}
    for item in members:
        schedule = (
            item.seed,
            item.requested_generations,
            item.population_size,
            item.sampling_configuration_id,
        )
        key = (
            item.repetition,
            item.evaluator_moea_id,
            item.evaluation_configuration_id,
        )
        if schedules.setdefault(key, schedule) != schedule:
            return False
        if (
            _requires_paired_population(item)
            and item.initial_population_group_id is not None
            and item.sampling_seed is not None
        ):
            identity = (
                item.initial_population_group_id,
                item.sampling_configuration_id,
                item.sampling_seed,
            )
            stratum = (
                item.repetition,
                item.population_size,
            )
            if paired_groups.setdefault(stratum, identity) != identity:
                return False
    return True


def _requires_paired_population(item: FinalObservation) -> bool:
    return item.paired_initial_population is True or item.dataset_split == "test"


def _validate_shared_context(observations: tuple[FinalObservation, ...]) -> None:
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


def _validate_initial_population_groups(
    members: list[FinalObservation], instance_id: str, frame_id: str
) -> None:
    paired_design = any(_requires_paired_population(item) for item in members)
    if paired_design and not _has_population_provenance(members):
        detail = (
            "test initial-population provenance"
            if any(item.dataset_split == "test" for item in members)
            else "paired initial-population provenance"
        )
        raise ValueError(f"frame {frame_id} lacks {detail} for {instance_id}")
    paired_members = (
        members
        if paired_design
        else [item for item in members if item.initial_population_group_id]
    )
    groups: dict[tuple[object, ...], list[FinalObservation]] = {}
    for item in paired_members:
        key: tuple[object, ...]
        if paired_design:
            key = (item.repetition, item.population_size)
        else:
            key = (
                item.repetition,
                item.sampling_configuration_id,
                item.initial_population_group_id,
                item.sampling_seed,
                item.population_size,
            )
        groups.setdefault(key, []).append(item)
    for group_key, group_members in groups.items():
        _validate_paired_group(group_members, frame_id, repr(group_key))


def _has_population_provenance(members: list[FinalObservation]) -> bool:
    return all(
        item.initial_population is not None
        and item.initial_objectives is not None
        and item.initial_population_group_id is not None
        and item.sampling_configuration_id is not None
        and item.sampling_seed is not None
        for item in members
    )


def _validate_paired_group(
    members: list[FinalObservation], frame_id: str, group_id: str
) -> None:
    if len(members) < 2:
        return
    reference = members[0]
    if reference.initial_population is None or reference.initial_objectives is None:
        raise ValueError(f"frame {frame_id} lacks initial cohort for group {group_id}")
    for item in members:
        if item.initial_population is None or item.initial_objectives is None:
            raise ValueError(
                f"frame {frame_id} lacks initial cohort for group {group_id}"
            )
        if not _same_array(reference.initial_population, item.initial_population):
            raise ValueError(
                f"frame {frame_id} has different initial populations in group "
                f"{group_id}"
            )
        if not _same_array(reference.initial_objectives, item.initial_objectives):
            raise ValueError(
                f"frame {frame_id} has different initial objectives in group {group_id}"
            )


def _same_array(left: NDArray[Any], right: NDArray[Any]) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and left.tobytes() == right.tobytes()
    )
