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
    methods: dict[str, str] = {}
    configurations: dict[tuple[str, str], tuple[object, ...]] = {}
    for item in observations:
        if methods.setdefault(item.candidate_id, item.method) != item.method:
            raise ValueError("candidate identity cannot refer to multiple methods")
        key = (item.candidate_id, item.evaluation_configuration_id)
        identity = _configuration_identity(item)
        if configurations.setdefault(key, identity) != identity:
            raise ValueError(
                "evaluation configuration identity refers to different settings"
            )
    _validate_shared_context(observations)


def _configuration_identity(item: FinalObservation) -> tuple[object, ...]:
    return (
        item.generator_moea_id,
        item.generator_model_id,
        item.operator_artifact_id,
        item.representative,
        item.mutation_id,
        item.crossover_probability,
        item.mutation_probability,
        item.sampling_configuration_id,
        item.sampling_seed,
    )


def validate_frame_balance(
    frame_id: str, observations: tuple[FinalObservation, ...]
) -> None:
    candidates = sorted({item.candidate_id for item in observations})
    instances = sorted({item.instance_id for item in observations})
    for instance_id in instances:
        configurations = {
            (item.evaluator_moea_id, item.evaluation_configuration_id)
            for item in observations
            if item.instance_id == instance_id
        }
        schedules = []
        for candidate in candidates:
            for evaluator, configuration in sorted(configurations):
                schedule = {
                    item.repetition: (
                        item.seed,
                        item.requested_generations,
                        item.population_size,
                        item.sampling_configuration_id,
                        item.sampling_seed,
                    )
                    for item in observations
                    if item.candidate_id == candidate
                    and item.instance_id == instance_id
                    and item.evaluator_moea_id == evaluator
                    and item.evaluation_configuration_id == configuration
                }
                schedules.append(schedule)
        if any(schedule != schedules[0] for schedule in schedules[1:]):
            raise ValueError(
                f"frame {frame_id} has incomplete or unpaired repetitions for "
                f"{instance_id}"
            )
        _validate_initial_population_groups(observations, instance_id, frame_id)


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
    observations: tuple[FinalObservation, ...], instance_id: str, frame_id: str
) -> None:
    members = [item for item in observations if item.instance_id == instance_id]
    strict_test_pairing = any(item.dataset_split == "test" for item in members)
    if strict_test_pairing and not _has_test_population_provenance(members):
        raise ValueError(
            f"frame {frame_id} lacks test initial-population provenance for "
            f"{instance_id}"
        )
    paired_members = (
        members
        if strict_test_pairing
        else [item for item in members if item.initial_population_group_id]
    )
    groups: dict[tuple[int, str | None, int | None, int], list[FinalObservation]] = {}
    for item in paired_members:
        key = (
            item.repetition,
            item.sampling_configuration_id,
            item.sampling_seed,
            item.population_size,
        )
        groups.setdefault(key, []).append(item)
    for group_key, group_members in groups.items():
        _validate_paired_group(group_members, frame_id, repr(group_key))


def _has_test_population_provenance(members: list[FinalObservation]) -> bool:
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
    for item in members:
        if item.initial_population is None or item.initial_objectives is None:
            raise ValueError(
                f"frame {frame_id} lacks initial cohort for group {group_id}"
            )
        if reference.initial_population is None or reference.initial_objectives is None:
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
