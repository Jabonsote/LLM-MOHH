"""Frame-balance checks for final-evaluation observations."""

from mohh.evaluation.final_contracts import FinalObservation


def validate_configuration_coverage(
    frame_id: str, configurations: set[tuple[str, str, str]]
) -> None:
    """Require a complete candidate/evaluator cross with explicit defaults."""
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


def has_paired_schedule(members: list[FinalObservation]) -> bool:
    """Check that each configuration shares one schedule per repetition."""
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
            requires_paired_population(item)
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


def requires_paired_population(item: FinalObservation) -> bool:
    return item.paired_initial_population is True or item.dataset_split == "test"


def validate_initial_population_groups(
    members: list[FinalObservation], instance_id: str, frame_id: str
) -> None:
    """Require provenance and identical cohorts inside each paired group."""
    paired_design = any(requires_paired_population(item) for item in members)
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
        if reference.initial_population_sha256 != item.initial_population_sha256:
            raise ValueError(
                f"frame {frame_id} has different initial populations in group "
                f"{group_id}"
            )
        if reference.initial_objectives_sha256 != item.initial_objectives_sha256:
            raise ValueError(
                f"frame {frame_id} has different initial objectives in group {group_id}"
            )
