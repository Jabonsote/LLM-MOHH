"""Identity and pairing checks for final-evaluation observations."""

from mohh.evaluation._final_frame_validation import (
    has_paired_schedule,
    validate_configuration_coverage,
    validate_initial_population_groups,
)
from mohh.evaluation._final_identity_validation import (
    validate_observation_identities,
    validate_shared_context,
)
from mohh.evaluation.final_contracts import FinalObservation


def validate_observations(observations: tuple[FinalObservation, ...]) -> None:
    """Reject empty, inconsistent or ambiguously identified cohorts."""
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
    validate_observation_identities(observations)
    validate_shared_context(observations)


def validate_frame_balance(
    frame_id: str, observations: tuple[FinalObservation, ...]
) -> None:
    """Require complete, paired repetition cells for every frame instance."""
    configurations = {
        (item.candidate_id, item.evaluator_moea_id, item.evaluation_configuration_id)
        for item in observations
    }
    validate_configuration_coverage(frame_id, configurations)
    repetitions = {item.repetition for item in observations}
    expected_runs = len(configurations) * len(repetitions)
    instances: dict[str, list[FinalObservation]] = {}
    for item in observations:
        instances.setdefault(item.instance_id, []).append(item)
    for instance_id, members in sorted(instances.items()):
        # Rows are unique and drawn from the frame-wide configuration and repetition
        # sets, so the expected count guarantees every cell is present.
        if len(members) != expected_runs or not has_paired_schedule(members):
            raise ValueError(
                f"frame {frame_id} has incomplete or unpaired repetitions for "
                f"{instance_id}"
            )
        validate_initial_population_groups(members, instance_id, frame_id)
