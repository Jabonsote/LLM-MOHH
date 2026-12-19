"""Hypervolume scoring of normalized final observations."""

import numpy as np

from mohh.evaluation.final_contracts import FinalObservation, FinalScore
from mohh.indicators import hypervolume
from mohh.indicators.riesz import potential_energy

FINAL_REFERENCE = 1.1


def score_observation(
    item: FinalObservation,
    bounds: tuple[tuple[float, ...], tuple[float, ...]],
) -> FinalScore:
    """Score one observation against its instance normalization bounds."""
    low, high = (np.asarray(values, dtype=np.float64) for values in bounds)
    normalized = (item.front - low) / (high - low)
    value = hypervolume(normalized, np.full(normalized.shape[1], FINAL_REFERENCE))
    # Riesz is evaluated on the PFA as stored; the final benchmark uses raw HV.
    # uses the normalized coordinates and its common reference point.
    riesz = potential_energy(item.front)
    indicator_values = {"HV": value, "Riesz": riesz}
    return FinalScore(
        item.candidate_id,
        item.evaluator_moea_id,
        item.evaluation_configuration_id,
        item.instance_id,
        item.repetition,
        value,
        riesz,
        indicator_values,
    )
