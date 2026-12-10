"""Numeric array validation for MOEA result artifacts."""

from typing import Any

import numpy as np


def valid_arrays(payload: dict[str, Any]) -> bool:
    """Validate the front and solution matrices and their consistency."""
    front = np.asarray(payload["front"], dtype=np.float64)
    solutions = np.asarray(payload["solutions"])
    return bool(
        front.ndim == 2
        and front.shape[0] > 0
        and front.shape[1] > 0
        and solutions.ndim == 2
        and len(solutions) == len(front)
        and np.isfinite(front).all()
        and np.issubdtype(solutions.dtype, np.number)
        and np.isfinite(solutions).all()
    )


def valid_initial_cohort(payload: dict[str, Any]) -> bool:
    """Validate optional paired initial decisions and objectives."""
    if payload["schema_version"] == "moea-result-1":
        return True
    decisions, objectives = payload["initial_population"], payload["initial_objectives"]
    if decisions is None or objectives is None:
        return decisions is None and objectives is None
    decision_array = np.asarray(decisions)
    objective_array = np.asarray(objectives, dtype=np.float64)
    return bool(
        decision_array.ndim == 2
        and decision_array.shape[0] > 0
        and decision_array.shape[1] == np.asarray(payload["solutions"]).shape[1]
        and objective_array.ndim == 2
        and decision_array.shape[0] == objective_array.shape[0]
        and objective_array.shape[1] == np.asarray(payload["front"]).shape[1]
        and np.issubdtype(decision_array.dtype, np.number)
        and np.isfinite(decision_array).all()
        and np.isfinite(objective_array).all()
    )
