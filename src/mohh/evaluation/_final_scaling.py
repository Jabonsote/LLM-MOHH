"""Reference fronts and normalization bounds for final comparison frames."""

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.final_contracts import FinalObservation
from mohh.evaluation.final_fronts import reference_hv_frame

Bounds = dict[str, tuple[tuple[float, ...], tuple[float, ...]]]
Fronts = dict[str, NDArray[np.float64]]


def instance_scales(
    frame_id: str, observations: tuple[FinalObservation, ...]
) -> tuple[Bounds, Fronts, dict[str, str]]:
    """Compute per-instance reference bounds, fronts and degeneracy diagnostics."""
    bounds: Bounds = {}
    fronts: Fronts = {}
    diagnostics: dict[str, str] = {}
    instance_ids = sorted({item.instance_id for item in observations})
    for instance_id in instance_ids:
        points = np.vstack(
            [item.front for item in observations if item.instance_id == instance_id]
        )
        frame = reference_hv_frame(points)
        low, high = frame.min(axis=0), frame.max(axis=0)
        zero_width = np.flatnonzero(high == low).tolist()
        if zero_width:
            diagnostics[instance_id] = (
                f"invalid_zero_width_scale: objective_indices={zero_width}"
            )
            continue
        bounds[instance_id] = (tuple(low.tolist()), tuple(high.tolist()))
        frame.setflags(write=False)
        fronts[instance_id] = frame
    return bounds, fronts, diagnostics


def normalize_fronts(bounds: Bounds, fronts: Fronts) -> Fronts:
    """Scale each consolidated front into the unit box defined by its bounds."""
    normalized: Fronts = {}
    for instance_id, front in fronts.items():
        low, high = (np.asarray(values) for values in bounds[instance_id])
        values = (front - low) / (high - low)
        values.setflags(write=False)
        normalized[instance_id] = values
    return normalized
