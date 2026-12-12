"""One shared HV reference per scenario group, inferred from results."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.analysis.pof.hypervolume import compute_hv_reference
from mohh.analysis.pof.io import PofFile
from mohh.analysis.pof.scenarios import _front_points, union_points


def _matching_mode(
    pofs: Sequence[PofFile], references: Sequence[NDArray[np.float64]]
) -> tuple[str, bool] | None:
    """Nadir mode (and filtering) that produced every stored reference.

    Tried over the whole group at once so a degenerate front that matches both
    modes cannot split the group; ``nadir_x1.1`` (the default) wins ties.
    """
    for modo in ("nadir_x1.1", "nadir"):
        for filtered in (True, False):
            points = [_front_points(pof, filtered) for pof in pofs]
            if all(
                np.allclose(ref, compute_hv_reference(point, modo))
                for point, ref in zip(points, references, strict=True)
            ):
                return modo, filtered
    return None


def stored_references(results: Sequence[Any]) -> list[NDArray[np.float64]] | None:
    """HV references recorded in *results*, or None if any result lacks one."""
    references = [
        np.asarray(result.hv_reference, dtype=np.float64)
        for result in results
        if result.hv_reference is not None
    ]
    return references if len(references) == len(results) else None


def all_close(references: Sequence[NDArray[np.float64]]) -> bool:
    """True when every reference equals the first one."""
    first = references[0]
    return all(np.allclose(ref, first) for ref in references[1:])


def require_same_length(pofs: Sequence[PofFile], results: Sequence[Any]) -> None:
    """Reject mismatched POF and result sequences."""
    if len(pofs) != len(results):
        raise ValueError(
            f"pofs ({len(pofs)}) and results ({len(results)}) length mismatch"
        )


def already_shared(results: Sequence[Any]) -> bool:
    """True when every result of the group records the same reference."""
    references = stored_references(results)
    if references is None:
        return False
    return all_close(references)


def shared_hv_reference(
    pofs: Sequence[PofFile], results: Sequence[Any]
) -> tuple[NDArray[np.float64], bool] | None:
    """One HV reference shared by a scenario group, inferred from *results*.

    :func:`evaluate_front` records the reference it used in every result. When
    they all agree, that reference is already shared (a fixed point or an
    already scenario-scoped run) and is returned as is. Otherwise the per-file
    nadir mode is recovered by matching each stored reference against its own
    front and the reference is recomputed over the UNION of the group. Returns
    ``(reference, filtered)`` or ``None`` when the mode cannot be recovered.
    """
    require_same_length(pofs, results)
    references = stored_references(results)
    if references is None:
        return None
    if all_close(references):
        return references[0], True
    matched = _matching_mode(pofs, references)
    if matched is None:
        return None
    modo, filtered = matched
    return compute_hv_reference(union_points(pofs, filtered), modo), filtered


__all__ = [
    "all_close",
    "already_shared",
    "require_same_length",
    "shared_hv_reference",
    "stored_references",
]
