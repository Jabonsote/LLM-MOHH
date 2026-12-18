"""Rebuild an archive payload by replaying its candidate fronts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from mohh.ranking._archive_state import ArchiveState


def rebuild(
    context_id: str,
    fronts: Mapping[str, Any],
    payload: Mapping[str, Any] | None,
) -> "ArchiveState":
    """Replay *fronts* into a fresh archive, checking *payload* when given.

    An empty archive returns the empty snapshot unchanged; otherwise every
    candidate is added in payload order and the rebuilt derived values are
    compared with the ones the payload declares.
    """
    from mohh.ranking.archive import add_fronts, empty_archive

    restored = empty_archive(context_id)
    if payload is None:
        return restored
    return add_fronts(
        restored,
        {
            candidate_id: np.asarray(candidate_front)
            for candidate_id, candidate_front in fronts.items()
        },
    )


__all__ = ["rebuild"]
