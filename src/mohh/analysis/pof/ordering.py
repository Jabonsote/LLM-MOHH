"""Semantic ordering of final-evaluation .pof artifact names.

Final POF names follow ``<frame>-<budget_id>-<instance>`` junctions under
``budgets/<budget_id>/<raw|norm>/<instance>/`` paths, with an optional
``-median-<candidate>-<moea>-<repetition>`` segment and ``_norm`` suffix.
Lexicographic path order mixes budgets, frames, medians and candidates, so
tables are ordered by the parsed fields instead. Legacy 12-hex budget hashes
remain parseable for older artifacts.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

_PATTERN = re.compile(
    r"(?P<frame>[^-]+)-(?P<budget>.+?)-(?P<instance>.+?)"
    r"(?:-median-(?P<candidate>[^-]+)-(?P<moea>[^-]+)-(?P<rep>\d+))?"
    r"(?P<norm>_norm)?\.pof$"
)
_BUDGET_HASHES: dict[str, int] = {}
_BUDGET_EVALUATIONS: dict[str, int] = {}


def register_budget(budget_id: str, evaluations: int) -> None:
    """Record the evaluation count behind a budget id for ordering."""
    digest = hashlib.sha256(budget_id.encode()).hexdigest()[:12]
    clean = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in budget_id)
    _BUDGET_HASHES[digest] = evaluations
    _BUDGET_EVALUATIONS[clean] = evaluations


def register_budgets(budgets: dict[str, int]) -> None:
    """Register every declared ``budget_id -> evaluations`` pair."""
    for budget_id, evaluations in budgets.items():
        register_budget(budget_id, evaluations)


@dataclass(frozen=True, order=True)
class PofOrderKey:
    """Comparable fields parsed from one POF artifact name."""

    frame: str
    budget: int
    instance: str
    kind: int
    candidate: str
    moea: str
    repetition: int
    normalized: int
    path: str

    @property
    def frame_id(self) -> str:
        return self.frame


_TAIL = re.compile(
    r"(?:-median-(?P<candidate>[^-]+)-(?P<moea>[^-]+)-(?P<rep>\d+))?"
    r"(?P<norm>_norm)?\.pof$"
)


def _registered_budget(name: str, frame: str) -> tuple[str, str] | None:
    """Longest registered budget id after *frame*, with the remaining name.

    Budget ids may contain hyphens (``nominal-evaluations-52500``), so the
    non-greedy pattern alone would split them at the first one. Once a budget
    is registered, the longest id the name starts with after the frame wins.
    """
    rest = name[len(frame) + 1 :] if name.startswith(f"{frame}-") else None
    if rest is None:
        return None
    matches = [
        budget for budget in _BUDGET_EVALUATIONS if rest.startswith(f"{budget}-")
    ]
    if not matches:
        return None
    budget = max(matches, key=len)
    return budget, rest[len(budget) + 1 :]


def pof_order_key(path: Path) -> PofOrderKey:
    """Return the semantic sort key of a POF path (unknown names sort last)."""
    match = _PATTERN.search(path.name)
    if match is None:
        return PofOrderKey("~", 0, path.name, 9, "", "", 0, 0, str(path))
    fields = match.groupdict()
    median = fields["candidate"] is not None
    budget_token = fields["budget"]
    instance = fields["instance"]
    registered = _registered_budget(path.name, fields["frame"])
    if registered is not None:
        budget_token, rest = registered
        tail = _TAIL.search(rest)
        instance = rest[: tail.start()] if tail is not None else rest
    evaluations = _BUDGET_EVALUATIONS.get(budget_token)
    if evaluations is None:
        evaluations = _BUDGET_HASHES.get(budget_token, 0)
    return PofOrderKey(
        frame=fields["frame"],
        budget=evaluations,
        instance=instance,
        kind=1 if median else 0,
        candidate=fields["candidate"] or "",
        moea=fields["moea"] or "",
        repetition=int(fields["rep"] or 0),
        normalized=1 if fields["norm"] else 0,
        path=str(path),
    )


def sort_pofs(paths: list[Path]) -> list[Path]:
    """Sort POF paths by frame, budget, instance, kind, candidate and repetition."""
    return sorted(paths, key=pof_order_key)


def group_by_frame(paths: list[Path]) -> dict[str, list[Path]]:
    """Group ordered POF paths by their final-evaluation frame."""
    groups: dict[str, list[Path]] = {}
    for path in sort_pofs(paths):
        groups.setdefault(pof_order_key(path).frame_id, []).append(path)
    return groups
