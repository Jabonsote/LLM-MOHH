"""Pure permutation crossover functions and their explicit registry."""

from functools import lru_cache
from typing import Callable

import numpy as np
from numpy.typing import NDArray

Permutation = NDArray[np.int64]
Operator = Callable[[Permutation, Permutation, object], Permutation]
PairOperator = Callable[
    [Permutation, Permutation, object], tuple[Permutation, Permutation]
]


def cycle_child(
    first: Permutation, second: Permutation, rng: object = None
) -> Permutation:
    """Cycle crossover: exchange exactly one random cycle (Oliver et al. 1987).

    A random starting index is drawn from ``rng`` (a NumPy-like generator;
    without one the global ``numpy.random`` is used), its permutation cycle
    is computed, and only those positions are exchanged with the second
    parent. This is the canonical Chips-n-Salsa semantics; alternating
    *every* cycle is a different, more disruptive operator.
    """
    _validate_parents(first, second)
    if rng is None:
        import numpy as _np

        rng = _np.random
    integers = getattr(rng, "integers", None)
    if callable(integers):
        start = int(integers(len(first)))
    else:
        start = int(rng.randint(len(first)))  # type: ignore[attr-defined]
    return _cycle_child_at(first, second, start)


def pmx_child(
    first: Permutation, second: Permutation, left: int, right: int
) -> Permutation:
    _validate_parents(first, second)
    return _pmx_child_unchecked(first, second, left, right)


def _pmx_child_unchecked(
    first: Permutation, second: Permutation, left: int, right: int
) -> Permutation:
    if not 0 <= left <= right <= len(first):
        raise ValueError("PMX cut points must define a valid interval")
    child = np.full(len(first), -1, dtype=np.int64)
    child[left:right] = first[left:right]
    position = [0] * len(second)
    for index, value in enumerate(second):
        position[int(value)] = index
    segment = np.zeros(len(first), dtype=bool)
    segment[first[left:right]] = True
    for index in range(left, right):
        value = int(second[index])
        if segment[value]:
            continue
        target = index
        while left <= target < right:
            target = position[int(first[target])]
        child[target] = value
    for index in range(len(first)):
        if child[index] == -1:
            child[index] = second[index]
    return child


def ordered_child(first: Permutation, second: Permutation, rng: object) -> Permutation:
    """Order crossover with circular fill after the copied segment.

    The segment keeps ``first`` values at their positions; the remaining
    values follow ``second`` relative order and are placed starting just
    after the segment, wrapping around (Chips-n-Salsa ``OrderCrossover``).
    """
    _validate_parents(first, second)
    left, right = _chips_segment(rng, len(first))
    child = np.full(len(first), -1, dtype=np.int64)
    child[left:right] = first[left:right]
    placed = set(int(value) for value in child[left:right])
    remaining = [int(value) for value in second if int(value) not in placed]
    positions = list(range(right, len(first))) + list(range(0, left))
    child[positions] = remaining
    return child


def _cycle(first: Permutation, second: Permutation, rng: object) -> Permutation:
    return cycle_child(first, second, rng)


def _pmx(first: Permutation, second: Permutation, rng: object) -> Permutation:
    """Partially matched crossover: one shared random segment (Chips-n-Salsa).

    A single pair of cut points is drawn; the first child keeps the
    ``second`` segment and resolves conflicts by mapping (Goldberg &
    Lingle 1985 / ``PartiallyMatchedCrossover`` convention).
    """
    left, right = _chips_segment(rng, len(first))
    return pmx_child(second, first, left, right)


def _ox(first: Permutation, second: Permutation, rng: object) -> Permutation:
    return ordered_child(first, second, rng)


def cycle_pair(
    first: Permutation, second: Permutation, rng: object
) -> tuple[Permutation, Permutation]:
    """Exchange one shared random cycle between both parents (Chips CX)."""
    _validate_parents(first, second)
    if rng is None:
        import numpy as _np

        rng = _np.random
    integers = getattr(rng, "integers", None)
    start = (
        int(integers(len(first)))
        if callable(integers)
        else int(rng.randint(len(first)))  # type: ignore[attr-defined]
    )
    child_first, child_second = first.copy(), second.copy()
    position = [0] * len(first)
    for index, value in enumerate(first):
        position[int(value)] = index
    index = start
    seen = bytearray(len(first))
    while not seen[index]:
        seen[index] = 1
        child_first[index], child_second[index] = second[index], first[index]
        index = position[int(second[index])]
    return child_first, child_second


def _cycle_child_at(first: Permutation, second: Permutation, start: int) -> Permutation:
    child = first.copy()
    for index in _cycle_indices(first, second, start):
        child[index] = second[index]
    return child


def _cycle_indices(
    first: Permutation, second: Permutation, start: int
) -> tuple[int, ...]:
    """Return the one CX cycle shared by both children."""
    position = [0] * len(first)
    for index, value in enumerate(first):
        position[int(value)] = index
    index = start
    seen = bytearray(len(first))
    cycle: list[int] = []
    while not seen[index]:
        seen[index] = 1
        cycle.append(index)
        index = position[int(second[index])]
    return tuple(cycle)


def ordered_pair(
    first: Permutation, second: Permutation, rng: object
) -> tuple[Permutation, Permutation]:
    """Order crossover with one shared segment (Chips-n-Salsa convention).

    Both children copy the same cut points; c1 keeps ``first`` absolute
    positions and c2 keeps ``second`` ones, with circular fill from the
    other parent.
    """
    _validate_parents(first, second)
    left, right = _chips_segment(rng, len(first))
    return (
        _ordered_child_at(first, second, left, right),
        _ordered_child_at(second, first, left, right),
    )


def _ordered_child_at(
    first: Permutation, second: Permutation, left: int, right: int
) -> Permutation:
    child = np.full(len(first), -1, dtype=np.int64)
    child[left:right] = first[left:right]
    placed = np.zeros(len(first), dtype=bool)
    placed[child[left:right]] = True
    remaining = second[~placed[second]]
    positions = list(range(right, len(first))) + list(range(0, left))
    child[positions] = remaining
    return child


def uniform_order_based_pair(
    first: Permutation, second: Permutation, rng: object, probability: float = 0.5
) -> tuple[Permutation, Permutation]:
    """Uniform order-based crossover (UOBX, Syswerda 1991)."""
    _validate_parents(first, second)
    n = len(first)
    mask = rng.random(n) < probability  # type: ignore[attr-defined]
    first_child, second_child = first.copy(), second.copy()
    if not mask.all():
        kept_first = np.zeros(n, dtype=bool)
        kept_second = np.zeros(n, dtype=bool)
        kept_first[first[mask]] = True
        kept_second[second[mask]] = True
        order_first = first[~kept_second[first]]
        order_second = second[~kept_first[second]]
        first_slots = np.flatnonzero(~mask)
        first_child[first_slots] = order_second
        second_child[first_slots] = order_first
    return first_child, second_child


def position_based_pair(
    first: Permutation, second: Permutation, rng: object
) -> tuple[Permutation, Permutation]:
    """Position-based crossover (PBX, Barecke and Detyniecki 2007)."""
    _validate_parents(first, second)
    n = len(first)
    targets_first = np.empty(n, dtype=np.int64)
    targets_second = np.empty(n, dtype=np.int64)
    positions = np.arange(n)
    targets_first[first] = positions
    targets_second[second] = positions
    order = rng.permutation(n)  # type: ignore[attr-defined]
    selected = np.flatnonzero(rng.random(n) < 0.5)  # type: ignore[attr-defined]
    for element in selected:
        element = int(element)
        targets_first[element], targets_second[element] = (
            targets_second[element],
            targets_first[element],
        )
    child_first = _position_based_child(first, order, targets_first, targets_second)
    child_second = _position_based_child(second, order, targets_second, targets_first)
    return child_first, child_second


def _position_based_child(
    parent: Permutation,
    order: NDArray[np.int64],
    targets: NDArray[np.int64],
    alternates: NDArray[np.int64],
) -> Permutation:
    n = len(parent)
    child = -np.ones(n, dtype=np.int64)
    unused: list[tuple[int, int]] = []
    for element in order:
        element = int(element)
        index = int(targets[element])
        if child[index] < 0:
            child[index] = element
        else:
            unused.append((element, int(alternates[element])))
    remaining: list[tuple[int, int]] = []
    for element, index in unused:
        if child[index] < 0:
            child[index] = element
        else:
            remaining.append((element, index))
    open_slot = 0
    for element, _ in remaining:
        while child[open_slot] >= 0:
            open_slot += 1
        child[open_slot] = element
    return child


def precedence_preservative_pair(
    first: Permutation, second: Permutation, rng: object
) -> tuple[Permutation, Permutation]:
    """Two-point precedence preservative crossover (PPX, Bierwirth et al. 1996)."""
    _validate_parents(first, second)
    i = int(rng.integers(0, len(first)))  # type: ignore[attr-defined]
    j = int(rng.integers(0, len(first)))  # type: ignore[attr-defined]
    first_child = first.copy()
    second_child = second.copy()
    _precedence_preservative(first, second, first_child, second_child, i, j)
    return first_child, second_child


def _precedence_preservative(
    first: Permutation,
    second: Permutation,
    first_child: Permutation,
    second_child: Permutation,
    i: int,
    j: int,
) -> None:
    n = len(first)
    old_first, old_second = first.copy(), second.copy()
    used_first = np.zeros(n, dtype=bool)
    used_second = np.zeros(n, dtype=bool)
    other_count = abs(i - j) + 1
    prefix = min(i, j)
    k = 0
    while k < prefix:
        used_first[first_child[k]] = True
        used_second[second_child[k]] = True
        k += 1
    x = prefix
    first_cursor = second_cursor = 0
    while other_count > 0:
        while used_first[old_second[first_cursor]]:
            first_cursor += 1
        while used_second[old_first[second_cursor]]:
            second_cursor += 1
        first_child[k] = old_second[first_cursor]
        used_first[first_child[k]] = True
        second_child[k] = old_first[second_cursor]
        used_second[second_child[k]] = True
        k += 1
        first_cursor += 1
        second_cursor += 1
        other_count -= 1
    first_cursor = second_cursor = x
    while k < n:
        while used_first[old_first[first_cursor]]:
            first_cursor += 1
        while used_second[old_second[second_cursor]]:
            second_cursor += 1
        first_child[k] = old_first[first_cursor]
        used_first[first_child[k]] = True
        second_child[k] = old_second[second_cursor]
        used_second[second_child[k]] = True
        first_cursor += 1
        second_cursor += 1
        k += 1


def first_child(operator: PairOperator) -> Operator:
    """Adapt a pair operator to grammars that consume a single child."""

    def single(first: Permutation, second: Permutation, rng: object) -> Permutation:
        return operator(first, second, rng)[0]

    return single


def pmx_pair(
    first: Permutation, second: Permutation, rng: object
) -> tuple[Permutation, Permutation]:
    """Exchange one shared random segment between both parents (Chips PMX)."""
    _validate_parents(first, second)
    left, right = _chips_segment(rng, len(first))
    return _pmx_child_unchecked(second, first, left, right), _pmx_child_unchecked(
        first, second, left, right
    )


def _chips_segment(rng: object, size: int) -> tuple[int, int]:
    """Draw Chips-n-Salsa's inclusive random segment as a half-open interval."""
    integers = getattr(rng, "integers", None)
    if callable(integers):
        first = int(integers(size))
        second = int(integers(size))
    else:
        randint = getattr(rng, "randint", None)
        if callable(randint):
            first = int(randint(size))
            second = int(randint(size))
        else:
            choice = getattr(rng, "choice")
            first = int(choice(size))
            second = int(choice(size))
    if first <= second:
        return first, second + 1
    return second, first + 1


def _validate_parents(first: Permutation, second: Permutation) -> None:
    if (
        first.dtype.kind not in "iu"
        or second.dtype.kind not in "iu"
        or first.ndim != 1
        or second.ndim != 1
        or len(first) != len(second)
        or not len(first)
    ):
        raise ValueError("parents must be nonempty one-dimensional permutations")
    expected = _expected_domain(len(first))
    if not np.array_equal(np.sort(first), expected) or not np.array_equal(
        np.sort(second), expected
    ):
        raise ValueError("parents must be permutations of consecutive integers")


@lru_cache(maxsize=32)
def _expected_domain(size: int) -> NDArray[np.int64]:
    """Reuse dense permutation domains across repeated operator calls."""
    return np.arange(size, dtype=np.int64)
