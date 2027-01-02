"""Classic crossover diagnostics against the Chips-n-Salsa definitions.

Each test pins the documented semantics of one operator so a future refactor
cannot silently change the classic it claims to implement. Validity alone is
not enough: the child must also preserve the structure the operator promises
(cycle positions, PMX mapping, circular OX fill, PBX targets, UOBX mask, PPX
precedence).
"""

import numpy as np
import pytest

from mohh.operators.permutation import (
    cycle_child,
    ordered_child,
    pmx_child,
    position_based_pair,
    precedence_preservative_pair,
    uniform_order_based_pair,
)

P1 = np.array([0, 1, 2, 3, 4, 5, 6, 7])
P2 = np.array([1, 2, 0, 5, 6, 7, 4, 3])


def _is_permutation(child: np.ndarray) -> bool:
    return sorted(int(v) for v in child) == list(range(len(child)))


def test_cx_matches_documented_single_cycle_example() -> None:
    # Chips-n-Salsa / Oliver et al. 1987: exchanging only the cycle
    # containing index 3 yields c1=[0,1,2,5,4,7,6,3]. Alternating *every*
    # cycle is a different operator and must not pass this test by accident.
    from mohh.operators.permutation import cycle_pair

    class _Fixed:
        def integers(self, n):
            return 3

    assert cycle_child(P1, P2, _Fixed()).tolist() == [0, 1, 2, 5, 4, 7, 6, 3]
    first, second = cycle_pair(P1, P2, _Fixed())
    assert first.tolist() == [0, 1, 2, 5, 4, 7, 6, 3]
    assert second.tolist() == [1, 2, 0, 3, 6, 5, 4, 7]


def test_cx_preserves_absolute_positions_of_every_element() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = rng.permutation(9), rng.permutation(9)
        child = cycle_child(a, b, rng)
        assert _is_permutation(child)
        for index in range(9):
            assert child[index] in (a[index], b[index])


def test_pmx_keeps_segment_and_resolves_conflicts_by_mapping() -> None:
    child = pmx_child(P1, P2, 2, 5)
    assert _is_permutation(child)
    assert child[2:5].tolist() == P1[2:5].tolist()


def test_pmx_pair_matches_chips_documented_example() -> None:
    # Chips-n-Salsa PartiallyMatchedCrossover: segment [2,4] inclusive.
    # First child keeps the second parent's segment (its convention).
    from mohh.operators.permutation import pmx_pair

    class _Rng:
        values = iter((2, 4))

        def integers(self, n):
            return next(self.values)

    first, second = pmx_pair(P1, P2, _Rng())
    assert first.tolist() == [2, 1, 0, 5, 6, 3, 4, 7]
    assert second.tolist() == [1, 0, 2, 3, 4, 7, 6, 5]


def test_ox_circular_fill_starts_after_segment() -> None:
    class _Rng:
        values = iter((2, 4))

        def integers(self, n):
            return next(self.values)

    child = ordered_child(P1, P2, _Rng())
    assert child[2:5].tolist() == P1[2:5].tolist()
    # Remaining values keep P2 relative order, placed circularly after segment.
    tail = [int(v) for v in P2 if v not in set(P1[2:5].tolist())]
    filled = [int(child[i]) for i in (5, 6, 7, 0, 1)]
    assert filled == tail


def test_ox_pair_matches_chips_documented_example() -> None:
    # Chips-n-Salsa OrderCrossover: one shared segment [2,4] inclusive,
    # circular fill after the segment for both children.
    from mohh.operators.permutation import ordered_pair

    class _Rng:
        values = iter((2, 4))

        def integers(self, n):
            return next(self.values)

    first, second = ordered_pair(P1, P2, _Rng())
    assert first.tolist() == [6, 7, 2, 3, 4, 1, 0, 5]
    assert second.tolist() == [4, 7, 0, 5, 6, 1, 2, 3]


def test_pbx_matches_chips_documented_example() -> None:
    # Chips-n-Salsa PositionBasedCrossover worked example: order
    # [3,5,0,2,1,4], subset {5,1} swapped.
    p1 = np.array([2, 5, 1, 4, 3, 0])
    p2 = np.array([5, 4, 3, 2, 1, 0])

    class _Rng:
        def permutation(self, n):
            return np.array([3, 5, 0, 2, 1, 4])

        def integers(self, low, high=None):
            return 2

        def choice(self, n, size, replace=False):
            return np.array([5, 1])

    first, second = position_based_pair(p1, p2, _Rng())
    assert first.tolist() == [5, 2, 1, 4, 3, 0]
    assert second.tolist() == [4, 5, 3, 2, 1, 0]


def test_uobx_matches_chips_documented_example() -> None:
    # Chips-n-Salsa UniformOrderBasedCrossover: mask {0,3,4,6}, U=0.5.
    p1 = np.array([3, 0, 6, 2, 5, 1, 4, 7])
    p2 = np.array([7, 6, 5, 4, 3, 2, 1, 0])

    class _Rng:
        def random(self, n):
            return np.array([0.1, 0.9, 0.9, 0.1, 0.1, 0.9, 0.1, 0.9])

    first, second = uniform_order_based_pair(p1, p2, _Rng(), probability=0.5)
    assert first.tolist() == [3, 7, 6, 2, 5, 1, 4, 0]
    assert second.tolist() == [7, 0, 6, 4, 3, 2, 1, 5]


def test_ppx_matches_chips_documented_example() -> None:
    # Chips-n-Salsa PrecedencePreservativeCrossover: cross points 3 and 5.
    p1 = np.array([7, 6, 5, 4, 3, 2, 1, 0])
    p2 = np.array([0, 1, 2, 3, 4, 5, 6, 7])

    class _Rng:
        def __init__(self):
            self._seq = [3, 5]

        def integers(self, low, high=None):
            return self._seq.pop(0)

    first, second = precedence_preservative_pair(p1, p2, _Rng())
    assert first.tolist() == [7, 6, 5, 0, 1, 2, 4, 3]
    assert second.tolist() == [0, 1, 2, 7, 6, 5, 3, 4]


@pytest.mark.parametrize(
    "operator",
    [uniform_order_based_pair, position_based_pair, precedence_preservative_pair],
)
def test_classic_pairs_always_return_valid_permutations(operator) -> None:
    rng = np.random.default_rng(7)
    for n in (2, 3, 10, 30):
        for _ in range(60):
            a, b = rng.permutation(n), rng.permutation(n)
            first, second = operator(a, b, rng)
            assert _is_permutation(first)
            assert _is_permutation(second)


def test_uobx_keeps_masked_positions_from_each_parent() -> None:
    rng = np.random.default_rng(3)
    first, second = uniform_order_based_pair(P1, P2, rng, probability=1.0)
    assert first.tolist() == P1.tolist()
    assert second.tolist() == P2.tolist()


def test_prior_sources_are_valid_permutations() -> None:
    from pathlib import Path

    for prior in (
        "prior-cx.py",
        "prior-pmx.py",
        "prior-ox.py",
        "prior-pbx.py",
        "prior-uobx.py",
    ):
        namespace: dict[str, object] = {}
        source = Path(f"configs/validation/llamea-cluster/{prior}").read_text()
        exec(source, namespace)  # noqa: S102 - trusted versioned prior sources
        crossover = namespace["crossover"]
        rng = np.random.default_rng(11)
        for n in (2, 5, 12):
            a, b = rng.permutation(n).tolist(), rng.permutation(n).tolist()
            out = crossover(list(a), list(b), int(rng.integers(0, 100000)))
            children = out if isinstance(out, tuple) else (out, out)
            for child in children:
                assert sorted(child) == list(range(n)), prior
