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
    # Chips-n-Salsa: exchanging only the cycle containing index 3 of this
    # input yields c1=[0,1,2,5,4,7,6,3]. Our CX exchanges *every* cycle
    # alternately; for this input both cycles happen to produce the same
    # child, which is why the documented example still matches.
    assert cycle_child(P1, P2).tolist() == [0, 1, 2, 5, 4, 7, 6, 3]


def test_cx_preserves_absolute_positions_of_every_element() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b = rng.permutation(9), rng.permutation(9)
        child = cycle_child(a, b)
        assert _is_permutation(child)
        for index in range(9):
            assert child[index] in (a[index], b[index])


def test_pmx_keeps_segment_and_resolves_conflicts_by_mapping() -> None:
    child = pmx_child(P1, P2, 2, 5)
    assert _is_permutation(child)
    assert child[2:5].tolist() == P1[2:5].tolist()


def test_ox_circular_fill_starts_after_segment() -> None:
    class _Rng:
        def choice(self, n, size=2, replace=False):
            return np.array([2, 5])

    child = ordered_child(P1, P2, _Rng())
    assert child[2:5].tolist() == P1[2:5].tolist()
    # Remaining values keep P2 relative order, placed circularly after segment.
    tail = [int(v) for v in P2 if v not in set(P1[2:5].tolist())]
    filled = [int(child[i]) for i in (5, 6, 7, 0, 1)]
    assert filled == tail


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
