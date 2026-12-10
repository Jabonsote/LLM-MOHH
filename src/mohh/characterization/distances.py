"""Domain distances for semantic characterization of permutations."""

from collections.abc import Sequence


def hamming_distance(first: Sequence[int], second: Sequence[int]) -> int:
    """Count positions with different values, including length mismatch."""
    return sum(left != right for left, right in zip(first, second)) + abs(
        len(first) - len(second)
    )


def kendall_tau_distance(first: Sequence[int], second: Sequence[int]) -> int:
    """Count pair-order disagreements for permutations of the same values."""
    if len(first) != len(second) or set(first) != set(second):
        raise ValueError("Kendall tau requires equal permutations")
    order = {value: index for index, value in enumerate(second)}
    positions = [order[value] for value in first]
    return sum(
        left > right
        for index, left in enumerate(positions)
        for right in positions[index + 1 :]
    )


def adjacency_distance(first: Sequence[int], second: Sequence[int]) -> int:
    """Count directed adjacency relations present in only one permutation."""
    if len(first) != len(second) or set(first) != set(second):
        raise ValueError("adjacency distance requires equal permutations")
    left = set(zip(first, first[1:]))
    right = set(zip(second, second[1:]))
    return len(left ^ right)
