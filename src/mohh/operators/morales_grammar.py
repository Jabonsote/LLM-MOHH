"""Trusted primitives for Morales' hierarchical permutation grammar.

The reference grammar (``naturals.bnf``) maps genomes to Python expressions
such as ``order_based(fill_first_occurring,preserve_segments,x,map_list(y,x))``
and evaluates them with the parents bound to ``x`` and ``y``. This module
provides the same functions as trusted primitives and a restricted expression
interpreter, so the grammar works without ``eval``.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

Permutation = NDArray[np.int64]
ExpressionOperator = Callable[
    [Permutation, Permutation, object], tuple[Permutation, Permutation]
]

_TOKEN = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|[(),])")


def _as_permutation(value: object) -> Permutation:
    if isinstance(value, tuple):
        value = value[0]
    array = np.asarray(value, dtype=np.int64)
    if array.ndim != 1 or not len(array):
        raise ValueError("Morales primitives require one-dimensional permutations")
    return array


def alternate_elements(
    first: Permutation, second: Permutation
) -> tuple[Permutation, Permutation]:
    """Alternate both parents per index and keep the first occurrence of each value."""
    x, y = _as_permutation(first), _as_permutation(second)
    new_x: list[int] = []
    new_y: list[int] = []
    for i in range(len(x)):
        if np.random.rand() < 0.5:
            new_x.extend([int(x[i]), int(y[i])])
            new_y.extend([int(y[i]), int(x[i])])
        else:
            new_x.extend([int(y[i]), int(x[i])])
            new_y.extend([int(x[i]), int(y[i])])
    return _unique_in_order(new_x), _unique_in_order(new_y)


def map_list(
    first: Permutation, second: Permutation
) -> tuple[Permutation, Permutation]:
    """Index both parents with each other, as the reference ``map_list``."""
    x, y = _as_permutation(first), _as_permutation(second)
    if not np.all((y >= 0) & (y < len(x))) or not np.all((x >= 0) & (x < len(y))):
        raise ValueError("map_list requires values to be valid indices")
    return x[y], y[x]


def move_right(first: Permutation) -> tuple[Permutation]:
    """Rotate a permutation one position to the right."""
    x = _as_permutation(first)
    return (np.concatenate(([x[-1]], x[:-1])).astype(np.int64),)


def reverse(first: Permutation) -> tuple[Permutation]:
    """Reverse a permutation."""
    return (_as_permutation(first)[::-1].copy(),)


def preserve_elements(first: Permutation) -> Permutation:
    """Keep a random subset of positions and mark the rest with -1."""
    x = _as_permutation(first)
    k = int(np.random.randint(1, len(x)))
    selected = np.random.choice(len(x), size=k, replace=False)
    result = -np.ones_like(x)
    result[selected] = x[selected]
    return result


def preserve_segments(first: Permutation) -> Permutation:
    """Keep one random segment and mark the rest with -1."""
    x = _as_permutation(first)
    i, j = 0, len(x) - 1
    while (i == 0 and j == len(x) - 1) or i == j:
        selected = np.sort(np.random.choice(len(x), size=2, replace=False))
        i, j = int(selected[0]), int(selected[1]) - 1
    result = -np.ones_like(x)
    result[i:j] = x[i:j]
    return result


def fill_first_occurring(preserved: Permutation, filler: Permutation) -> Permutation:
    """Fill -1 slots with the first not-yet-used values of the filler."""
    result = _as_permutation(preserved).copy()
    values = _as_permutation(filler)
    existing = set(int(value) for value in result[result != -1])
    index = 0
    for position in range(len(result)):
        while result[position] == -1 and index < len(values):
            candidate = int(values[index])
            if candidate not in existing:
                result[position] = candidate
                existing.add(candidate)
            index += 1
    return result


def order_based(
    fill: Callable[..., Permutation],
    preserve: Callable[..., Permutation],
    first: Permutation,
    second: Permutation,
) -> tuple[Permutation, Permutation]:
    """Preserve part of each parent and fill it from the other, as in reference."""
    x, y = _as_permutation(first), _as_permutation(second)
    return fill(preserve(x), y), fill(preserve(y), x)


def morales_expression_operator(expression: str) -> ExpressionOperator:
    """Compile a Morales phenotype expression into a pair crossover operator."""
    tree = _parse(expression)

    def operator(
        first: Permutation, second: Permutation, _rng: object
    ) -> tuple[Permutation, Permutation]:
        x, y = _as_permutation(first), _as_permutation(second)
        child = _evaluate(tree, {"x": x, "y": y})
        if isinstance(child, tuple) and len(child) == 2:
            return _as_permutation(child[0]), _as_permutation(child[1])
        value = _as_permutation(child)
        return value, value[::-1].copy()

    return operator


_FUNCTIONS: dict[str, Callable[..., object]] = {
    "map_list": map_list,
    "alternate_elements": alternate_elements,
    "move_right": move_right,
    "reverse": reverse,
    "preserve_elements": preserve_elements,
    "preserve_segments": preserve_segments,
    "fill_first_occurring": fill_first_occurring,
    "order_based": order_based,
}

Tree = tuple[str, tuple["Tree", ...]]


def _parse(expression: str) -> Tree:
    tokens = []
    position = 0
    while position < len(expression):
        match = _TOKEN.match(expression, position)
        if match is None:
            raise ValueError(
                f"invalid Morales expression near {expression[position:]!r}"
            )
        tokens.append(match.group(1))
        position = match.end()
    tree, end = _parse_term(tokens, 0)
    if end != len(tokens):
        raise ValueError("Morales expression has trailing tokens")
    return tree


def _parse_term(tokens: list[str], index: int) -> tuple[Tree, int]:
    if index >= len(tokens):
        raise ValueError("Morales expression ended unexpectedly")
    name = tokens[index]
    if name not in _FUNCTIONS and name not in {"x", "y"}:
        raise ValueError(f"unknown Morales symbol: {name}")
    if name in {"x", "y"} or index + 1 >= len(tokens) or tokens[index + 1] != "(":
        return (name, ()), index + 1
    arguments: list[Tree] = []
    cursor = index + 2
    while True:
        argument, cursor = _parse_term(tokens, cursor)
        arguments.append(argument)
        if cursor >= len(tokens):
            raise ValueError("unclosed Morales function call")
        if tokens[cursor] == ")":
            return (name, tuple(arguments)), cursor + 1
        if tokens[cursor] != ",":
            raise ValueError("Morales arguments must be separated by commas")
        cursor += 1


def _evaluate(tree: Tree, variables: dict[str, Permutation]) -> object:
    name, children = tree
    if name in variables:
        return variables[name]
    function = _FUNCTIONS[name]
    if not children:
        return function
    values = [_evaluate(child, variables) for child in children]
    return function(*values)


def _unique_in_order(values: list[int]) -> Permutation:
    seen: set[int] = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return np.asarray(result, dtype=np.int64)
