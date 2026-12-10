"""Primitivas de permutación — port 1:1 de JavaPermutationTools.

Fuente (Java, GPL-3.0, sólo como especificación del algoritmo; esta
implementación Python es original y no copia código Java):

    JavaPermutationTools, `org.cicirello.permutations.Permutation`
    https://github.com/cicirello/JavaPermutationTools
    Vincent A. Cicirello, "JavaPermutationTools: A Java library for computation
    on permutations and sequences", 2002-2024.

Cada función replica exactamente la semántica del método homónimo de Java,
incluidos los casos límite (`i == j` no hace nada, `i > j` se intercambia, etc.).
Todas trabajan **in-place** sobre un array numpy de enteros y devuelven el
mismo array, para poder componerse (`swap_blocks` llama a `remove_and_insert`).

Contrato: el array es una permutación válida de `range(n)`; los índices son
0-based e **inclusivos** en los extremos cuando el método Java lo es
(`reverse(i, j)` invierte `i..j`; `remove_andInsert(i, j)` mueve el elemento de
la posición `i` a la posición `j`).
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "swap",
    "reverse",
    "remove_and_insert",
    "remove_and_insert_block",
    "cycle",
    "scramble_range",
    "scramble_indexes",
    "swap_blocks",
    "rotate",
    "get_inverse",
]


def swap(perm, i, j):
    """Intercambia las posiciones `i` y `j`. (`Permutation.swap`)"""
    perm[i], perm[j] = perm[j], perm[i]
    return perm


def reverse(perm, i, j):
    """Invierte el orden del tramo `i..j` (ambos incluidos).

    Si `i > j` primero los intercambia. Tramo de longitud 1 = identidad.
    (`Permutation.reverse(int, int)`)
    """
    if i > j:
        i, j = j, i
    if i < j:
        perm[i : j + 1] = perm[i : j + 1][::-1]
    return perm


def remove_and_insert(perm, i, j):
    """Quita el elemento de la posición `i` y lo reinserta en la posición `j`.

    El resto se desplaza para conservar el orden relativo. Si `i == j` no hace
    nada. (`Permutation.removeAndInsert(int, int)`)
    """
    if i == j:
        return perm
    elem = perm[i]
    if i < j:
        perm[i:j] = perm[i + 1 : j + 1]
        perm[j] = elem
    else:
        perm[j + 1 : i + 1] = perm[j:i]
        perm[j] = elem
    return perm


def remove_and_insert_block(perm, i, size, j):
    """Quita el bloque de `size` elementos desde `i` y lo reinserta en `j`.

    Réplica de `Permutation.removeAndInsert(int i, int size, int j)`, incluidas
    las ramas `size <= 0`, `i == j` y `size == 1`. (`j` es la posición final del
    bloque ya movido.)
    """
    if size <= 0 or i == j:
        return perm
    if size == 1:
        return remove_and_insert(perm, i, j)
    block = perm[i : i + size].copy()
    if i > j:
        middle = perm[j:i].copy()
        perm[j : j + size] = block
        perm[j + size : j + size + len(middle)] = middle
    else:
        middle = perm[i + size : j + 1].copy()
        perm[i : i + len(middle)] = middle
        perm[j : j + size] = block
    return perm


def cycle(perm, indexes):
    """Cicla `k` posiciones: el valor de `indexes[i-1]` pasa a `indexes[i]`.

    Con 2 índices equivale a `swap`; con menos de 2 no hace nada
    (`Permutation.cycle(int[])`).
    """
    indexes = list(indexes)
    if len(indexes) > 1:
        first = perm[indexes[0]]
        for i in range(1, len(indexes)):
            perm[indexes[i - 1]] = perm[indexes[i]]
        perm[indexes[-1]] = first
    return perm


def scramble_range(perm, i, j, rng):
    """Baraja el tramo `i..j` con un Fisher-Yates parcial.

    Garantiza cambio si `i != j` (`Permutation.scramble(int, int, RandomGenerator)`).
    """
    if i == j:
        return perm
    if i > j:
        i, j = j, i
    changed = False
    for k in range(j, i + 1, -1):
        ell = i + int(rng.integers(k - i + 1))
        if ell != k:
            perm[ell], perm[k] = perm[k], perm[ell]
            changed = True
    if not changed or rng.random() < 0.5:
        swap(perm, i, i + 1)
    return perm


def scramble_indexes(perm, indexes, rng):
    """Baraja un conjunto **no contiguo** de posiciones (`scramble(int[])`).

    Garantiza cambio si hay 2 o más índices distintos.
    """
    indexes = list(indexes)
    if len(indexes) > 1:
        changed = False
        j = len(indexes)
        while j > 2:
            i = int(rng.integers(j))
            j -= 1
            if i != j:
                perm[indexes[i]], perm[indexes[j]] = perm[indexes[j]], perm[indexes[i]]
                changed = True
        if not changed or rng.random() < 0.5:
            swap(perm, indexes[0], indexes[1])
    return perm


def swap_blocks(perm, a, b, i, j):
    """Intercambia dos bloques disjuntos `a..b` e `i..j` (`0 <= a <= b < i <= j`).

    Réplica de `Permutation.swapBlocks`, con sus tres casos: bloques de un solo
    elemento, bloques adyacentes y caso general.
    """
    if a == b and i == j:
        swap(perm, a, i)
    elif b + 1 == i:
        remove_and_insert_block(perm, i, j - i + 1, a)
    else:
        tail = perm[i : j + 1].copy()
        middle = perm[b + 1 : i].copy()
        first = perm[a : b + 1].copy()
        rest = perm[j + 1 :].copy()
        perm[a:] = np.concatenate([tail, middle, first, rest])
    return perm


def rotate(perm, num_positions):
    """Rotación circular a la izquierda de `num_positions` (`Permutation.rotate`).

    amounts fuera de rango se reducen con `floorMod`, igual que en Java.
    """
    n = len(perm)
    r = num_positions % n
    if r > 0:
        perm[:] = np.concatenate([perm[r:], perm[:r]])
    return perm


def get_inverse(perm):
    """Permutación inversa (`Permutation.getInverse`): `inv[valor] = posición`."""
    inv = np.empty(len(perm), dtype=int)
    inv[np.asarray(perm, dtype=int)] = np.arange(len(perm))
    return inv