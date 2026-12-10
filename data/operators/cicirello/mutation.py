"""Mutaciones de permutación — port de Chips-n-Salsa.

Fuente (Java, GPL-3.0, usada como especificación del algoritmo):

    Chips-n-Salsa, paquete `org.cicirello.search.operators.permutations`
    https://github.com/cicirello/Chips-n-Salsa/tree/master/src/main/java/org/cicirello/search/operators/permutations
    Vincent A. Cicirello, "Chips-n-Salsa: A Java library of parallel
    self-adaptive local search algorithms", 2002-2024.

Esta implementación Python es original: reproduce la semántica y la
distribución de cada operador, no el código.

Todas las funciones usan la firma `mut(perm, rng, ...) -> perm`, trabajan
**in-place** sobre el array numpy y devuelven el mismo array. `rng` es un
`numpy.random.Generator` (o `np.random` módulo). Garantía común: la permutación
sigue siendo válida (se conservan todos los elementos).

Índice de operadores
--------------------
======================  ==========================================  =========
operador                clase Java                                 params
======================  ==========================================  =========
`swap_mutation`         SwapMutation                                -
`adjacent_swap`         AdjacentSwapMutation                        -
`insertion`             InsertionMutation                           -
`reversal`              ReversalMutation                            -
`rotation`              RotationMutation                            -
`scramble`              ScrambleMutation                            -
`uniform_scramble`      UniformScrambleMutation                      `u`
`cycle`                 CycleMutation                               `kmax`
`cycle_alpha`           CycleAlphaMutation                          `alpha`
`block_move`            BlockMoveMutation                           -
`block_interchange`     BlockInterchangeMutation                    -
`two_change`            TwoChangeMutation (2-opt)                   -
`three_opt`             ThreeOptMutation (3-opt)                    -
`window_swap`           WindowLimitedSwapMutation                   `window`
`window_insertion`      WindowLimitedInsertionMutation              `window`
`window_reversal`       WindowLimitedReversalMutation               `window`
`window_scramble`       WindowLimitedScrambleMutation               `window`
`window_block_move`     WindowLimitedBlockMoveMutation              `window`
======================  ==========================================  =========
"""
from __future__ import annotations

import numpy as np

from instances.operators.cicirello import primitives as pr
from instances.operators.cicirello.rng import (
    next_int,
    next_int_pair,
    next_int_triple,
    next_sorted_int_triple,
    next_windowed_int_pair,
    next_sorted_windowed_int_triple,
    sample_proportion,
)

__all__ = [
    "swap_mutation",
    "adjacent_swap",
    "insertion",
    "reversal",
    "rotation",
    "scramble",
    "uniform_scramble",
    "cycle",
    "cycle_alpha",
    "block_move",
    "block_interchange",
    "two_change",
    "three_opt",
    "window_swap",
    "window_insertion",
    "window_reversal",
    "window_scramble",
    "window_block_move",
]


# --- 1. mutaciones locales básicas --------------------------------------------
def swap_mutation(perm, rng):
    """Intercambia dos posiciones aleatorias. (`SwapMutation`)

    El vecindario tiene `C(n, 2)` vecinos y un salto de longitud `|i - j|`.
    """
    n = len(perm)
    if n >= 2:
        i, j = next_int_pair(n, rng)
        pr.swap(perm, i, j)
    return perm


def adjacent_swap(perm, rng):
    """Intercambia dos posiciones **contiguas**. (`AdjacentSwapMutation`)

    El vecindario tiene `n - 1` vecinos; favorece saltos cortos, útiles cuando la
    instancia tiene estructura local fuerte (vecindarios geográficos).
    """
    n = len(perm)
    if n >= 2:
        i = next_int(n - 1, rng)
        pr.swap(perm, i, i + 1)
    return perm


def insertion(perm, rng):
    """Quita un elemento y lo reinserta en otra posición. (`InsertionMutation`)

    Shift de longitud 1 en cualquier tramo: `n(n-1)/2` vecinos.
    """
    n = len(perm)
    if n >= 2:
        i, j = next_int_pair(n, rng)
        pr.remove_and_insert(perm, i, j)
    return perm


def reversal(perm, rng):
    """Invierte un tramo `i..j`. (`ReversalMutation`)

    Es la mutación 2-opt clásica del TSP (revierte el sub-tour `i..j`).
    """
    n = len(perm)
    if n >= 2:
        i, j = next_int_pair(n, rng)
        pr.reverse(perm, i, j)
    return perm


def rotation(perm, rng):
    """Rotación circular a la izquierda de `r` posiciones. (`RotationMutation`)

    Mueve en bloque un prefijo al final; `r` se sortea en `[1, n-1]`, así que
    **nunca** es identidad. `Cyclic` en JPT.
    """
    n = len(perm)
    if n > 1:
        pr.rotate(perm, 1 + next_int(n - 1, rng))
    return perm


def scramble(perm, rng):
    """Baraja un tramo contiguo `i..j`. (`ScrambleMutation`)

    Fisher–Yates parcial: mezcla el orden dentro del tramo. Garantiza cambio
    siempre (dos índices distintos).
    """
    n = len(perm)
    if n >= 2:
        i, j = next_int_pair(n, rng)
        pr.scramble_range(perm, i, j, rng)
    return perm


def uniform_scramble(perm, rng, u=0.5, guarantee_change=False):
    """Baraja un subconjunto **no contiguo** de posiciones. (`UniformScrambleMutation`)

    Cada posición entra en el subconjunto con probabilidad `u`; el barajado usa
    Fisher–Yates sobre ese subconjunto. Con `guarantee_change=True`, si el
    sorteo deja menos de 2 posiciones, se usa un par aleatorio (garantiza que
    el offspring difiera del padre).
    """
    n = len(perm)
    if n >= 2:
        indexes = _sample_proportion(n, u, rng)
        if guarantee_change and len(indexes) < 2:
            indexes = list(next_int_pair(n, rng))
        pr.scramble_indexes(perm, indexes, rng)
    return perm


def cycle(perm, rng, kmax=4):
    """Cicla `k` posiciones elegidas al azar. (`CycleMutation`)

    `k ~ 2 + U[0, min(kmax-1, n-1)-1]`, es decir `k` entre 2 y `min(kmax, n)`.
    Es la única mutación de chips-n-salsa con aridad `k` **variable**: mezcla
    interchange e inserción en un solo movimiento (Cicirello 2022).
    """
    n = len(perm)
    if n >= 2:
        bound = min(kmax - 1, n - 1)
        k = 2 + next_int(bound, rng)
        indexes = rng.choice(n, size=k, replace=False).tolist()
        if k > 2:
            rng.shuffle(indexes)
        pr.cycle(perm, indexes)
    return perm


def cycle_alpha(perm, rng, alpha=0.5):
    """Ciclo con `k` muestreado de una distribución geométrica. (`CycleAlphaMutation`)

    A diferencia de `cycle` (k uniforme), aquí `k` sigue una ley con cola
    geométrica de parámetro `alpha`, favoreciendo `k` pequeños:
    `k = floor(log(1 - u*(1 - alpha^(n-1))) / log(alpha)) + 2`, con `u ~ U[0,1)`.
    `alpha` debe estar en `(0, 1)`.
    """
    n = len(perm)
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1), se recibió {alpha}")
    if n >= 2:
        term = 1 - alpha ** (n - 1)
        u = float(rng.random())
        k = int(np.log(1 - u * term) / np.log(alpha)) + 2
        k = min(k, n)
        indexes = rng.choice(n, size=k, replace=False).tolist()
        if k > 2:
            rng.shuffle(indexes)
        pr.cycle(perm, indexes)
    return perm


def block_move(perm, rng):
    """Mueve un bloque de posiciones a otro sitio. (`BlockMoveMutation`)

    Sortea `i < j < k`; mueve el bloque `[j..k]` a la posición `i`. Es un
    "interchange" de dos bloques contiguos de longitudes arbitrarias.
    """
    n = len(perm)
    if n >= 2:
        i, j, k = _block_move_indexes(n, rng)
        pr.remove_and_insert_block(perm, j, k - j + 1, i)
    return perm


def block_interchange(perm, rng):
    """Intercambia dos bloques contiguos. (`BlockInterchangeMutation`)

    Sortea 4 índices `a < b < c < d` e intercambia `[a..b]` con `[c..d]`
    (longitudes iguales o no). Caso particular del 2-opt cuando ambos bloques
    tienen longitud 1.
    """
    n = len(perm)
    if n >= 2:
        a, b, c, d = _block_interchange_indexes(n, rng)
        pr.swap_blocks(perm, a, b, c, d)
    return perm


# --- 2. mutaciones de vecindad grande (k-opt) ----------------------------------
def two_change(perm, rng):
    """2-opt **cíclico**: invierte un tramo circular. (`TwoChangeMutation`)

    Sortea un inicio `a` y una longitud, y elige entre invertir el tramo
    lineal `[a, b]` o su equivalente circular (el tramo que pasa por el
    extremo), que son el mismo movimiento sobre la permutación circular.
    Son dos operadores idénticos salvo por la representación lineal.
    """
    n = len(perm)
    if n >= 4:
        first = next_int(n, rng)
        delta = 1 + next_int(n - 3, rng)
        b = first + delta
        if b >= n:
            a = b - n + 1
            b = first - 1
        else:
            a = first
        _two_change_apply(perm, a, b)
    return perm


def _two_change_apply(perm, a, b):
    """Núcleo de `TwoChangeMutation`: elige la rama lineal o circular."""
    n = len(perm)
    if b - a < (n >> 1):
        pr.reverse(perm, a, b)
    else:
        right_count = n - b - 1
        if a > right_count:
            j = n - 1
            i = a - right_count
            pr.reverse(perm, 0, i - 1)
        else:
            i = 0
            j = b + a
            if a < right_count:
                pr.reverse(perm, j + 1, n - 1)
        while j > b:
            perm[i], perm[j] = perm[j], perm[i]
            i += 1
            j -= 1
    return perm


def three_opt(perm, rng):
    """3-opt: una inversión o dos combinadas. (`ThreeOptMutation`)

    Sortea 3 índices ordenados y aplica una de 4 transformaciones (swap simple,
    inserción, doble inversión o inversión+inserción). Es un vecindario mucho
    más grande que 2-opt, útil con evaluaciones caras relativas al movimiento.
    Para `n == 4` delega en `two_change`.
    """
    n = len(perm)
    if n >= 5:
        # Java usa `nextSortedIntTriple`: los tres índices deben venir ORDENADOS
        # porque `_three_opt_apply` resta `first` y compara contra `n`.
        idx = list(next_sorted_int_triple(n, rng))
        which = next_int(4, rng)
        _three_opt_apply(perm, idx, which)
    elif n == 4:
        two_change(perm, rng)
    return perm


def _three_opt_apply(perm, indexes, which):
    """Núcleo de `ThreeOptMutation` (recién rotado para que `i0 == 0`)."""
    n = len(perm)
    first, second, third = indexes
    # rota para trabajar con base 0 y preservar el final
    pr.rotate(perm, first)
    second -= first
    third -= first
    first = 0

    if third == 2:
        pr.swap(perm, 0, 1)
    elif second == 1:
        if third == n - 1:
            pr.swap(perm, 0, third)
        elif which == 0:
            pr.remove_and_insert_block(perm, 1, third - 1, 0)
        elif n - third >= third - second:
            pr.reverse(perm, 0, third - 1)
        else:
            pr.reverse(perm, 1, third - 1)
    elif second == n - 2:
        pr.swap(perm, second, third)
    elif third == n - 1:
        if which == 0:
            pr.remove_and_insert_block(perm, third, 1, second)
        elif second >= third - second:
            pr.reverse(perm, second, third)
        else:
            pr.reverse(perm, second, third - 1)
    elif third == second + 1:
        if which == 0:
            pr.remove_and_insert_block(perm, second, 1, 0)
        elif second <= n - third:
            pr.reverse(perm, 0, second)
        else:
            pr.reverse(perm, second, n - 1)
    else:
        if which == 0:
            pr.remove_and_insert_block(perm, second, third - second, 0)
        elif which == 1:
            pr.reverse(perm, 0, second - 1)
            pr.reverse(perm, second, third - 1)
        elif which == 2:
            pr.reverse(perm, 0, second - 1)
            pr.remove_and_insert_block(perm, second, third - second, 0)
        else:
            pr.reverse(perm, second, third - 1)
            pr.remove_and_insert_block(perm, second, third - second, 0)

    # OJO: la rotación NO se deshace. En Java queda como parte del resultado y
    # sólo `undoThreeOrTwoChange` rota de nuevo para revertirla.
    return perm


# --- 3. variantes con ventana (window-limited) ---------------------------------
def window_swap(perm, rng, window=10):
    """`swap_mutation` limitado a una ventana. (`WindowLimitedSwapMutation`)

    Los dos índices se sortean con `|i - j| <= window`. Un `window` pequeño
    explota estructura local (mQAP: reasignar dos instalaciones vecinas).
    `window >= n` equivale a `swap_mutation`.
    """
    n = len(perm)
    if n >= 2:
        i, j = _window_pair(n, window, rng)
        pr.swap(perm, i, j)
    return perm


def window_insertion(perm, rng, window=10):
    """`insertion` limitada a una ventana. (`WindowLimitedInsertionMutation`)"""
    n = len(perm)
    if n >= 2:
        i, j = _window_pair(n, window, rng)
        pr.remove_and_insert(perm, i, j)
    return perm


def window_reversal(perm, rng, window=10):
    """`reversal` (2-opt) limitada a una ventana. (`WindowLimitedReversalMutation`)"""
    n = len(perm)
    if n >= 2:
        i, j = _window_pair(n, window, rng)
        pr.reverse(perm, i, j)
    return perm


def window_scramble(perm, rng, window=10):
    """`scramble` limitado a una ventana. (`WindowLimitedScrambleMutation`)"""
    n = len(perm)
    if n >= 2:
        i, j = _window_pair(n, window, rng)
        pr.scramble_range(perm, i, j, rng)
    return perm


def window_block_move(perm, rng, window=10):
    """`block_move` con los tres índices dentro de la ventana.

    (`WindowLimitedBlockMoveMutation`). El bloque movido tiene como mucho
    `window` posiciones.
    """
    n = len(perm)
    if n >= 2:
        if window >= n:
            i, j, k = _block_move_indexes(n, rng)
        else:
            i, j, k = next_sorted_windowed_int_triple(n + 1, window + 1, rng)
            if k == n or k - i > window:
                k = j
        pr.remove_and_insert_block(perm, j, k - j + 1, i)
    return perm


# --- helpers de sorteo de índices (réplica de los private final de Java) -------
def _window_pair(n, window, rng):
    """Par no ordenado dentro de la ventana (`nextWindowedIntPair` de rho-mu).

    No se ordena: las mutaciones de ventana de Java usan el par tal cual, y en
    `window_insertion` el orden decide (`removeAndInsert(i, j)`).
    `window >= n - 1` equivale a `next_int_pair` (y por tanto a `swap_mutation`).
    """
    return next_windowed_int_pair(n, window, rng)


def _block_move_indexes(n, rng):
    """Trípla ordenada `(i, j, k)` para `block_move`.

    Se muestrea sobre `n + 1` para que el índice `n` sirva como "duplicado"
    del primero (bloque de longitud 1), y se remapea a `k = j`.
    """
    i, j, k = next_int_triple(n + 1, rng)
    i, j, k = sorted((i, j, k))
    if k == n:
        k = j
    return i, j, k


def _block_interchange_indexes(n, rng):
    """Cuádrupla ordenada `(a, b, c, d)` para `block_interchange`.

    Muestrea 4 índices de `[0, n+2)`; `n` significa "duplica el anterior"
    (bloque de longitud 1) y `n+1` idem para el bloque derecho.
    """
    indexes = sorted(rng.choice(n + 2, size=4, replace=False).tolist())
    if indexes[3] == n:
        indexes[3] = indexes[2]
        indexes[2] = indexes[1]
        indexes[1] = indexes[0]
    elif indexes[2] == n:
        indexes[3] = indexes[2] = indexes[1]
        indexes[1] = indexes[0]
    elif indexes[3] == n + 1:
        indexes[3] = indexes[2]
    return tuple(indexes)


def _sample_proportion(n, u, rng):
    """Subconjunto con cada posición incluida con prob. `u` (`RandomSampler.sample`)."""
    return sample_proportion(n, u, rng)