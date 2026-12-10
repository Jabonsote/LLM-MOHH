"""Generación de índices aleatorios — port 1:1 de rho-mu.

Fuente (Java, GPL-3.0, sólo como especificación del algoritmo):

    rho-mu (librería ρμ del autor)
    `org.cicirello.math.rand.RandomIndexer` y `org.cicirello.math.rand.RandomSampler`
    https://github.com/cicirello/rho-mu
    Vincent A. Cicirello, "ρμ: A Java library of randomization enhancements and
    other math utilities", 2018-2024.

Aquí se replica la **distribución** de cada helper (uniforme sobre las
combinaciones válidas), no el algoritmo de multiplicación de 31 bits de Java
—en Python `numpy` hace ese papel. Se conservan las aceleraciones que aportan
sesgo cero:

  * `next_int_pair` / `next_int_triple`: rechazo por remuestreo del último
    índice (evita el sesgo de `np.random.choice` sobre rangos desiguales);
  * `next_sorted_windowed_*`: construcción directa y uniforme de los
    pares/triplas ordenados dentro de una ventana, sin rechazos (O(1) en vez de
    O(ventana));
  * `sample_insertion`: muestreo *con inserción* → resultado ordenado.

Todas devuelven índices `int` de numpy o listas de Python según convenga.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "next_int",
    "next_int_pair",
    "next_sorted_int_pair",
    "next_int_triple",
    "next_sorted_int_triple",
    "next_windowed_int_pair",
    "next_sorted_windowed_int_pair",
    "next_sorted_windowed_int_triple",
    "sample_insertion",
    "sample_pool",
    "sample_reservoir",
    "sample",
    "sample_mask",
    "sample_proportion",
    "array_mask",
]


def next_int(n, rng):
    """Entero uniforme en `[0, n)`. Requiere `n >= 1` (`RandomIndexer.nextInt`)."""
    if n < 1:
        raise ValueError(f"next_int requiere n >= 1, se recibió {n}")
    return int(rng.integers(n))


def next_int_pair(n, rng):
    """Par de índices **distintos** de `[0, n)`, sin ordenar (`nextIntPair`).

    Réplica de la *distribución* de rho-mu: uniforme sobre los `n(n-1)` pares
    ordenados con `i != j` (verificado contra el Java: los 30 pares de `n = 6`
    salen equiprobables). Se consigue por rechazo: se sortea `j` hasta que
    difiera de `i`.

    Ojo con el atajo "si coinciden, `j := n-1`": parece equivalente pero no lo
    es, duplica la probabilidad de los pares que terminan en `n-1` y sesga todo
    operador que use el par (scramble, two_change, three_opt...).
    """
    i = next_int(n, rng)
    j = next_int(n, rng)
    while j == i:
        j = next_int(n, rng)
    return i, j


def next_sorted_int_pair(n, rng):
    """Par de índices distintos, ordenado ascendente (`nextSortedIntPair`)."""
    i, j = next_int_pair(n, rng)
    return (i, j) if i < j else (j, i)


def next_int_triple(n, rng):
    """Trípla de índices **distintos** de `[0, n)`, sin ordenar (`nextIntTriple`).

    Requiere `n >= 3`. Uniforme sobre las `n(n-1)(n-2)` tríplas ordenadas con
    valores distintos (verificado contra el Java: las 60 tríplas de `n = 5`
    salen equiprobables), y se consigue por rechazo de los índices repetidos.
    """
    if n < 3:
        raise ValueError(f"next_int_triple requiere n >= 3, se recibió {n}")
    i = next_int(n, rng)
    j = next_int(n, rng)
    while j == i:
        j = next_int(n, rng)
    k = next_int(n, rng)
    while k == i or k == j:
        k = next_int(n, rng)
    return i, j, k


def next_sorted_int_triple(n, rng):
    """Trípla de índices distintos, ordenada ascendente (`nextSortedIntTriple`)."""
    return tuple(sorted(next_int_triple(n, rng)))


def next_windowed_int_pair(n, window, rng):
    """Par **no ordenado** `(i, j)` con `0 <= i, j < n`, `i != j` y `|i - j| <= window`.

    Réplica de `RandomIndexer.nextWindowedIntPair`: los `w * (2n - w - 1)` pares
    ordenados que cumplen la ventana se numeran con una biyección de dos
    sorteos, de modo que cada par sale con la misma probabilidad y **sin
    reintentos**. El orden importa: `WindowLimitedInsertionMutation` hace
    `removeAndInsert(i, j)`, así que `(i, j)` y `(j, i)` dan resultados
    distintos y ambos deben ser igual de probables.

    Con `window >= n - 1` delega en `next_int_pair` (par no ordenado uniforme).
    """
    if window >= n - 1:
        return next_int_pair(n, rng)
    if n < 2 or window < 1:
        raise ValueError(f"next_windowed_int_pair requiere n >= 2 y window >= 1, "
                         f"se recibió n={n}, window={window}")
    z1 = n - window
    z2 = z1 << 1
    i = next_int(z2 + window - 1, rng)
    j = next_int(window, rng)
    if i < z2:
        # `result[i & 1] = i >> 1;  result[i & 1 ^ 1] = result[i & 1] + 1 + j`
        # -> con `i` par sale (i/2, i/2 + 1 + j) y con `i` impar el par invertido.
        k = i & 1
        low = i >> 1
        return (low, low + 1 + j) if k == 0 else (low + 1 + j, low)
    i -= z1
    j += z1
    return (n - 1 if i == j else i), j


def next_sorted_windowed_int_pair(n, window, rng):
    """Par ordenado `(i, j)` con `0 <= i < j < n` y `j - i <= window`.

    Réplica del sesgo-cero de `RandomIndexer.nextSortedWindowedIntPair`: reparte
    los `C(n, 2)` pares válidos en `z2 + window - 1` clases (pares "interiores"
    a ventana completa, por índice inicial, y luego los pares que tocan el
    borde), de modo que toda clase tiene el mismo tamaño y un único sorteo
    uniforme basta. Coste O(1) en vez de reintentar hasta respetar la ventana.
    """
    if window >= n - 1:
        return next_sorted_int_pair(n, rng)
    z1 = n - window
    z2 = z1 << 1
    i = next_int(z2 + window - 1, rng)
    j = next_int(window, rng)
    if i < z2:
        i >>= 1
        return i, i + 1 + j
    i -= z1
    j += z1
    if i == j:
        return j, n - 1
    if i < j:
        return i, j
    return j, i


def next_sorted_windowed_int_triple(n, window, rng):
    """Trípla ordenada `(i, j, k)` con `0 <= i < j < k < n` y `k - i <= window`.

    Análogo al par, con `z1 = n - window` y `z3 = 3 * z1`
    (`nextSortedWindowedIntTriple`). Requiere `n >= 3`.
    """
    if window >= n - 1:
        return next_sorted_int_triple(n, rng)
    z1 = n - window
    z3 = 3 * z1
    i = next_int(z3 + window - 2, rng)
    j = next_int(window - 1, rng)
    k = next_int(window, rng)
    if i < z3:
        q = i // 3
        if j < k:
            return q, q + 1 + j, q + 1 + k
        if j == k:
            return q, q + 1 + k, q + window
        return q, q + 1 + k, q + 1 + j
    i -= z3 - z1
    j = z1 + (window - 1 if j == k else j)
    k += z1
    if j > k:
        j, k = k, j
    if i == j:
        i = n - 2
    if i == k:
        i = n - 1
    if i > j:
        i, j = j, i
    if j > k:
        j, k = k, j
    return i, j, k


def sample_insertion(n, k, rng):
    """Muestra `k` índices distintos de `[0, n)` **en orden creciente**.

    Réplica exacta de `RandomSampler.sampleInsertion` (algoritmo SELECT de
    insertion sampling, Cicirello 2022): se sortea `n - i` y el valor se inserta
    manteniendo el resultado ordenado, desplazando los mayores. Todas las
    combinaciones `C(n, k)` son igual de probables. Coste O(k²), espacio O(1).
    """
    if k > n:
        raise ValueError(f"k ({k}) no puede superar n ({n})")
    result = [0] * k
    for i in range(k):
        temp = next_int(n - i, rng)
        j = k - i
        while j < k:
            if temp >= result[j]:
                temp += 1
                result[j - 1] = result[j]
            else:
                break
            j += 1
        result[j - 1] = temp
    return result


def sample_pool(n, k, rng):
    """Muestra `k` índices distintos de `[0, n)` **en orden aleatorio**.

    Réplica de `RandomSampler.samplePool` (SELECT de Goodman & Hedetniemi /
    Ernvall & Nevalainen): se mantiene un "pool" con los valores pendientes y se
    va extrayendo por intercambio con el último. Coste O(n) en espacio.
    """
    if k > n:
        raise ValueError(f"k ({k}) no puede superar n ({n})")
    pool = list(range(n))
    result = [0] * k
    remaining = n
    for i in range(k):
        temp = next_int(remaining, rng)
        result[i] = pool[temp]
        remaining -= 1
        pool[temp] = pool[remaining]
    return result


def sample_reservoir(n, k, rng):
    """Muestra `k` índices distintos de `[0, n)` **en orden aleatorio**.

    Réplica de `RandomSampler.sampleReservoir`: se inicializa el depósito con
    `[0, k)` y cada valor `i >= k` entra con prob. `k/(i+1)`, desplazando una
    posición elegida al azar. Coste O(n) en tiempo, O(1) en espacio.
    """
    if k > n:
        raise ValueError(f"k ({k}) no puede superar n ({n})")
    result = list(range(k))
    for i in range(k, n):
        j = next_int(i + 1, rng)
        if j < k:
            result[j] = i
    return result


def sample(n, k, rng):
    """Muestra `k` índices distintos de `[0, n)`, eligiendo la estrategia.

    Réplica del despacho de `RandomSampler.sample(int, int, ...)`: inserción si `k² < n`
    (ordenada), pool si sólo `2k < n`, y reservoir en el resto (desordenada).

    El **orden** de la muestra importa: `Permutation.scramble(int[], ...)` mezcla
    las posiciones en el orden en que aparecen, así que una muestra ordenada y
    otra desordenada producen permutaciones distintas.
    """
    if k + k < n:
        if k * k < n:
            return sample_insertion(n, k, rng)
        return sample_pool(n, k, rng)
    return sample_reservoir(n, k, rng)


def sample_mask(n, k, rng):
    """Máscara booleana de `n` con exactamente `k` posiciones en `True`."""
    mask = np.zeros(n, dtype=bool)
    if k >= n:
        mask[:] = True
        return mask
    mask[np.asarray(sample(n, k, rng), dtype=int)] = True
    return mask


def sample_proportion(n, p, rng):
    """Subconjunto de `[0, n)` con cada elemento incluido con prob. `p`.

    Réplica de `RandomSampler.sample(int, double)`: primero se sortea el número
    de elementos (`Binomial(n, p)`) y luego se toman ese número de índices sin
    reemplazo, con la estrategia que dicta `sample(n, k)`. El orden devuelto NO
    es necesariamente creciente.
    """
    if p <= 0:
        return []
    if p >= 1:
        return list(range(n))
    k = int(rng.binomial(n, p))
    return sample(n, k, rng)


def array_mask(n, p, rng):
    """Máscara booleana de `n` con cada posición en `True` con prob. `p`."""
    mask = np.zeros(n, dtype=bool)
    indexes = sample_proportion(n, p, rng)
    if indexes:
        mask[np.asarray(indexes, dtype=int)] = True
    return mask