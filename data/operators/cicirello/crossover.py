"""Cruces (crossover) de permutación — port de Chips-n-Salsa.

Fuente (Java, GPL-3.0, usada como especificación del algoritmo):

    Chips-n-Salsa, paquete `org.cicirello.search.operators.permutations`
    https://github.com/cicirello/Chips-n-Salsa/tree/master/src/main/java/org/cicirello/search/operators/permutations
    Vincent A. Cicirello, "Chips-n-Salsa: A Java library of parallel
    self-adaptive local search algorithms", 2002-2024.

Los cruces se clasifican por **qué estructura preservan** (Cicirello 2023,
"A Survey and Analysis of Evolutionary Operators for Permutations", ECTA 2023,
doi:10.5220/0012204900003595):

* **orden de precedencia** (`ox`, `nwox`, `ox2`, `uobx`): heredan el orden
  relativo de los elementos, como en el TSP/mTSP;
* **mapeo de posiciones** (`pmx`, `upmx`, `pbx`): heredan *dónde* va cada
  elemento, útil en mQAP (asignación instalación→locación) donde la posición es
  la estructura dominante;
* **ciclos** (`cx`): heredan subpermutaciones completas (bloques de ruta);
* **aristas del ciclo** (`edge`, `ero`): preservan las aristas de la ruta
  cerrada, el punto fuerte para TSP/mTSP;
* **pares adyacentes / precedencia** (`ppx`, `uppx`): preservan el orden de los
  pares en ambos sentidos (más restrictivo que `ox`).

Todas las funciones usan la firma `cross(p1, p2, rng, ...) -> (c1, c2)`,
trabajan **in-place** sobre copias de los padres y devuelven dos arrays numpy.
Garantía común: ambos hijos son permutaciones válidas y cada hijo es un
reordenamiento del multiconjunto de su padre (no hay elementos perdidos).
"""
from __future__ import annotations

import numpy as np

from instances.operators.cicirello import primitives as pr
from instances.operators.cicirello.rng import (
    next_int,
    sample_proportion,
)

__all__ = [
    "order_crossover",
    "non_wrapping_order_crossover",
    "order_crossover_two",
    "uniform_order_based_crossover",
    "partially_matched_crossover",
    "uniform_partially_matched_crossover",
    "position_based_crossover",
    "cycle_crossover",
    "precedence_preservative_crossover",
    "uniform_precedence_preservative_crossover",
    "edge_recombination",
    "enhanced_edge_recombination",
]


def _empty_children(n):
    """Hijos sin inicializar (`np.empty`), como los `int[]` de Java."""
    return np.empty(n, dtype=int), np.empty(n, dtype=int)


# --- 1. orden de precedencia ----------------------------------------------------
def order_crossover(p1, p2, rng):
    """OX clásico, con envoltura. (`OrderCrossover`, vía `AbstractOrderCrossover`)

    Sortea `i <= j`. Se copia el tramo `[i, j]` de cada padre en el hijo del
    otro; el resto se rellena con los elementos sobrantes del padre contrario,
    preservando su orden y "envolviendo" por el final. Es el operador estándar
    del TSP.
    """
    n = len(p1)
    i, j = next_int(n, rng), next_int(n, rng)
    if j < i:
        i, j = j, i
    ordered_count = n - (j - i + 1)
    if ordered_count <= 0:
        return p1.copy(), p2.copy()

    in1 = np.zeros(n, dtype=bool)
    in2 = np.zeros(n, dtype=bool)
    in1[p1[i : j + 1]] = True
    in2[p2[i : j + 1]] = True
    list1 = p1[~in2[p1]]
    list2 = p2[~in1[p2]]

    right_side = ordered_count - i
    c1, c2 = np.empty(n, dtype=int), np.empty(n, dtype=int)
    c1[j + 1 : j + 1 + right_side] = list2[:right_side]
    c2[j + 1 : j + 1 + right_side] = list1[:right_side]
    c1[:i] = list2[right_side:]
    c2[:i] = list1[right_side:]
    c1[i : j + 1] = p1[i : j + 1]
    c2[i : j + 1] = p2[i : j + 1]
    return c1, c2


def non_wrapping_order_crossover(p1, p2, rng):
    """OX sin envoltura. (`NonWrappingOrderCrossover`, NWOX)

    Igual que `order_crossover` pero los sobrantes se anteponen en vez de
    envolver: el tramo copiado queda *entre* los elementos, sin dar la vuelta.
    Más coherente cuando la solución representa una secuencia **lineal** y no un
    ciclo cerrado — por ejemplo mQAP, donde permutar la asignación no implica
    cerrar el recorrido.
    """
    n = len(p1)
    i, j = next_int(n, rng), next_int(n, rng)
    if j < i:
        i, j = j, i
    ordered_count = n - (j - i + 1)
    if ordered_count <= 0:
        return p1.copy(), p2.copy()

    in1 = np.zeros(n, dtype=bool)
    in2 = np.zeros(n, dtype=bool)
    in1[p1[i : j + 1]] = True
    in2[p2[i : j + 1]] = True
    list1 = p1[~in2[p1]]
    list2 = p2[~in1[p2]]

    right_side = ordered_count - i
    c1, c2 = np.empty(n, dtype=int), np.empty(n, dtype=int)
    c1[:i] = list2[:i]
    c2[:i] = list1[:i]
    c1[j + 1 : j + 1 + right_side] = list2[i:]
    c2[j + 1 : j + 1 + right_side] = list1[i:]
    c1[i : j + 1] = p1[i : j + 1]
    c2[i : j + 1] = p2[i : j + 1]
    return c1, c2


def order_crossover_two(p1, p2, rng, u=0.5):
    """OX2: OX con selección aleatoria de posiciones. (`OrderCrossoverTwo`)

    En vez de un tramo contiguo `[i, j]`, cada posición entra en el "tramo" con
    probabilidad `u`. Preserva el orden global de los elementos igual que OX pero
    con vecindario mucho más grande (`u` controla el grado de "desorden").
    """
    n = len(p1)
    mask = rng.random(n) < u
    if not mask.any():
        return p1.copy(), p2.copy()

    inv1 = pr.get_inverse(p1)
    inv2 = pr.get_inverse(p2)
    c1, c2 = p1.copy(), p2.copy()
    idx = np.flatnonzero(mask)

    element_order1 = p2[idx]
    element_order2 = p1[idx]
    indexes1 = np.zeros(n, dtype=bool)
    indexes2 = np.zeros(n, dtype=bool)
    indexes1[inv1[p2[idx]]] = True
    indexes2[inv2[p1[idx]]] = True

    c1[indexes1] = element_order1
    c2[indexes2] = element_order2
    return c1, c2


def uniform_order_based_crossover(p1, p2, rng, u=0.5):
    """UOBX: mezcla el orden de un subconjunto de posiciones. (`UniformOrderBasedCrossover`)

    Cada posición se elige con prob. `u`; en las elegidas se intercambian los
    elementos del otro padre, y en el resto se rellena con los que sobran,
    respetando el orden del padre. Es el "uniform order based" original
    (Poonen & Teh 1991) y su nombre lo distingue del OX2 de Cicirello.
    """
    n = len(p1)
    indexes = sample_proportion(n, u, rng)
    if len(indexes) >= n:
        return p1.copy(), p2.copy()

    mask = np.zeros(n, dtype=bool)
    mask[indexes] = True
    in1 = np.zeros(n, dtype=bool)
    in2 = np.zeros(n, dtype=bool)
    in1[p1[indexes]] = True
    in2[p2[indexes]] = True
    list1 = p1[~in2[p1]]
    list2 = p2[~in1[p2]]

    c1, c2 = p1.copy(), p2.copy()
    free = np.flatnonzero(~mask)
    c1[free] = list2
    c2[free] = list1
    return c1, c2


# --- 2. mapeo de posiciones ----------------------------------------------------
def partially_matched_crossover(p1, p2, rng):
    """PMX: conserva el mapeo posición→elemento dentro de un tramo. (`PartiallyMatchedCrossover`)

    Sortea `i <= j`; copia el tramo del padre en el hijo del otro y resuelve los
    huecos intercambiando elementos según el mapeo. Es el cruce clásico y el más
    usado en QAP/mQAP, donde la posición (localización) es lo que importa.
    """
    n = len(p1)
    i, j = next_int(n, rng), next_int(n, rng)
    if j < i:
        i, j = j, i
    c1, c2 = p1.copy(), p2.copy()
    inv1, inv2 = pr.get_inverse(p1), pr.get_inverse(p2)
    old1 = p1[i : j + 1].copy()
    old2 = p2[i : j + 1].copy()
    for h, k in enumerate(range(i, j + 1)):
        g = inv1[old2[h]]
        if k != g:
            c1[k], c1[g] = c1[g], c1[k]
            inv1[c1[g]] = g
            inv1[old2[h]] = k
        g = inv2[old1[h]]
        if k != g:
            c2[k], c2[g] = c2[g], c2[k]
            inv2[c2[g]] = g
            inv2[old1[h]] = k
    return c1, c2


def uniform_partially_matched_crossover(p1, p2, rng, u=1 / 3):
    """UPMX: PMX con interruptores dispersos. (`UniformPartiallyMatchedCrossover`)

    En vez de un tramo contiguo, cada posición actúa como "interruptor" con
    probabilidad `u`. El `u` por defecto (`1/3`) viene del paper original de
    Cicirello.
    """
    n = len(p1)
    indexes = sample_proportion(n, u, rng)
    c1, c2 = p1.copy(), p2.copy()
    inv1 = pr.get_inverse(p1)
    inv2 = pr.get_inverse(p2)
    old1 = p1.copy()
    old2 = p2.copy()
    for k in indexes:
        g = inv1[old2[k]]
        if k != g:
            c1[k], c1[g] = c1[g], c1[k]
            inv1[c1[g]] = g
            inv1[old2[k]] = k
        g = inv2[old1[k]]
        if k != g:
            c2[k], c2[g] = c2[g], c2[k]
            inv2[c2[g]] = g
            inv2[old1[k]] = k
    return c1, c2


def position_based_crossover(p1, p2, rng):
    """PBX: decide *dónde* va cada elemento y rellena por prioridad. (`PositionBasedCrossover`)

    1) mapea cada alelo a su posición en los dos padres;
    2) elige con prob. `0.5` qué padre manda en cada elemento e intercambia los
    índices destino;
    3) recorre los elementos en orden aleatorio y los coloca en su índice
    destino; los choques se apartan;
    4) reintenta los apartados en la posición del otro padre;
    5) rellena los huecos restantes en el mismo orden de recorrido.

    Es el único cruce de la librería con resolución de colisiones explícita.
    """
    n = len(p1)
    target1 = pr.get_inverse(p1)
    target2 = pr.get_inverse(p2)
    for e in sample_proportion(n, 0.5, rng):
        target1[e], target2[e] = target2[e], target1[e]

    order = rng.permutation(n)
    c1 = _pbx_fill(n, order, target1, target2)
    c2 = _pbx_fill(n, order, target2, target1)
    return c1, c2


def _pbx_fill(n, order, targets, alternate):
    """Pasos 3-5 de PBX para un hijo."""
    raw = np.full(n, -1, dtype=int)
    unused = []
    for e in order:
        idx = targets[e]
        if raw[idx] < 0:
            raw[idx] = e
        else:
            unused.append((e, alternate[e]))

    still = []
    for e, idx in unused:
        if raw[idx] < 0:
            raw[idx] = e
        else:
            still.append(e)

    open_positions = iter(
        int(i) for i in np.flatnonzero(raw < 0)
    )
    for e in still:
        raw[next(open_positions)] = e
    return raw


# --- 3. ciclos -----------------------------------------------------------------
def cycle_crossover(p1, p2, rng):
    """CX: hereda ciclos completos de posición. (`CycleCrossover`)

    Arranca en un índice aleatorio y sigue el ciclo `i = inv1[p2[i]]`; en el
    primer hijo intercambia los valores de esas posiciones entre los padres. Los
    ciclos conservan subpermutaciones enteras (bloques de ruta), por lo que un
    hijo puede heredar un tramo completo de la ruta del padre.
    """
    n = len(p1)
    inv1 = pr.get_inverse(p1)
    c1, c2 = p1.copy(), p2.copy()
    in_cycle = np.zeros(n, dtype=bool)
    i = next_int(n, rng)
    while not in_cycle[i]:
        in_cycle[i] = True
        c1[i], c2[i] = c2[i], c1[i]
        i = inv1[p2[i]]
    return c1, c2


# --- 4. pares adyacentes y precedencia -----------------------------------------
def precedence_preservative_crossover(p1, p2, rng):
    """PPX: preserva los pares adyacentes. (`PrecedencePreservativeCrossover`)

    Sortea `i, j`. En la zona `[min, max]` el hijo 1 toma (en orden) los
    elementos del padre 2 y el hijo 2 los del padre 1, saltando los ya usados;
    fuera de la zona cada hijo se completa con su propio padre. Es más
    restrictivo que OX: nunca rompe un par que ambos padres tenían adyacente.
    """
    n = len(p1)
    i, j = next_int(n, rng), next_int(n, rng)
    c1, c2 = _empty_children(n)
    other_count = abs(i - j) + 1
    i = min(i, j)

    used1 = np.zeros(n, dtype=bool)
    used2 = np.zeros(n, dtype=bool)

    # El prefijo [0, min) se copia tal cual de cada padre (y se marca como usado
    # para que la zona central no vuelva a tomar esos valores).
    c1[:i] = p1[:i]
    c2[:i] = p2[:i]
    used1[p1[:i]] = True
    used2[p2[:i]] = True

    # `k` arranca en el final del prefijo copiado: la zona que se rellena desde
    # el padre contrario empieza justo donde terminó el prefijo.
    k = i
    a = b = 0
    while other_count > 0:
        while used1[p2[a]]:
            a += 1
        while used2[p1[b]]:
            b += 1
        v1, v2 = p2[a], p1[b]
        c1[k] = v1
        c2[k] = v2
        used1[v1] = True
        used2[v2] = True
        k += 1
        a += 1
        b += 1
        other_count -= 1

    a = b = i
    while k < n:
        while used1[p1[a]]:
            a += 1
        while used2[p2[b]]:
            b += 1
        v1, v2 = p1[a], p2[b]
        c1[k] = v1
        c2[k] = v2
        used1[v1] = True
        used2[v2] = True
        a += 1
        b += 1
        k += 1
    return c1, c2


def uniform_precedence_preservative_crossover(p1, p2, rng, u=0.5):
    """UPPX: PPX con máscara por posición. (`UniformPrecedencePreservativeCrossover`)

    En vez de un tramo contiguo, cada posición decide (con prob. `u`) de qué
    padre toma su elemento. Preserva el mismo tipo de pares que PPX pero con
    vecindario mayor.
    """
    n = len(p1)
    mask = rng.random(n) < u
    c1, c2 = _empty_children(n)
    used1 = np.zeros(n, dtype=bool)
    used2 = np.zeros(n, dtype=bool)

    a = b = x = y = 0
    for k in range(n):
        if mask[k]:
            while used1[p1[a]]:
                a += 1
            while used2[p2[b]]:
                b += 1
            v1, v2 = p1[a], p2[b]
            a += 1
            b += 1
        else:
            while used1[p2[x]]:
                x += 1
            while used2[p1[y]]:
                y += 1
            v1, v2 = p2[x], p1[y]
            x += 1
            y += 1
        c1[k] = v1
        c2[k] = v2
        used1[v1] = True
        used2[v2] = True
    return c1, c2


# --- 5. aristas del ciclo (edge recombination) ---------------------------------
def edge_recombination(p1, p2, rng):
    """EDGE: recombinación por aristas. (`EdgeRecombination`)

    Construye el conjunto de aristas **no dirigidas** de ambos padres
    (incluyendo la arista de cierre, por eso es "cíclico"), y luego crece el
    hijo paso a paso eligiendo, entre los vecinos aún no usados del último
    elemento añadido, el que tenga **menos vecinos sin usar** (regla del mínimo);
    los empates se rompen al azar.

    Es el cruce de referencia para TSP (Whitley, Starkweather & Fuquay 1989) y el
    más adecuado para mTSP/mVRP, donde lo que importa es la **arista** entre
    ciudades consecutivas y no la posición absoluta.
    """
    adj, count = _build_edge_map(p1, p2, enhanced=False)
    # Cada hijo necesita su PROPIA copia del mapa: construir uno borra del mapa
    # los elementos ya usados, así que sin clonar el segundo hijo encontraría el
    # mapa agotado (de ahí el `new EdgeMap(map)` de Java).
    map1 = _clone_edge_map(adj, count)
    map2 = _clone_edge_map(adj, count)
    return _edge_build(p1, *map1, False, rng), _edge_build(p2, *map2, False, rng)


def enhanced_edge_recombination(p1, p2, rng):
    """ERO / ARO: EDGE con preferencia por las aristas comunes. (`EnhancedEdgeRecombination`)

    Mejora de Starkweather, McCannon & Whitley (1996, *A comparative study of
    genetic recombination operators for the Traveling Salesman Problem*,
    J. Heuristics 2(2):99-117): además del conjunto de aristas de EDGE, marca
    cuáles aristas eran **comunes a los dos padres**, y al construir el hijo
    prefiere la arista común sobre la regla del mínimo.

    Réplica fiel del Java, donde la marca se codifica **en el signo** del vecino
    (`-(v + 1)` = arista preferida, porque los elementos empiezan en 0), y eso
    cambia el resultado en dos detalles que no son negociables:

    * La marca se pone al recorrer las aristas de `p2` que **ya estaban** en el
      mapa, es decir, las que también son aristas de `p1`.
    * "Mild modification from how described by Starkweather, et al.": al final se
      **vuelve a negar** `adj[v][0]` y `adj[v][1]` de todo elemento que se queda
      con exactamente 2 vecinos. Como esos dos vecinos son necesariamente
      aristas de `p1` que `p2` confirmó, la doble negación los deja en positivo:
      un elemento encerrado entre dos aristas comunes deja de estar "preferido"
      y decide por la regla del mínimo. Ese es el caso del elemento en el interior
      de una subsecuencia común, y es lo que evita que ERO se pegue a un padre.
    """
    adj, count = _build_edge_map(p1, p2, enhanced=True)
    map1 = _clone_edge_map(adj, count)
    map2 = _clone_edge_map(adj, count)
    return _edge_build(p1, *map1, True, rng), _edge_build(p2, *map2, True, rng)


def _clone_edge_map(adj, count):
    """Copia del mapa de aristas (`new EdgeMap(other)` en Java).

    Se copian `adj` y `count`; el `done` **no** se copia a propósito: el
    constructor de copia de Java sólo se usa sobre el mapa recién creado, así que
    su `done` empieza todo a `False` y cada hijo lleva el suyo.
    """
    return [list(a) for a in adj], list(count)


def _build_edge_map(p1, p2, enhanced):
    """Mapa de aristas **no dirigidas** de los dos padres (cíclicas, con cierre).

    Réplica del `EdgeMap` / `EnhancedEdgeMap` de Java. Devuelve `(adj, count)`:

    * `adj[v]`: lista de hasta 4 vecinos de `v` (`int[n][4]` en Java),
    * `count[v]`: longitud activa de `adj[v]` (baja al "usar" un elemento).

    Las aristas de `p1` entran primero, y en este orden: `adj[v][0]` es el
    **predecesor** de `v` en el ciclo de `p1` y `adj[v][1]` su **sucesor**; luego
    se añaden las de `p2` en las posiciones libres. El orden importa porque
    `pick` da prioridad al índice 0 y porque, en ERO, la marca de preferida se
    busca por posición.

    `in_edge[u][v]` es la matriz de Java: dice si la arista `u-v` ya está en la
    lista de `u`. Es **dirigida** (`u` en la fila), no simétrica, y por eso una
    misma arista puede aparecer dos veces en el mapa si aparece en ambas
    direcciones: es exactamente lo que hace el Java original.
    """
    n = len(p1)
    p1 = [int(x) for x in p1]
    p2 = [int(x) for x in p2]
    adj = [[0] * 4 for _ in range(n)]
    count = [0] * n
    in_edge = [[False] * n for _ in range(n)]

    def add(u, v):
        """Añade la arista `u-v` a `u`, o la marca si ya estaba (ERO)."""
        if in_edge[u][v]:
            if enhanced:
                _negate(adj, u, v)
            return
        in_edge[u][v] = True
        adj[u][count[u]] = v
        count[u] += 1

    # --- padre 1: predecesor en `adj[v][0]` (con arista de cierre) ---
    for i in range(n):
        adj[p1[i]][0] = p1[i - 1]
        in_edge[p1[i]][p1[i - 1]] = True

    if n <= 2:
        # Con 2 elementos o menos el ciclo sólo aporta un vecino: Java rellena
        # `count` con 1 y no añade nada del padre 2.
        return adj, [1] * n

    # --- padre 1: sucesor en `adj[v][1]` (con arista de cierre) ---
    count = [2] * n
    for i in range(n):
        adj[p1[i - 1]][1] = p1[i]
        in_edge[p1[i - 1]][p1[i]] = True

    # --- padre 2: arista de cierre primero, luego el resto ---
    add(p2[0], p2[n - 1])
    add(p2[n - 1], p2[0])
    for i in range(1, n):
        add(p2[i], p2[i - 1])
        add(p2[i - 1], p2[i])

    if enhanced:
        for v in range(n):
            if count[v] == 2:
                adj[v][0] = -(adj[v][0] + 1)
                adj[v][1] = -(adj[v][1] + 1)

    return adj, count


def _negate(adj, u, v):
    """Marca como preferida la arista `u-v` (`negate` en Java)."""
    i = 0
    while adj[u][i] != v:
        i += 1
    adj[u][i] = -(v + 1)


def _ne(e):
    """Valor real de un vecino, deshaciendo la marca de preferida (`negateIfNecessary`)."""
    return e if e >= 0 else -(e + 1)


def _edge_pick(frm, adj, count, done, rng, enhanced):
    """Siguiente elemento a añadir (`EdgeMap.pick` / `EnhancedEdgeMap.pick`).

    Con `enhanced` manda la arista **preferida** (común): primero `adj[frm][0]` y
    luego la primera que aparezca en el resto, siempre antes de mirar ningún
    recuento. Sin `enhanced` es sólo la regla del mínimo sobre los vecinos. Si el
    elemento se quedó sin vecinos libres se recurre a `_any_remaining`.
    """
    size = count[frm]
    if size == 1:
        return _ne(adj[frm][0]) if enhanced else adj[frm][0]
    if size > 0:
        if enhanced and adj[frm][0] < 0:
            return -(adj[frm][0] + 1)
        tied = [0]
        for i in range(1, size):
            if enhanced and adj[frm][i] < 0:
                return -(adj[frm][i] + 1)
            c, best = count[adj[frm][i]], count[adj[frm][tied[0]]]
            if c < best:
                tied = [i]
            elif c == best:
                tied.append(i)
        if len(tied) > 1:
            return adj[frm][tied[int(rng.integers(len(tied)))]]
        return adj[frm][tied[0]]
    return _any_remaining(count, done, rng)


def _any_remaining(count, done, rng):
    """Respaldo: elemento no usado con menos vecinos no usados (`anyRemaining`).

    Recorre los elementos no usados guardando los que empatan con el mínimo
    visto hasta el momento; si hay empate se elige al azar entre ellos.
    """
    remaining = [v for v in range(len(done)) if not done[v]]
    if not remaining:
        return None
    best = remaining[0]
    tied = [best]
    for v in remaining[1:]:
        if count[v] < count[best]:
            best = v
            tied = [v]
        elif count[v] == count[best]:
            tied.append(v)
    if len(tied) > 1:
        return tied[int(rng.integers(len(tied)))]
    return tied[0]


def _edge_build(parent, adj, count, enhanced, rng):
    """Construye un hijo recorriendo el mapa de aristas (`EdgeMap.build`).

    Réplica de Java: el hijo empieza con `parent[0]` y, para cada posición `i`,
    marca como usado el elemento ya colocado y elige el siguiente con
    `_edge_pick`. El hijo se escribe en un array aparte (en Java el "hijo" es el
    propio array del padre, reescrito in situ).

    `done` se crea aquí porque en Java vive dentro del mapa y el constructor de
    copia genera uno nuevo (`deliberately not cloning done`).
    """
    n = len(parent)
    done = [False] * n
    child = np.empty(n, dtype=int)
    child[0] = parent[0]
    for i in range(1, n):
        prev = int(child[i - 1])
        _edge_used(prev, adj, count, done, enhanced)
        nxt = _edge_pick(prev, adj, count, done, rng, enhanced)
        if nxt is None:
            break
        child[i] = nxt
    return child


def _edge_used(element, adj, count, done, enhanced):
    """Marca `element` como usado y lo quita de la lista de cada vecino."""
    for i in range(count[element]):
        nb = adj[element][i]
        _edge_remove(_ne(nb) if enhanced else nb, element, adj, count, enhanced)
    done[element] = True


def _edge_remove(lst, element, adj, count, enhanced):
    """Quita `element` de `adj[lst]` intercambiándolo con el último activo."""
    i = 0
    while _ne(adj[lst][i]) != element:
        i += 1
    count[lst] -= 1
    adj[lst][i] = adj[lst][count[lst]]
