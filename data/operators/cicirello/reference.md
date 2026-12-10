# `instances/operators/cicirello` — operadores de permutación (Chips-n-Salsa)

Ports en Python de las familias de operadores para permutaciones de
**Vincent A. Cicirello**, listos para usarse como *operadores de variación*
(sampling / crossover / mutation) en los MOEAs de pymoo sobre **mQAP** y
**mTSP/mVRP**.

---

## 1. Fuentes y licencia

| pieza | proyecto | qué aporta |
|---|---|---|
| Operadores | **Chips-n-Salsa** — <https://github.com/cicirello/Chips-n-Salsa> (`src/main/java/org/cicirello/search/operators/permutations`) | Los 30 operadores (12 cruces + 18 mutaciones) que aquí se portan. |
| Primitivas | **JavaPermutationTools** — <https://github.com/cicirello/JavaPermutationTools> | `Permutation`: `swap`, `reverse`, `removeAndInsert`, `cycle`, `scramble`, `swapBlocks`, `rotate`, `getInverse`. |
| Índices y muestreo | **ρμ (rho-mu)** — <https://github.com/cicirello/rho-mu> (`RandomIndexer`, `RandomSampler`) | Sorteo uniforme de pares, tríplas, pares/tríplas "en ventana" y muestreo sin repetición. |

Los tres proyectos son **GPL-3.0**. Aquí se usan **como especificación del
algoritmo**: el código de este paquete es una reimplementación Python original,
no una traducción literal ni un copiado del código Java. Si en algún momento
se distribuyera este repo como software con licencia copyleft, habría que
revisar la compatibilidad GPL con la librería original (o reescribir los
algoritmos desde el artículo, como se hizo aquí).

Referencias bibliográficas:

- V. A. Cicirello. *Chips-n-Salsa: A fork of the MAOS-TaSSMA evolutionary
  optimization library, focusing on permutation optimization and multi-objective
  variants.* 2023. <https://chips-n-salsa.cicirello.org/>
- V. A. Cicirello. *Cicirello2017pm — Permutation mutation with a distribution
  of cycle lengths biased toward shorter cycles.* Congress on Evolutionary
  Computation (CEC) 2017. <https://www.cicirello.org/publications/cicirello2017pm.html>
- V. A. Cicirello. *Window-Limited Permutation Mutation Operators.* Congress on
  Evolutionary Computation (CEC) 2014. <https://www.cicirello.org/publications/cicirello2014bict.html>
- V. A. Cicirello. *ρμ: A Java library of randomization enhancements and other
  math utilities.* 2018-2024. <https://www.cicirello.org/publications/rho-mu.html>
- V. A. Cicirello. *Mutation Operators with Complexity Bounds and Guarantees
  (and a Java library of fast implementations).* IPDPS 2020.
  <https://www.cicirello.org/publications/cicirello2020ipdps.html>

---

## 2. Módulos

| módulo | contenido |
|---|---|
| `primitives.py` | Port de `Permutation` (JPT): `swap`, `reverse`, `remove_and_insert`, `remove_and_insert_block`, `cycle`, `scramble_range`, `scramble_indexes`, `swap_blocks`, `rotate`, `get_inverse`. |
| `rng.py` | Port de `RandomIndexer` / `RandomSampler` (ρμ): `next_int`, `next_int_pair`, `next_int_triple`, `next_windowed_int_pair`, `next_sorted_windowed_int_pair/triple`, `sample`, `sample_proportion`, `array_mask`. |
| `mutation.py` | 18 mutaciones: `swap_mutation`, `adjacent_swap`, `insertion`, `reversal`, `rotation`, `scramble`, `uniform_scramble`, `cycle`, `cycle_alpha`, `block_move`, `block_interchange`, `two_change`, `three_opt`, `window_swap`, `window_insertion`, `window_reversal`, `window_scramble`, `window_block_move`. |
| `crossover.py` | 12 cruces: `order_crossover`, `non_wrapping_order_crossover`, `order_crossover_two`, `uniform_order_based_crossover`, `partially_matched_crossover`, `uniform_partially_matched_crossover`, `position_based_crossover`, `cycle_crossover`, `precedence_preservative_crossover`, `uniform_precedence_preservative_crossover`, `edge_recombination`, `enhanced_edge_recombination`. |

**Contrato**: las mutaciones reciben `(perm, rng, **params)`, mutan `perm` **in
situ** y lo devuelven; los cruces reciben `(p1, p2, rng, **params)` y devuelven
`(c1, c2)`. `rng` es cualquier objeto con la API de `numpy.random.Generator`
(`integers`, `random`, `permutation`, `shuffle`, `choice`).

Uso directo (sin pymoo):

```python
import numpy as np
from instances.operators.cicirello import mutation, crossover

rng = np.random.default_rng(42)
perm = rng.permutation(20)
hijo = mutation.window_swap(perm.copy(), rng, window=5)
c1, c2 = crossover.edge_recombination(p1, p2, rng)
```

---

## 3. Nombres en el catálogo de pymoo

Registro en `instances/build/operators.py` con
`@register_operator(categoría, nombre)`. Los wrappers son
`CicirelloCrossover` / `CicirelloMutation`, que usan el `random_state` que pymoo
pasa a `_do` (no `np.random` global), de modo que la semilla del runner se
propaga igual que en el resto de operadores.

### crossovers

| nombre | función | parámetros extra |
|---|---|---|
| `nwox` | `non_wrapping_order_crossover` | — |
| `ox2` | `order_crossover_two` | `u` (0.5) |
| `uobx` | `uniform_order_based_crossover` | `u` (0.5) |
| `pbx` | `position_based_crossover` | — |
| `ppx` | `precedence_preservative_crossover` | — |
| `uppx` | `uniform_precedence_preservative_crossover` | `u` (0.5) |
| `upmx` | `uniform_partially_matched_crossover` | `u` (1/3) |
| `edge` | `edge_recombination` (ERX) | — |
| `ero` | `enhanced_edge_recombination` (EERX) | — |
| `pmx_cns` | `partially_matched_crossover` | — |
| `cx_cns` | `cycle_crossover` | — |

No se registran tres duplicados: `ox` (OrderCrossover de pymoo) ya es el
algoritmo de Cicirello; el `pmx` y el `cx` del repo son *otros* algoritmos que
comparten nombre, por eso los ports van como `pmx_cns` y `cx_cns`.

### mutations

| nombre | función | parámetros extra |
|---|---|---|
| `adjacent_swap` | `adjacent_swap` | — |
| `insertion` | `insertion` | — |
| `reversal` | `reversal` | — |
| `rotation` | `rotation` | — |
| `scramble` | `scramble` | — |
| `uniform_scramble` | `uniform_scramble` | `u` (0.5), `guarantee_change` (False) |
| `cycle` | `cycle` | `kmax` (4) |
| `cycle_alpha` | `cycle_alpha` | `alpha` (0.5) |
| `block_move` | `block_move` | — |
| `block_interchange` | `block_interchange` | — |
| `two_change` | `two_change` | — |
| `three_opt` | `three_opt` | — |
| `window_swap` | `window_swap` | `window` (10) |
| `window_insertion` | `window_insertion` | `window` (10) |
| `window_reversal` | `window_reversal` | `window` (10) |
| `window_scramble` | `window_scramble` | `window` (10) |
| `window_block_move` | `window_block_move` | `window` (10) |

Igual que en Java: `swap_mutation` no se registra porque el `swap` del repo ya
hace exactamente lo mismo (intercambiar dos posiciones).

Ejemplo en un config:

```json
"operators": {
  "sampling": "permutation",
  "crossover": "ero",
  "mutation": {"name": "window_insertion", "window": 3}
}
```

---

## 4. Detalles algorítmicos que importan (y que se_room para no perderlos)

Estos puntos son los que separan un port fiel de uno "que se parece"; todos
están comprobados contra el JAR (ver §5).

- **`next_int_pair` / `next_int_triple`** deben ser uniformes sobre los pares y
  tríplas **ordenados** (`n(n-1)` y `n(n-1)(n-2)` resultados). Un
  `rng.choice(range(n), 2, replace=False)` NO lo es: el sesgo es de orden
  `n`. Se resuelven por remuestreo del último índice.
- **`nextWindowedIntPair`** es una **biyección** de dos sorteos sobre los
  `w(2n-w-1)` pares ordenados con `|i-j| <= w`: los dos sentidos `(i,j)` y
  `(j,i)` son igual de probables y el resultado **no viene ordenado**. Por eso
  `window_insertion` (`removeAndInsert(i,j)`) no puede ordenar el par.
  Con `w >= n-1` delega en `nextIntPair`.
- **`cycle_alpha`**: el tamaño del ciclo sale de
  `k = (int)(log(1 - u·(1 - α^(n-1))) / log(α)) + 2`, recortado a `n`; con
  `α = 0.5` da `P(k=m) = 2^-(m-1)`, o sea la mitad de los ciclos son de 2
  elementos. `k >= 2` siempre, así que la mutación nunca es un no-op.
- **`cycle`**: `k = 2 + nextInt(min(kmax, n) - 1)`, es decir `k` entre 2 y
  `min(kmax, n)`; nunca sortea `k = 1`.
- **`uniform_scramble`**: cada posición entra en el subconjunto con prob. `u`;
  si `guarantee_change` y el subconjunto sale de menos de 2 elementos, Java
  sustituye por `nextIntPair(n)` (que sí cambia siempre).
- **`two_change`** exige `n >= 4` e invierte un tramo de longitud ≥ 2
  (`b = a + 1 + nextInt(n-3)`); con `n < 4` no hace nada.
- **`three_opt`** exige `n >= 5` y para `n == 4` delega en el 2-opt; con
  `n < 4` no hace nada. Los 3 índices van **ordenados**
  (`nextSortedIntTriple`) porque el movimiento resta el primero.
- **EDGE / EERX**: el grafo de vecinos se construye con `count` y **trampa de
  signos** (`-(v+1)`); en EERX el orden de los dos vecinos se elige al azar
  (`if (nextBoolean())` sobre el booleano), lo que hace que la orientación de
  las aristas sea una decisión aleatoria por vértice. El hijo se construye
  desde un nodo inicial sorteado, recorriendo vecinos **no visitados** y, cuando
  se acaban, reiniciando por el visitado más cercano con la arista que más se ha
  usado (EERX) o la primera disponible (ERX). Cada hijo lleva **su propio**
  `visited`, y el mapa se clona por hijo.
- **`sample`** de ρμ tiene tres modos (inserción, "pool", depósito) y sólo el
  de inserción devuelve el resultado **ordenado**; el resto va barajado si `k>2`.
  Los operadores que dependen del orden (p. ej. `uniform_scramble`) usan el
  subconjunto, no su orden.

---

## 5. Validación contra Java

No se validó "a ojo": se comparó contra la implementación real.

- **Oráculo**: `chips-n-salsa-7.0.2` + `jpt-6.0.0` + `rho-mu-4.2.1` + `core-2.7.1`
  (Java 21). Para cada operador se sortean miles de permutaciones hijo
  (padres fijos por un LCG determinista) y se compara el **histograma de hijos**
  con el de Python: mismo soporte y TVD por debajo del ruido de muestreo
  multinomial esperado.
- **Barridos que quedaron en verde** (`REVISAR: 0`): `n` de 4 a 12,
  `guaranteeChange` true/false, ventanas 1, 2, 3, 4, 5 y la de por defecto, con
  `edge`/`ero` incluidos (los que más quebran la cabeza).
- **Vectores de regresión en el repo**: `tests/test_operators_cicirello.py`
  fija los hijos **exactos** de `chips-n-salsa-7.0.2` para seis parejas de padres
  donde el soporte del cruce EDGE/EERX es enumerable (el grafo unión forma un
  solo ciclo, así que los hijos son rotaciones). Es lo que ata el port al
  comportamiento real si alguien "optimiza" una línea.
- **Resto de pruebas**: validez de permutación en todos los operadores para
  varios `n` y semillas, invariantes (ventana, orden, unicidad, cambio
  garantizado), uniformidad de los sorteos de pares/tríplas, catálogo del
  registry y wrappers pymoo (formas, validez y reproducibilidad por semilla).

Comando:

```bash
python -m pytest tests/test_operators_cicirello.py -q
```