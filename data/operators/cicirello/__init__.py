"""Operadores de permutación portados de **Chips-n-Salsa**.

Paquete nuevo (no modifica los operadores previos del repo): reúne en Python
las familias de operadores para permutaciones de Vincent A. Cicirello, para
poder usarlas como *operadores de variación* en los MOEAs de pymoo sobre mQAP y
mTSP/mVRP.

Fuente (Java, GPL-3.0 — usada aquí como **especificación del algoritmo**; el
código de este paquete es una reimplementación Python original, no una traducción
lineal):

* Chips-n-Salsa — implementación Java de referencia de los operadores:
  https://github.com/cicirello/Chips-n-Salsa/tree/master/src/main/java/org/cicirello/search/operators/permutations
* JavaPermutationTools (JPT) — primitivas de permutación (`Permutation`):
  https://github.com/cicirello/JavaPermutationTools
* ρμ (rho-mu) — muestreo de índices e índices "en ventana" (`RandomIndexer`,
  `RandomSampler`): https://github.com/cicirello/rho-mu

Módulos
-------
`primitives`  port de `Permutation` (swap, reverse, removeAndInsert, cycle,
              scramble, swapBlocks, rotate, getInverse).
`rng`         port de `RandomIndexer`/`RandomSampler` (pares, triplas, ventana,
              muestreo con inserción, máscara por proporción).
`mutation`    18 mutaciones de permutación.
`crossover`   12 cruces de permutación.

Uso directo (funciones puras, sin pymoo)::

    import numpy as np
    from instances.operators.cicirello import mutation, crossover

    rng = np.random.default_rng(42)
    perm = rng.permutation(20)
    hijo = mutation.window_swap(perm.copy(), rng, window=5)

    c1, c2 = crossover.edge_recombination(p1, p2, rng)

Uso dentro de pymoo: los nombres están registrados en el catálogo de
`instances/build/operators.py` (ver `resolve_operator("mutation", "cycle")`).
Todas las funciones aceptan `rng` explícito (un `numpy.random.Generator`), lo
que hace los experimentos reproducibles sin tocar la semilla global.

Referencias, tabla de equivalencia con los nombres de Java, parámetros de cada
operador y detalles de la validación contra el JAR oficial:
`instances/operators/cicirello/reference.md`.

Referencias de la literatura (para la tesis)
--------------------------------------------
* V. A. Cicirello. *A Survey and Analysis of Evolutionary Operators for
  Permutations*. Proc. 15th Int. Joint Conf. on Computational Intelligence
  (ECTA 2023), pp. 288-299. doi:10.5220/0012204900003595 — clasifica cada cruce
  por la estructura que preserva y cada mutación por el vecindario que genera.
* V. A. Cicirello. *On Fitness Landscape Analysis of Permutation Problems: From
  Distance Metrics to Mutation Operator Selection*. Mobile Networks and
  Applications 28(2):507-517, 2023. doi:10.1007/s11036-022-02060-z
  (preprint arXiv:2208.11188) — guía de elección de mutación.
* V. A. Cicirello. *Cycle Mutation: Evolving Permutations with Randomly
  Reconfigured Cycle Operators*. 2022 — base de `cycle` y `cycle_alpha`.
* D. Whitley, T. Starkweather, D. Fuquay. *Scheduling Problems and Traveling
  Salesmen: The Genetic Edge Recombination Operator*. Proc. ICGA 1989, pp.
  133-140 — origen de `edge`.
* K. Starkweather, M. McCannon, D. Whitley. *A comparative study of genetic
  recombination operators for the Traveling Salesman Problem*. Journal of Heuristics
  2(2):99-117, 1996 — origen de `ero`.
* B. Bui, B. McKay. *A new genetic recombination operator for the traveling
  salesman problem*. Complex Systems 8(6):537-566, 1994 — origen de `pbx`.
* P. Poonen, I. H. Teh. *Uniform order based crossover*. Theor. Comput. Sci.
  129:369-386, 1991 — origen de `uobx`.
* I. Whitley, T. Starkweather, D. Fuquay, J. Howell. *Genetic algorithm
  optimizations for the traveling salesman problem*. Proc. 6th IEEE Symposium on
  Parallel Processing for Applications, 1995, pp. 472-479 — origen de `ppx`.
* M. G. De Jong, J. J. De Jong. *A simple stochastic global search method for
  the traveling salesman problem*. Parallel Computing 7(2):191-212, 1987.
* R. M. Karp. *Mapping, randomization, and optimization: a framework for
  genetic algorithms*. Communications of the ACM 36(2):223-232, 1993.
"""
from instances.operators.cicirello import crossover, mutation, primitives, rng

__all__ = ["crossover", "mutation", "primitives", "rng"]