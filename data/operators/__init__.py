"""Operadores de permutación del proyecto (funciones puras sobre arrays numpy).

Contrato (AGENTS.md):
    pmx(p1, p2) -> (c1, c2)            partially-mapped crossover
    cx(p1, p2)  -> (c1, c2)            cycle crossover
    inversion_mutation(perm) -> perm   mutación por inversión

Estos operadores NO dependen de pymoo. Los wrappers para usarlos dentro de un
MOEA de pymoo están en `instances/build/operators.py`. Para agregar un operador
nuevo: crear su módulo aquí (función pura) y registrar su wrapper en el
catálogo de `instances/build/operators.py`.
"""