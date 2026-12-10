"""
You must design and implement your own mutation operator for permuta-
tions. The operator must preserve the feasibility of the permutation. Some

possible ideas for your operator are: swapping, inversion, insertion, scrambling, or anovel combination.


En algoritmos genéticos para problemas de permutación como el TSP, necesitamos operadores que modifiquen ligeramente las rutas sin romper su validez (i.e, sin repetir nodos).
Inversion Mutation

Esta mutación selecciona un segmento de la ruta y lo invierte.

    Mantiene todos los nodos, pero cambia el orden.
    Permite explorar nuevas rutas que podrían ser más cortas.
    Es útil para explorar el espacio de soluciones sin perder la estructura de la ruta.
Siempre que cada ruta sea válida (Hamiltoniana).


"""

import numpy as np

def inversion_mutation(perm):
    # Selecciona dos índices aleatorios distintos y los ordena
    i, j = sorted(np.random.choice(len(perm), 2, replace=False))
    # Invierte el segmento de la permutación entre los índices seleccionados
    perm[i:j] = perm[i:j][::-1]
    # Devuelve la permutación modificada
    return perm
