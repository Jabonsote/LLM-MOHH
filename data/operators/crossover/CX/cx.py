"""

Cycle Crossover (CX) 

El Cycle Crossover genera soluciones válidas usando ciclos entre los padres. La idea es que cada posición del hijo se copie de uno de los padres siguiendo un patrón cíclico que garantiza que no se repitan nodos.

Primero, se busca el primer índice que aún no ha sido asignado y se inicia un ciclo. Se copia el valor de un padre y luego se busca en el otro padre la posición que contiene ese mismo valor. Este proceso se repite hasta regresar al índice inicial, completando el ciclo.

Cada ciclo se asigna alternando entre los padres: el primer ciclo se copia directamente de los padres, el siguiente se intercambia, y así sucesivamente. De esta manera, los hijos heredan subrutas completas de cada padre, conservando información útil de la solución y asegurando que cada nodo aparezca exactamente una vez.

Esto hace que CX tenga sentido para TSP porque mantiene partes de rutas que ya son buenas, mientras combina la información de ambos padres para explorar nuevas soluciones.

"""
import numpy as np

def cx(parent1, parent2):
    """
    Cycle Crossover (CX) para permutaciones.
    Genera dos hijos intercambiando ciclos de los padres
    manteniendo permutaciones válidas sin duplicados.
    """
    n = len(parent1)
    # Inicializa hijos con -1 (posiciones vacías)
    child1 = np.full(n, -1)
    child2 = np.full(n, -1)

    # Vector para rastrear índices ya visitados
    visited = np.zeros(n, dtype=bool)

    cycle = 0  # Contador de ciclos
    while not visited.all():
        # Comienza un nuevo ciclo desde el primer índice no visitado
        idx = np.where(~visited)[0][0]
        cycle_indices = []

        # Recorrer el ciclo hasta regresar al inicio
        while not visited[idx]:
            visited[idx] = True
            cycle_indices.append(idx)
            # Encuentra el índice correspondiente en el otro padre
            idx = np.where(parent1 == parent2[idx])[0][0]

        # Alterna entre copiar del padre1 o padre2 según el ciclo
        if cycle % 2 == 0:
            for i in cycle_indices:
                child1[i] = parent1[i]
                child2[i] = parent2[i]
        else:
            for i in cycle_indices:
                child1[i] = parent2[i]
                child2[i] = parent1[i]

        cycle += 1

    return child1, child2

