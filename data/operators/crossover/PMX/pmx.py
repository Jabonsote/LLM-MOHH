"""

PMX (Partially Mapped Crossover)

La idea es combinar dos padres para generar hijos que conserven estructuras válidas de ruta, evitando duplicados de nodos.

Primero, se seleccionan dos puntos de corte aleatorios y se intercambia el segmento central entre los padres. Luego, los valores faltantes se rellenan siguiendo el mapeo de PMX, de manera que cada nodo aparezca exactamente una vez en cada hijo. Esto asegura que las rutas generadas sean válidas y puedan ser evaluadas directamente con la función de fitness.

El PMX es importante porque permite combinar características de ambos padres sin violar la restricción Hamiltoniana del TSP, manteniendo diversidad genética y generando soluciones potencialmente mejores para el algoritmo genético.

"""

import numpy as np

def pmx(parent1, parent2):
    """
    Partially Mapped Crossover (PMX) para permutaciones.
    Genera dos hijos intercambiando segmentos de los padres
    y manteniendo permutaciones válidas sin duplicados.
    """
    n = len(parent1)
    # Inicializa hijos con -1, indicando posiciones vacías
    c1, c2 = np.full(n, -1), np.full(n, -1)

    # Selecciona dos puntos de corte aleatorios y ordenados
    i, j = sorted(np.random.choice(n, 2, replace=False))
    # Copia el segmento central de un padre al otro hijo
    c1[i:j], c2[i:j] = parent2[i:j], parent1[i:j]

    # Función interna para rellenar las posiciones vacías
    def fill(child, parent):
        for k in range(n):
            if child[k] == -1:          # Si la posición está vacía
                v = parent[k]           # Tomar valor del padre correspondiente
                # Evitar duplicados siguiendo el mapeo de PMX
                while v in child:
                    v = parent[np.where(child == v)[0][0]]
                child[k] = v           # Asignar el valor al hijo

    # Rellenar ambos hijos usando el mapeo del padre opuesto
    fill(c1, parent1)
    fill(c2, parent2)

    return c1, c2

