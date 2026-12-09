# Perfil MOEA/D canónico

Este archivo documenta la configuración fija usada por `moead` en búsqueda y
evaluación final cuando el algoritmo se usa como solver común. El JSON
equivalente está en `configs/moead-profile.json`.

| Parámetro | Valor | Significado |
|---|---:|---|
| `mu` | 50 | población de padres mantenida en cada generación |
| `lambda` | 50 | descendientes generados desde los padres |
| `population_size` | 50 | tamaño del poblamiento MOEA/D, igual a `|w|` |
| `elite_size` | 15 | élite conservada en la salida del marco |
| `generations` | 300 | generaciones por ejecución |
| `neighbors` | 10 | vecinos usados en mating local |
| `prob_neighbor_mating` | 0.9 | probabilidad de elegir vecinos |
| `crossover_probability` | 1.0 | cruce siempre activo por defecto |
| `mutation.enabled` | false | mutación apagada por defecto |
| `mutation.probability` | 0.0 | sin mutación mientras esté apagada |
| `final_experiment.n_experiments` | 31 | número de semillas finales |
| `final_experiment.seeds` | 0..30 | mismas 31 semillas reproducibles |

## Defaults de GE y LLM

| Parámetro | Valor | Significado |
|---|---:|---|
| `search_defaults.ge.population_size` | 50 | población GE por defecto |
| `search_defaults.ge.generations` | 30 | generaciones GE por defecto |
| `search_defaults.ge.offspring_size` | 50 | descendientes nuevos por generación |
| `search_defaults.ge.elite_size` | 15 | mejores operadores aislados para representación |
| `search_defaults.llamea.iterations` | 1500 | generaciones LLM por defecto |

Cuando `offspring_size == population_size`, los representantes no quedan en
cero: se aísla una élite de hasta 15 operadores de la población final.

## cardinalidad de pesos y Riesz energy

En MOEA/D cada individuo pertenece a un subproblema asociado a un vector de
peso `w`. Por eso:

$$N = |w| = 50$$

Con Das-Dennis la cardinalidad queda fijada por particiones enteras y puede
cambiar cuando cambia el número de objetivos. La generación por energía de
Riesz permite fijar cualquier cardinalidad arbitraria, en este caso 50, sin
variar al cambiar `n_obj`.

Los pesos se generan con `RieszEnergyReferenceDirectionFactory` con semilla
canónica 1. La energía generalizada usada es:

$$
E(s) = \sum_{i<j} \frac{1}{\|p_i-p_j\|^s}
$$

con `s = 2 * n_obj`, según las pruebas del marco original. Los gradientes se
proyectan al símplex unitario para mantener:

$$w_i \ge 0, \qquad \sum_i w_i = 1$$

## ASF y casos con peso cero

La scalarización usada es ASF/Tchebycheff modificada:

$$g(x,w) = \max_i \frac{|f_i(x) - z_i|}{w_i}$$

Si un componente del peso es cero, se usa el divisor seguro:

$$w_i \leftarrow \max(w_i, 10^{-6})$$

Esto evita divisiones por cero y mantiene estable la actualización vecinal.

## Adaptabilidad y malas prácticas originales

El código Morales revisado tenía estos puntos estructurales:

- `Params` era un singleton global con hipervelores fijos; no permitía inyectar
  una configuración por experimento.
- `evaluation/experiment.py` generaba semillas finales desde `time.time()` y
  incrementos aleatorios, por lo que las 11 corridas no eran reproducibles.
- `algorithms.py` usaba direcciones `uniform` con particiones atadas a `n_obj`,
  lo que impedía fijar una cardinalidad arbitraria `|w|`.
- La mutación quedaba apagada con `MO_MUTATION_BOOL=False`, pero había una
  probabilidad `0.05` separada y difícil de auditar.
- La matriz final podía usar representantes `Best`, `Middle` y `Worst`; eso
  mezclaba el protocolo final con evidencia interna de búsqueda.
- Los parámetros MOEA/D estaban dispersos entre generación, evaluación y
  callbacks, sin un perfil persistente en los artefactos.

El marco actual evita esas prácticas con un perfil centralizado, un registry de
MOEAs sin ciclos de import, `profile_mutation`, `effective_reference_directions`
y persistencia de `moead_profile` en JSON.

## Semillas finales

Las 31 semillas canónicas son:

```text
0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
21, 22, 23, 24, 25, 26, 27, 28, 29, 30
```

Se guardan en los artefactos JSON de búsqueda y evaluación final como:

- `moead_profile`
- `canonical_final_experiment_seeds`

La evaluación final acepta solo el representante `Best`. Los representantes
`Middle` y `Worst` se conservan como evidencia interna de búsqueda, pero ya no
forman parte de la matriz final.
