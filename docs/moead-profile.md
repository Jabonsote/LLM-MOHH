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
