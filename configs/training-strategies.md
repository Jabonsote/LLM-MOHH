# Estrategias de entrenamiento por instancias, para futuros desarrolladores

## Principio

La búsqueda (entrenamiento) es configurable; la **evaluación final (test) siempre
usa el conjunto completo** por defecto, y elegir un subconjunto es explícito
(ids concretos o un número).

Todo vive en `src/mohh/data/dataset_sampling.py`, un único módulo compartido por
cualquier generador (GE, LLaMEA o uno nuevo).

## API declarativa

- `DatasetSelection(mode, fraction, seed)`:
  - `all` (default): el dataset completo.
  - `random`: minibatch aleatorio reproducible de `round(fraction * N)`
    instancias, con semilla fija (el mismo seed da siempre el mismo lote).
  - `incremental`: prefijos anidados que crecen (`incremental_schedule`).
  - `decremental`: prefijos anidados que se reducen (`decremental_schedule`).
- `select_instances(instances, selection)`: devuelve la tupla determinista.
- `generation_batch(instances, selection, generation, rotate=False)`: lote de
  una generación; con `rotate=True` cambia por generación (semilla + índice de
  generación), reproducible al reanudar. Por defecto es fijo.
- `register_selection(name, strategy)`: registra una estrategia nueva. Una
  estrategia es una función `(instances, fraction, seed) -> tuple`; con eso
  basta, no hay que tocar nada más.

Ejemplo de estrategia propia:

```python
from mohh.data.dataset_sampling import register_selection

def stratified(instances, fraction, seed):
    k = max(1, round(fraction * len(instances)))
    return tuple(instances[:: max(1, len(instances) // k)][:k])

register_selection("stratified", stratified)
```

Después `DatasetSelection("stratified", 0.5)` la usa en cualquier generador.

## Defaults

- Entrenamiento: `mode = "all"` (100 % del dataset).
- Test: completo; para reducir, se declara `instance_ids` explícitos o un
  número (las primeras N por orden estable) en la configuración final.

## Cómo lo consume un generador nuevo

1. Declara tus instancias ordenadas en la configuración.
2. Lee `dataset_selection` (o usa `DatasetSelection()` por defecto).
3. Llama `select_instances(instances, selection)` (o `generation_batch` si el
   lote rota por generación) para obtener las instancias efectivas y guárdalas
   en el documento resuelto (reproducibilidad).
4. Construye el problema con el registro `ProblemRegistry` y pasa los problemas
   seleccionados al runner MOEA común (`experiments/moea_runner.py`), que ya
   valida instancias y aplica la misma configuración de MOEA.

Así, añadir otro problema de permutaciones solo requiere implementar el
contrato `Problem` (`problems/contracts.py`) y registrar su builder; el
consumidor hereda todas las estrategias de entrenamiento sin cambios.

## Pendiente de implementar

- Selección por número de instancias en la evaluación final (hoy solo ids).
- Conectar `generation_batch(rotate=...)` al bucle de búsqueda para que el
  lote rote entre generaciones (la función ya existe y está probada).
