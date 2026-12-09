# Morales vs LLM-MOHH — revisión línea por línea

Este documento compara el repositorio de referencia:

```text
https://github.com/AdrianMP1/MOHH-Specialized-Operators
commit: e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1
```

con este repo (`LLM-MOHH`). La comparación incluye el proceso GE, el fitness usado
por LLaMEA, la evaluación final, los archivos `.pof`, la contabilidad de tokens y
las configuraciones de modelos para una A10.

## 1. Marco GE común entre MOHH y Morales

### 1.1 Secuencia principal de generaciones

Morales (`src/mohh/generation/algorithm/hyperheuristic.py`, líneas 382-470):

```python
self.population.initialize_population(self.population_size)
self.evaluation_step()
scores = self.compute_metrics()

population_saver.save_population(self.population, generation=0)
population_saver.save_consolidated_fronts(self.instances, generation=0)

for gen in range(1, self.num_generations + 1):
    self.evolutionary_step(scores)
    self.evaluation_step()
    scores = self.compute_metrics()
    population_saver.save_population(self.population, generation=gen - 1)
    population_saver.save_consolidated_fronts(self.instances, generation=gen)
    scores = self.replace_step(scores)
    population_saver.save_population(self.population, generation=gen)
```

LLM-MOHH (`src/mohh/search/ge/search.py`):

```python
population = initialize(...)
population, evaluations = _evaluate(population, evaluate)
...
for generation in range(start_generation, config.generations):
    parents, children = generate_offspring(...)
    evaluated_cohort, evaluated_count = _evaluate((*population, *children), evaluate)
    evaluated_parents = evaluated_cohort[: len(population)]
    evaluated_children = evaluated_cohort[len(population) :]
    population = replace(evaluated_parents, evaluated_children)
    evaluations += evaluated_count
```

Verificación line-by-line:

- Morales: generación 0 inicial -> evaluar -> métricas -> guardar.
- LLM-MOHH: generación 0 inicial -> evaluar -> snapshot.
- Morales: cada generación crea descendientes, evalúa solo no-evaluados, mide,
  guarda población/offspring/consolidados, reemplaza.
- LLM-MOHH: cada generación crea descendientes, envía cohorte `padres + hijos` al
  evaluator común, reemplaza por elitismo, guarda snapshot por generación.

La lógica es la misma en orden: evaluar nuevos operadores, reemplazar con
elitismo, conservar población ordenada por fitness. La diferencia es que LLM-MOHH
no guarda archivos de generación Morales-style; persiste artefactos propios.

### 1.2 Selección por torneo

Morales (`src/mohh/generation/operators/selection.py`, líneas 15-38 y 59-80):

```python
def __call__(self, population, scores):
    indices = []
    parents = []

    while len(parents) < self.num_parents:
        selected, index = self.run(population, scores)
        if index in indices:
            continue
        indices.append(index)
        parents.append(selected)

    return parents, indices

class Tournament(Selection):
    def run(self, population, scores):
        selected_candidates = random.sample(list(enumerate(population)), self.sample_size)
        indices, candidates = list(zip(*selected_candidates))
        candidates_scores = [scores[i] for i in indices]
        winner_index = candidates_scores.index(min(candidates_scores))
        return candidates[winner_index], indices[winner_index]
```

LLM-MOHH (`src/mohh/search/ge/core.py`):

```python
def tournament(population, *, size, rng):
    indexes = rng.choice(len(population), size=size, replace=False)
    candidates = [population[int(index)] for index in indexes]
    return min(candidates, key=_fitness_key)

def tournament_pair(population, *, size, rng):
    first = tournament(population, size=size, rng=rng)
    remaining = tuple(
        item for item in population if item.candidate_id != first.candidate_id
    )
    second = tournament(remaining, size=min(size, len(remaining)), rng=rng)
    return first, second
```

Diferencia verificada:

- Morales evita padres duplicados rechazando el mismo índice después de un
  torneo sobre toda la población.
- LLM-MOHH evita padres duplicados excluyendo explícitamente el primer padre del
  segundo torneo.
- El ganador de cada torneo es el menor fitness. En Morales usa `index(min(...))`;
  en LLM-MOHH usa `min(..., key=_fitness_key)`. Para ties, la elección depende del
  orden del muestreo, pero la semántica de "menor fitness es mejor" coincide.
- El consumo de RNG es distinto porque Morales puede reintentar el segundo torneo
  si repite índice, mientras LLM-MOHH siempre elimina al primer padre antes del
  segundo torneo.

Tests existentes y nuevos:

```bash
MORALES_REFERENCE_ROOT=/tmp/opencode/mohh-reference uv run pytest -q \
  tests/test_morales_ge_selection_replacement_differential.py
uv run pytest -q tests/test_common_framework_line_by_line.py
```

### 1.3 Reemplazo con elitismo

Morales (`hyperheuristic.py`, líneas 337-380):

```python
elitism_size = len(population) - len(offspring)

paired_population = list(zip(population, scores[:len(population)]))
paired_offspring = list(zip(offspring, scores[len(population):]))

sorted_population = sorted(paired_population, key=lambda x: x[1])
preserved_population = sorted_population[:elitism_size]
preserved_population.extend(paired_offspring)

final_pairs = sorted(preserved_population, key=lambda x: x[1])

new_population = [ind for ind, _ in final_pairs]
scores = [score for _, score in final_pairs]
```

LLM-MOHH (`src/mohh/search/ge/core.py`):

```python
def replace(parents, children):
    if len(children) > len(parents):
        raise ValueError("children cannot exceed parent population size")
    survivors = sorted(parents, key=_fitness_key)[: len(parents) - len(children)]
    return tuple(sorted((*survivors, *children), key=_fitness_key))
```

Verificación:

- `elitism_size = len(parents) - len(children)`.
- Se conservan los mejores padres.
- Se añaden todos los hijos.
- La población final se ordena por fitness ascendente.

Diferencia menor: Morales usa listas mutables; LLM-MOHH usa tuplas inmutables.
El resultado científico es equivalente.

### 1.4 Evaluación de operadores GE

Morales (`hyperheuristic.py`, líneas 104-161):

```python
for individual in pbar:
    solver = MOSolver(seed=self.seed)
    solver.load_operator("operator_template", "HH_Operator",
                         operator=individual.phenotype,
                         solution_type=self.solution_type,
                         prob=self.mo_cross_prob)
    solver.load_operator("mutation", "NullMutation")

    for instance in self.instances:
        solver.load_instance(instance)
        solver.start_model(model_name=self.mo_model_name)
        results = solver.solve_instance()
        pareto_set, pareto_front = results[:2]
        weak_non_dominated, unique_solutions, strong_non_dominated = results[2:]

        individual.pareto_sets[instance_name] = pareto_set
        individual.pareto_fronts[instance_name] = pareto_front
        ...
        instance.non_dominated_front = instance.non_dominated_front.union(...)
```

LLM-MOHH (`src/mohh/search/ge/_evaluator_candidates.py` y
`src/mohh/evaluation/permutation.py`):

```python
def pending_results(population, genomes, instances, context, run_moea, registry):
    pending = []
    identities = {}
    for item in population:
        candidate_id = item.candidate_id
        cached = genomes.get(candidate_id)
        if cached is not None:
            if cached != item.genome:
                raise ValueError("candidate identity was reused for another genome")
            continue
        operator = interpret_permutation(item.mapping.phenotype, registry).implementation
        pending.append(
            evaluate_permutation_operator(
                candidate_id, operator, instances, context, run_moea
            )
        )
        identities[candidate_id] = item.genome
    return pending, identities
```

```python
def evaluate_permutation_operator(candidate_id, operator, instances, context, run_moea):
    ...
    for instance_id in context.instance_ids:
        seed = context.seed_for_instance(instance_id)
        result = selected_runner(operator, instances[instance_id], seed)
        fronts[instance_id] = result.front
        instance_results[instance_id] = CandidateInstanceResult(...)
        evaluations += result.evaluations
```

Verificación:

- Morales evalúa solo individuos no-evaluados usando `individual.evaluated`.
- LLM-MOHH evalúa solo candidatos no-vistos usando caché `genomes`.
- Ambos recorren todas las instancias del contexto.
- Ambos guardan el frente pareto por instancia.
- Ambos acumulan frentes consolidados históricos.
- Ambos cuentan evaluaciones objetivo reales del MOEA.

### 1.5 Métricas, nadir, hipervolumen y ranking

Morales (`hyperheuristic.py`, líneas 163-273):

```python
instance.fronts = non_dominated_sorting_vectorized(instance.non_dominated_front)
instance.non_dominated_front = set(instance.fronts[0])
instance.nadir_point = compute_nadir_point(instance.non_dominated_front)

if instance.previous_nadir_point != instance.nadir_point:
    for individual in self.population.evaluated():
        individual.hypervolumes[instance_name] = compute_hypervolume(
            instance.nadir_point,
            individual.pareto_fronts[instance_name],
        )

for individual in self.population.non_evaluated():
    individual.hypervolumes[instance_name] = compute_hypervolume(...)

ranks = compute_rank(self.population.get_hypervolumes(instance_name))
for j, individual in enumerate(self.population.individuals):
    individual.fitness_values[instance_name] = ranks[j]
    fitness_values[j][i] = ranks[j]

scores = [sum(fitness_values[i]) / len(self.instances)
          for i in range(len(self.population.individuals))]
```

Morales `compute_rank`
(`src/mohh/generation/utilities/algorithm/HH_auxiliars.py`):

```python
sorted_values = sorted(hypervolumes, reverse=True)

ranks = dict()
for i, value in enumerate(sorted_values):
    temp = ranks.get(value, [])
    temp.append(i + 1)
    ranks[value] = temp

average_ranks = {value: sum(rank) / len(rank) for value, rank in ranks.items()}
ranked_values = [average_ranks[value] for value in hypervolumes]
```

LLM-MOHH (`src/mohh/ranking/historical.py`):

```python
def _per_instance_values(archives, cohort_ids):
    ranks, hypervolumes, nadirs = {}, {}, {}
    for instance, archive in archives.items():
        values = {
            candidate: hypervolume(archive.fronts[candidate], archive.nadir)
            for candidate in cohort_ids
        }
        hypervolumes[instance] = values
        ranks[instance] = dict(
            zip(values, descending_positions(tuple(values.values())), strict=True)
        )
        nadirs[instance] = archive.nadir
    return ranks, hypervolumes, nadirs
```

```python
def rank_archives(context, archives, cohort_ids):
    ...
    fitness = {
        candidate: sum(ranks[instance][candidate] for instance in context.instance_ids)
        / len(context.instance_ids)
        for candidate in candidates
    }
```

Verificación:

- Morales calcula nadir del frente consolidado no dominado.
- LLM-MOHH guarda archive por instancia y calcula nadir de frentes consolidados.
- Morales ordena hipervolumes descendente y asigna ranks promedio con empates.
- LLM-MOHH usa `descending_positions`, que asigna ranks one-based promedio con
  empates. La semántica coincide.
- Ambos promedian ranks por instancia para obtener fitness global.

Diferencia importante:

- Morales soporta `OPTIMIZATION_KIND` para maximizar o minimizar mediante `sign`.
- LLM-MOHH usa minimización: fitness más bajo es mejor y nadir es el máximo
  por coordenada. Para maximización pura se necesitaría transformar el signo de
  objetivos antes de este marco.

### 1.6 Variation operators GE

Morales usa `KPointCrossover` y `BitFlipMutation` en la generación GE.

LLM-MOHH tiene dos perfiles:

```python
VARIATION_PROFILES = frozenset({"modern", "morales-operator-distributions-v1"})
```

Con `variation_profile="morales-operator-distributions-v1"`, usa
`src/mohh/search/ge/morales_variation.py`:

```python
bit_flip_mutation(genome, probability=mutation_probability, rng=rng, codon_max=codon_values - 1)
k_point_crossover(parent0, parent1, used_codons, rng=random.Random(crossover_seed))
```

Tests diferenciales con checkout pinned verifican que el perfil opt-in coincide
con las funciones originales:

```bash
MORALES_REFERENCE_ROOT=/tmp/opencode/mohh-reference uv run pytest -q \
  tests/test_morales_ge_variation_differential.py \
  tests/test_morales_mapper_differential.py
```

Diferencia:

- El perfil `modern` es una variante propia de este repo.
- El perfil `morales-operator-distributions-v1` es opt-in y reproduce las
  funciones de Morales para crossover/mutation.

## 2. Fitness común para GE y LLaMEA

### 2.1 GE usa el marco común

`src/mohh/search/ge/historical_evaluator.py`:

```python
self._ledger = HistoricalRankingLedger(context)

def __call__(self, population):
    validate_population(population)
    pending, identities = pending_results(...)
    cohort = tuple(item.candidate_id for item in population)
    if pending:
        self._publish(pending, identities, cohort)
    elif cohort != self._caches.active_cohort:
        self._rank_active(cohort)
    return self._fitness_values(population)
```

`src/mohh/search/ge/_evaluator_publish.py`:

```python
ranking = ledger.publish(tuple(pending), active_cohort)
```

### 2.2 LLaMEA usa exactamente el mismo marco

`src/mohh/search/llamea/evaluation.py`:

```python
self._ledger = HistoricalRankingLedger(context)

def __call__(self, cohort):
    candidate_ids = validated_candidate_ids(cohort)
    results = tuple(
        self._evaluate(subject)
        for subject in cohort
        if not self._ledger.contains(subject.candidate_id)
    )
    snapshot = publish_cohort(
        self._ledger, cohort, results, candidate_ids, ...
    )
    return tuple(snapshot.fitness[candidate_id] for candidate_id in candidate_ids)
```

`src/mohh/search/llamea/_evaluation_runner.py`:

```python
def evaluate_subject(subject, parse, instances, context, run_moea):
    return evaluate_permutation_operator(
        subject.candidate_id,
        parse(subject.candidate),
        instances,
        context,
        run_moea,
    )
```

`src/mohh/search/llamea/_evaluation_publish.py`:

```python
snapshot = ledger.publish(results, candidate_ids)
```

Verificación:

- GE y LLaMEA usan `evaluate_permutation_operator`.
- GE y LLaMEA usan `HistoricalRankingLedger`.
- GE y LLaMEA publican frentes históricos y ranken cohortes activas con
  `rank_archives`.
- GE y LLaMEA exponen `objective_evaluations` del mismo modo.

Test nuevo:

```bash
uv run pytest -q tests/test_llamea_common_evaluation_fitness.py
uv run pytest -q tests/test_common_framework_line_by_line.py
```

El nuevo test compara con múltiples candidatos:

- fitness GE vs fitness LLaMEA bajo el mismo contexto y mismos frentes;
- `instance_ranks` idénticos;
- `instance_hypervolumes` idénticos;
- `instance_nadirs` idénticos;
- `objective_evaluations` idénticos.

## 3. Evaluación final común y exacta

### 3.1 Consolidado, normalización y HV

Morales (`src/mohh/evaluation/experiment.py`):

```python
consolidated[label] = consolidated[label].union(...)
best_front = non_dominated_sorting_vectorized(consolidated[label])[0]
best_front = comprobate(best_front, consolidated[label])

min_val, max_val = np.min(best_front, axis=0), np.max(best_front, axis=0)
boundaries[label] = [min_val, max_val]
best_fronts_norm[label] = normalize_values(best_front, min_val, max_val)

nadir_point = np.array([1.1, 1.1])
hv = compute_hypervolume(nadir_point, normalize_values(front, boundaries[label]))
```

LLM-MOHH usa:

- `src/mohh/evaluation/final.py` para frames;
- `src/mohh/evaluation/_final_scaling.py` para bounds/frentes normalizados;
- `src/mohh/evaluation/final_fronts.py` para `reference_hv_frame`, replicando el
  `comprobate` de Morales;
- `src/mohh/evaluation/_final_scoring.py` para HV con `FINAL_REFERENCE`;
- `src/mohh/evaluation/final_medians.py` para selección de medianos.

El test diferencial con el checkout pinned verifica los frames finales:

```bash
MORALES_REFERENCE_ROOT=/tmp/opencode/mohh-reference uv run pytest -q \
  tests/test_morales_final_differential.py
```

### 3.2 Mediana por experimento

Morales (`experiment.py`, líneas 416-434):

```python
median_indx = int(np.argsort(column_data)[len(column_data) // 2]) + 1
median_front = fronts_model_level[evals][model_operators][f"Experiment {median_indx:03d}"]
median_front_norm = normalize_values(median_front, boundaries[evals])
```

LLM-MOHH selecciona medianos en `final_medians.py` usando el mismo índice de
orden y las mismas observaciones agrupadas por candidato/evaluator/config. El
test diferencial de empates cubre esta regla:

```bash
MORALES_REFERENCE_ROOT=/tmp/opencode/mohh-reference uv run pytest -q \
  tests/test_morales_final_differential.py
```

### 3.3 POF en Morales

Morales (`experiment.py`, líneas 176-198):

```python
N, M = front.shape
with open(file_path, "w") as file:
    file.write(f"# {N} {M}\n")
    for row in front:
        formatted_point = " ".join(f"{num:1.6e}" for num in row)
        file.write(f"{formatted_point}\n")
```

Morales escribe:

```text
front_save_path/<model_operators>.pof
front_save_path/<model_operators>_norm.pof
front_save_path/best_front_consolidated.pof
front_save_path/best_front_consolidated_norm.pof
```

### 3.4 POF en LLM-MOHH

Nuevo módulo `src/mohh/experiments/final_pof.py`:

```python
def pof_bytes(front):
    points = np.asarray(front, dtype=np.float64)
    ...
    rows = [" ".join(f"{num:1.6e}" for num in row) for row in points]
    return ("\n".join([f"# {n} {m}", *rows]) + "\n").encode("utf-8")
```

Nuevo `publish_final_evaluation` y `publish_final_evaluation_series` escriben
`.pof` en la categoría `results`.

Nombres usados:

```text
results/final-frame-<frame_id>-<budget_hash>-<instance_id>.pof
results/final-frame-<frame_id>-<budget_hash>-<instance_id>_norm.pof
results/final-frame-<frame_id>-<budget_hash>-<instance_id>-median-<candidate_id>-<evaluator>-<repetition>.pof
results/final-frame-<frame_id>-<budget_hash>-<instance_id>-median-<candidate_id>-<evaluator>-<repetition>_norm.pof
```

La diferencia con Morales es la estructura de rutas: Morales usa carpetas por
solver/budget/fronts/instance; LLM-MOHH usa artefactos content-addressed planos
con hash de budget en el nombre. El formato numérico es idéntico:

```text
# N M
<fila 1.6e> ...
<fila 2.6e> ...
```

### 3.5 Integridad línea por línea de `.pof`

Tests nuevos:

```bash
uv run pytest -q tests/test_final_pof.py
uv run pytest -q tests/test_final_pof_integrity.py
```

La integridad verificada es:

1. `run.verify_artifacts()` verifica índice, tamaño y SHA-256 de cada `.pof`.
2. Para cada JSON frame final:
   - `consolidated_fronts[instance]` corresponde a `*.pof` raw.
   - `normalized_consolidated_fronts[instance]` corresponde a `*_norm.pof`.
   - cada `median_front` raw corresponde a `*.pof`.
   - cada `median_front` normalized corresponde a `*_norm.pof`.
3. Cada línea se compara token por token contra el valor JSON formateado con
   `f"{num:1.6e}"`.
4. Un número tampeado rompe la comparación línea por línea.

## 4. Proveedores LLM y contabilidad de tokens

### 4.1 Ollama

`src/mohh/infrastructure/llm_ollama.py`:

```python
input_tokens=_optional_count(payload.get("prompt_eval_count")),
output_tokens=_optional_count(payload.get("eval_count")),
```

`OllamaProvider` solo acepta endpoint local HTTP:

```python
if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
    raise ValueError("Ollama endpoint must use local HTTP")
```

Contabilidad:

- `prompt_eval_count` -> `response.input_tokens`.
- `eval_count` -> `response.output_tokens`.
- `RecordingProvider.record_attempt` guarda ambos en attempt records.
- `JsonlLlmLedger` guarda `llm.attempt` y `llm.response` con tokens.

### 4.2 OpenAI-compatible / vLLM

`src/mohh/infrastructure/llm_openai_compatible.py`:

```python
input_tokens=_token_count(usage.get("prompt_tokens")),
output_tokens=_token_count(usage.get("completion_tokens")),
```

Contabilidad:

- `usage.prompt_tokens` -> `response.input_tokens`.
- `usage.completion_tokens` -> `response.output_tokens`.
- Missing tokens se registran como `None`, no como cero.

### 4.3 Strata

Nuevo proveedor en `src/mohh/experiments/llamea_generation.py`:

```python
"strata": lambda settings: OpenAICompatibleProvider(
    settings.endpoint or "http://127.0.0.1:8080/v1"
),
```

Strata usa el endpoint OpenAI-compatible local por defecto:

```text
http://127.0.0.1:8080/v1
```

La contabilidad de tokens es la misma que OpenAI-compatible/vLLM.

### 4.4 Tests de contabilidad de tokens

```bash
uv run pytest -q tests/test_llm_token_accounting.py
```

Verifican:

- Ollama mapea `prompt_eval_count`/`eval_count`.
- vLLM/OpenAI-compatible mapea `prompt_tokens`/`completion_tokens`.
- Strata usa endpoint local y mapea tokens OpenAI-compatible.
- tokens ausentes quedan `None`.
- múltiples requests suman correctamente en el ledger.

## 5. Modelos fáciles para A10

Configuraciones nuevas:

```text
configs/validation/a10/llamea-gpt-oss-20b.json
configs/validation/a10/llamea-qwen-quantized.json
```

Por defecto usan Ollama local en una A10:

```json
"provider": "ollama",
"endpoint": "http://127.0.0.1:11434",
"parameters": {
  "temperature": 0,
  "num_predict": 1024
},
"ledger_path": "llm-ledger.jsonl"
```

Modelos:

```json
"gpt-oss:20b"
"qwen4:8b-q4_K_M"
```

El tag `qwen4:8b-q4_K_M` es una configuración de plantilla para A10. Si Ollama no
tiene ese tag exacto instalado, basta cambiar `model` en el JSON. Para Strata o
vLLM, se puede cambiar:

```json
"provider": "strata",
"endpoint": "http://127.0.0.1:8080/v1",
"model": "<modelo servido por Strata>"
```

o para cluster vLLM:

```json
"provider": "vllm",
"endpoint": "http://<host>:8000/v1",
"model": "<modelo servido por vLLM>"
```

Test de configuración:

```bash
uv run pytest -q tests/test_llm_model_configs.py
```

## 6. Conclusiones verificadas

- GE de este repo sigue el mismo marco operativo de Morales:
  inicializar -> evaluar -> crear descendientes -> evaluar nuevos -> métricas/rank
  -> elitismo.
- GE y LLaMEA usan exactamente el mismo marco común de fitness:
  `evaluate_permutation_operator`, `HistoricalRankingLedger` y `rank_archives`.
- La evaluación final de GE y LLaMEA usa los mismos frames, misma normalización,
  mismo HV, misma mediana y mismo esquema de observaciones.
- `.pof` es Morales-compatible en formato numérico; la ruta/nomenclatura es
  propia de este repo.
- Contabilidad de tokens verificada para Ollama, OpenAI-compatible/vLLM y Strata.
- Diferencias relevantes encontradas:
  - torneo de padres distinto en consumo de RNG;
  - minimización fija en LLM-MOHH vs sign de Morales;
  - artefactos propios vs rutas Morales;
  - perfil GE moderno propio, con perfil Morales opt-in verificado;
  - `qwen4` es un tag de plantilla que puede necesitar ajuste según el modelo
    instalado en Ollama/Strata/vLLM.
