# LLM-MOHH

Prototipo inicial de una plataforma experimental de operadores multiobjetivo.
El incremento 01 de caracterización contra la referencia histórica continúa
bloqueado por permisos; el código actual **no demuestra equivalencia científica**.

## Entorno, instalación y pruebas

```bash
uv sync --locked --group dev
uv run pytest
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy
```

La instalación del paquete local y sus dependencias se realiza con `uv sync`; los
comandos de prueba y calidad usan las mismas herramientas del proyecto.

La suite incluye una comprobación estática de ciclos de imports y de que los
módulos científicos actuales no dependan de la CLI; no detecta imports
dinámicos ni sustituye pruebas de arquitectura en ejecución.

`numpy` representa datos numéricos y `pymoo` proporciona MOEA/D. El lockfile
fija las dependencias para este prototipo, no para experimentos históricos.

## Configuraciones de algoritmo, GE, LLM y LLaMEA

**MOEAD es el MOEA fijo por default para todos los esquemas de búsqueda (GE y LLaMEA).**
Se puede cambiar a otro MOEA o usar modo cooperativo, pero el default es MOEAD.

El perfil MOEA/D canónico está documentado en `docs/moead-profile.md` y su
JSON está en `configs/moead-profile.json`.

### MOEAs

| Algoritmo | Parámetros clave | Fuente |
|-----------|-----------------|--------|
| `moead` | `population_size = 105` (Riesz energy cardinality), `mu = lambda = 50`, `elite_size = 15`, `generations = 300`, `neighbors = 10`, `prob_neighbor_mating = 0.9`, `crossover_probability = 1.0`, mutación desactivada (`enabled = false`, `probability = 0.0`), descomposición ASF, `zero_weight_epsilon = 1e-6`, `energy_seed = 1`, `energy_dimension_rule = "s = 2 * n_obj"` | `src/mohh/moea/profile.py`, `configs/moead-profile.json` |
| `nsga2` | Contrato común pymoo: `population_size` (default 100), `generations` (default 3), `eliminate_duplicates = true`, mutación y cruce inyectables | `src/mohh/moea/pymoo_contracts.py`, `src/mohh/moea/nsga2.py` |
| `nsga3` | Requiere `reference_directions`; `population_size` y `generations` del contrato común; cruce/mutación inyectables | `src/mohh/moea/nsga3.py`, `src/mohh/moea/pymoo_contracts.py` |
| `smsemoa` | Contrato común pymoo: `population_size`, `generations`, `eliminate_duplicates = true` | `src/mohh/moea/smsemoa.py`, `src/mohh/moea/pymoo_contracts.py` |
| `rvea` | Requiere `reference_directions`; `alpha = 2.0`, `adapt_freq = 0.1`; `population_size` y `generations` del contrato común | `src/mohh/moea/rvea.py`, `src/mohh/moea/pymoo_contracts.py` |

### Búsqueda GE

| Parámetro | Default canónico | Smoke (`configs/ge-smoke.json`) |
|-----------|-----------------|-------------------------------|
| `population_size` | 50 | 4 |
| `genome_length` | — | 8 |
| `generations` | 30 | 2 |
| `tournament_size` | — | 2 |
| `offspring_size` | 50 | 2 |
| `crossover_probability` | — | 1.0 |
| `mutation_probability` | — | 0.05 |
| `codon_values` | — | 256 |
| `reject_duplicate_phenotypes` | — | false |
| MOEA generador | **`moead`** (default fijo) | `partitions = 1`, `neighbors = 2`, `generations = 2` |
| Contexto de evaluación | — | `synthetic-ge-smoke-v1` |
| Semilla | — | 42 |

Fuentes: `src/mohh/moea/profile.py` (defaults), `configs/ge-smoke.json` (smoke),
`src/mohh/search/ge/models.py` (modelo de configuración).

### LLaMEA / LLM

| Parámetro | Default canónico | Local (`llamea-local-experiment.json`) | A10 gpt-oss | A10 qwen4 |
|-----------|-----------------|----------------------------------------|-------------|-----------|
| `iterations` | 1500 | 1 | 1 | 1 |
| `accept_equal` | false | false | false | false |
| `generation_retries` | 0 | 2 | 1 | 1 |
| Provider | — | `ollama` | `ollama` | `ollama` |
| Modelo | — | `qwen2.5-coder:7b-instruct` | `gpt-oss:20b` | `qwen4:8b-q4_K_M` |
| Endpoint | — | `http://127.0.0.1:11434` | `http://127.0.0.1:11434` | `http://127.0.0.1:11434` |
| `temperature` | — | 0 | 0 | 0 |
| `num_predict` | — | 512 | 1024 | 1024 |
| `max_requests` | — | 3 | 3 | 3 |
| `ledger_path` | — | — | `llm-ledger.jsonl` | `llm-ledger.jsonl` |
| MOEA generador | **`moead`** (default fijo) | `moead` (`generations = 2`) | `moead` (`generations = 2`) | `moead` (`generations = 2`) |
| Contexto | — | `llamea-local-smoke` | `a10-gpt-oss-20b-smoke` | `a10-qwen-quantized-smoke` |
| Semilla | — | 42 | 42 | 42 |

Fuentes: `src/mohh/moea/profile.py` (defaults), `configs/validation/llamea-local-experiment.json`,
`configs/validation/a10/llamea-gpt-oss-20b.json`, `configs/validation/a10/llamea-qwen-quantized.json`,
`src/mohh/search/llamea/models.py` (modelo de configuración).

### Presupuestos de evaluación final

| Presupuesto | Evaluaciones | Notas |
|-------------|-------------|-------|
| `nominal-evaluations-5k` | 5 000 | Default `profile.py` / `moead-profile.json` |
| `nominal-evaluations-15k` | 15 000 | Default `profile.py` / `moead-profile.json` |
| `nominal-evaluations-25k` | 25 000 | Default `profile.py` / `moead-profile.json` |
| `nominal-evaluations-8` | 8 | Smoke `final-full-smoke.json` |
| `nominal-evaluations-16` | 16 | Smoke `final-full-smoke.json` |
| `nominal-evaluations-24` | 24 | Smoke `final-full-smoke.json` |
| **Máximo** | **60 000** | Presupuesto máximo de la referencia histórica |

### Experimento final

- `n_experiments = 31` (semillas `0..30`), fijado en `FINAL_EXPERIMENT_SEEDS`
  (`src/mohh/moea/profile.py`) y en `configs/moead-profile.json`.
- Evaluación final de juguete: usar menos de 31 experimentos (p. ej. 2-3 semillas);
  el default permanece en 31.

## Marcos finales y variación final

`src/mohh/evaluation/final_contracts.py` define los marcos finales inmutables:

| Frame ID | Métodos comparados |
|----------|-------------------|
| `ge_vs_classics` | `ge`, `cx`, `pmx` |
| `llamea_vs_classics` | `llamea`, `cx`, `pmx` |
| `llamea_vs_ge` | `llamea`, `ge` |
| `all` | `ge`, `llamea`, `cx`, `pmx` |

Cada `FinalFrameSpec` declara la variación final por defecto:
`mutation_id = "none"`, `mutation_probability = 0.0`,
`crossover_probability = 1.0`. Los operadores se ejecutan sobre un MOEA con
mutación apagada y cruce con probabilidad uno. El presupuesto, las semillas y
la configuración se declaran por ejecución.

## Evaluación final y POFs

```bash
uv run mohh evaluate final validate configs/validation/final-full-smoke.json
MOHH_SANDBOX_BACKEND=docker uv run mohh evaluate final run \
  configs/validation/final-full-smoke.json \
  --operator-artifact-dir <dir-ge> --operator-artifact-dir <dir-llamea>
uv run mohh evaluate final resume <run_dir> --output-dir <out> \
  --operator-artifact-dir <dir-ge> --operator-artifact-dir <dir-llamea>
```

La evaluación final persiste frames por presupuesto y publica POFs en la
categoría `results`. El formato usa un encabezado `# N M` y filas con
`f"{num:1.6e}"`, junto a los frentes normalizados y medianos. La nomenclatura
y la estructura de rutas son propias de LLM-MOHH, pero el contenido numérico
del POF mantiene el mismo contrato.

## Demostración sintética

```bash
uv run mohh demo --operator cx --seed 42 --output-dir /ruta/existente
uv run mohh demo --operator pmx --seed 42 --output-dir /ruta/existente
uv run mohh validate configs/demo.json
uv run mohh run configs/demo.json --output-dir /ruta/existente
uv run mohh verify /ruta/existente/<run-id>.json
```

Cada ejecución secuencial usa un problema propio de tres instalaciones, dos
objetivos, cuatro direcciones y tres generaciones. Guarda un JSON nuevo por
ejecución con configuración, identificador, versiones, frente y evaluaciones.
La publicación local escribe un temporal completo y crea el resultado sin
reemplazar archivos existentes; requiere soporte de enlaces duros. No incluir
credenciales en configuraciones.

## Búsqueda GE configurable

```bash
uv run mohh search ge validate configs/ge-smoke.json
uv run mohh search ge run configs/ge-smoke.json --output-dir runs/ge-001
uv run mohh search ge verify runs/ge-001
```

La configuración referencia un archivo BNF y componentes conocidos por los
registros del framework. La ejecución conserva el BNF, la configuración
resuelta, la procedencia, los checkpoints y el ranking final. `verify`
comprueba la estructura y coherencia de esos artefactos mediante hashes; no
autentica su origen ni demuestra equivalencia científica.

Para datos locales autorizados:

```bash
uv run mohh dataset-manifest entradas.json --root DIR
uv run mohh dataset-verify manifiesto.json --root DIR
```

## Búsqueda LLaMEA

```bash
uv run mohh search llamea validate configs/validation/llamea-local-experiment.json
MOHH_SANDBOX_BACKEND=docker uv run mohh search llamea run \
  configs/validation/llamea-local-experiment.json --output-dir results/llamea-local
```

La configuración local usa proveedor `ollama`, modelo `qwen2.5-coder:7b-instruct`,
endpoint `http://127.0.0.1:11434`, `iterations = 1`, `moea = moead` y sandbox
Docker. A10 usa `gpt-oss:20b` o `qwen4:8b-q4_K_M` con ajustes de token
`temperature = 0`, `num_predict = 1024` y ledger `llm-ledger.jsonl`.

## Plantilla para nuevos marcos y operadores

Para un nuevo marco MOEA o generador:

1. Implementar el contrato común en `src/mohh/moea/contracts.py`.
2. Registrar capacidades y builder en `src/mohh/moea/registry.py`.
3. Registrar en `src/mohh/moea/composition.py` mediante `MoeaRegistration`.
4. Añadir config/operadores con mutación apagada y cruce probabilidad uno en la
   evaluación final.
5. Añadir pruebas de budget/checkpoint y final-frame en los suites de
   MOEA/evaluación.
6. Publicar POF con el mismo formato y validar línea por línea contra JSON.

## Scripts

Los scripts son interfaces delgadas: solo parsean argumentos y presentan
resultados; la lógica científica vive en `src/mohh`.

```bash
# Generar un dataset mQAP sintético (familias uni y rl, muestreo LHS sobre
# n en [10, 100], m en [2, 5] y rho en [-1, 1]).
uv run python scripts/datasets/make_qap_dataset.py \
  --samples-per-type 50 --seed 23453464 --outdir data/mqap

# Construir el manifiesto de un split de instancias.
uv run python scripts/datasets/build_manifest.py --help  # ver argumentos

# Tablas de indicadores (hipervolumen y energía de Riesz) desde frentes .pof.
uv run python scripts/analysis/analyze_pofs.py <pof_root> --out <dir>

# Gates de calidad usados por CI.
uv run python scripts/quality/check_code_size.py src/mohh --check
uv run python scripts/quality/check_branch_coverage.py coverage.json --minimum 85

# Caracterización contra el checkout de referencia.
uv run python scripts/characterization/capture_rank.py --help
```

`make_qap_dataset.py` escribe una instancia por combinación muestreada con el
mismo layout que los generadores C++ (`makeQAPuni.cc` / `makeQAPrl.cc`) más un
`metadata.csv` con los parámetros LHS de cada archivo. No requiere dependencias
nuevas: usa `numpy` y el `scipy` ya fijado por el lockfile.
