# LLM-MOHH

Plataforma experimental de operadores multiobjetivo. Dos generadores (GE con
gramática BNF y LLaMEA con un LLM) producen operadores de cruce que se evalúan
con un marco común: mismo fitness, mismo ranking, mismos MOEAs y mismas tablas
de evaluación final.

## Instalación y pruebas

```bash
uv sync --locked --group dev
uv run pytest -q
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy
```

Dependencias: `numpy` y `pymoo`. El lockfile fija el entorno del proyecto.

## Generadores

- **GE** (`mohh search ge`): evoluciona genomas que mapean a composiciones de
  primitivas de permutación mediante una gramática BNF.
- **LLaMEA** (`mohh search llamea`): un LLM propone el código fuente del
  operador y se evalúa en sandbox.

Ambos guardan sus operadores con identidad por contenido
(`operators/<sha256>.json`), al mejor individuo y checkpoints. Al final, cada
operador se transforma a Python (GE interpreta su fenotipo, LLaMEA guarda la
fuente) y se consume por el mismo resolver de evaluación final.

## MOEAs

`moead` es el MOEA por defecto. Usa el perfil canónico de
`src/mohh/moea/profile.py`: direcciones Riesz energy, descomposición ASF,
`mu = lambda = 50`, `elite_size = 15`, mutación apagada y cruce con probabilidad
uno. Los demás MOEAs (`nsga2`, `nsga3`, `smsemoa`, `rvea`) conservan la
población y los defaults de pymoo; solo se inyectan cruce y mutación.

## Evaluación final

Todos los candidatos (`ge`, `llamea`, `cx`, `pmx`) pasan por el mismo plan,
el mismo fitness y el mismo módulo de tablas.

- **Presupuesto único:** 50k = 52 500 evaluaciones (105 individuos × 500
  generaciones), igual para todos los MOEAs.
- **Semillas:** 31 corridas (`FINAL_EXPERIMENT_SEEDS = 0..30`), con la misma
  población inicial por semilla.
- **Variación:** mutación apagada y cruce con probabilidad uno.
- **Marcos:** `ge_vs_classics`, `llamea_vs_classics`, `llamea_vs_ge`, `all`.
- **Salidas:** frames por presupuesto, frentes consolidados y medianos en `.pof`
  (encabezado `# N M`, filas `f"{num:1.6e}"`) y tablas de indicadores.

```bash
uv run mohh evaluate final validate <config.json>
MOHH_SANDBOX_BACKEND=docker uv run mohh evaluate final run <config.json> \
  --output-dir <out> --operator-artifact-dir <dir-ge> --operator-artifact-dir <dir-llamea>
uv run mohh evaluate final resume <run_dir> --output-dir <out> \
  --operator-artifact-dir <dir-ge> --operator-artifact-dir <dir-llamea>
```

## Scripts

Interfaces delgadas: solo parsean argumentos y presentan resultados; la lógica
vive en `src/mohh`.

```bash
# Dataset mQAP sintético (familias uni/rl, muestreo LHS sobre n, m y rho).
uv run python scripts/datasets/make_qap_dataset.py \
  --samples-per-type 50 --seed 23453464 --outdir data/mqap

# Manifiesto de un split de instancias.
uv run python scripts/datasets/build_manifest.py <root> <output>

# Tablas de indicadores (HV + Riesz) desde frentes .pof.
uv run python scripts/analysis/analyze_pofs.py <pof_root> --out <dir>

# Gates de calidad usados por CI.
uv run python scripts/quality/check_code_size.py src/mohh --check
uv run python scripts/quality/check_branch_coverage.py coverage.json --minimum 85
```

`make_qap_dataset.py` escribe una instancia por combinación muestreada con el
mismo layout que los generadores C++ de mQAP, más un `metadata.csv` con los
parámetros de cada archivo.

## Referencia

La lógica científica sigue a
[MOHH-Specialized-Operators](https://github.com/AdrianMP1/MOHH-Specialized-Operators):
ranking por hipervolumen, frente consolidado y formato `.pof` idénticos, con las
mejoras de modularidad, más algoritmos y separación de generadores de este
repositorio.
