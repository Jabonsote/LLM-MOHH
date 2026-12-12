# Configuración extremo a extremo — búsqueda GE, búsqueda LLM y evaluación final

Documento maestro del pipeline completo: cómo se aprende un operador (GE y
LLaMEA), cómo se compara científicamente (evaluación final y sus tres
frames), con qué operadores clásicos, bajo qué ranking/proceso (Morales),
sobre qué instancias y con qué salidas. Todos los valores están verificados
contra el código en `main` (`34e4a52` + corrección de duplicados).

---

## 0. Invariantes globales (inmutables en código)

### 0.1 Perfil canónico de búsqueda (GE y LLaMEA comparten el MOEA interno)

`src/mohh/configuration/search_moea_profile.py` (`MappingProxyType`, inmutable):

| Campo | Valor |
|---|---|
| Algoritmo | `moead` (MOEA/D) |
| `population_size` | **105** |
| `generations` | **300** |
| `direction_method` | `"energy"` → direcciones **Riesz-energy**: 105 puntos, semilla 1, `s = 2·n_obj` |
| `neighbors` | 10 |
| `prob_neighbor_mating` | 0.9 |
| Descomposición | ASF, pesos cero protegidos (`epsilon = 1e-6`) |
| `mutation_enabled` / `mutation_probability` | **False / 0.0** (crossover-only) |
| Cruce del MOEA interno | 1.0 (el operador candidato) |

Semántica: **una ejecución MOEA/D independiente por (instancia de train ×
operador candidato)**. Exigido en `from_mapping` de GE y de LLaMEA; solo se
salta con la marca explícita `"profile": "smoke"` (fixtures rápidas).

### 0.2 Perfil canónico final (`moea/profile.py`, `canonical-final-evaluation-v1`)

| Campo | Valor |
|---|---|
| Solvers | `moead`, `nsga2`, `smsemoa`, `rvea`, `nsga3` (los 5) |
| `population_size` | **105 para todos** (ver §5.1: requisito de justicia de presupuesto) |
| `generations` | **500** |
| Presupuestos | `10k=10500`, `30k=31500`, `50k=52500` → checkpoints en generaciones **100/300/500** |
| Repeticiones | **31** (semillas **0–30**), por celda |
| Mutación | `"none"`, probabilidad **0.0**, para todos |
| Cruce | probabilidad **1.0**, para todos |
| Direcciones de referencia | MOEA/D: `energy` explícito. NSGA-III/RVEA: `reference_directions=()` → el adapter resuelve las **mismas Riesz-energy (105, semilla 1)** en runtime (no fijables en JSON: la matriz es `(105, n_obj)`) |

### 0.3 Instancias

- **Train = 100** (`data/mqap/generated/train/*.txt`, declaradas por ruta
  con loader KC en `configs/train-100-ge.json`).
- **Test = 46** (`data/mqap/test-manifest.json`, verificado por sha256):
  - **22 KC**: `KC10-2fl-{1rl,1uni,2rl,2uni,3rl,3uni,4rl,5rl}` (8),
    `KC20-2fl-{...}` (8, mismo patrón), `KC30-3fl-{1rl,1uni,2rl,2uni,3rl,3uni}` (6).
  - **24 generadas**: `k2_uni_001..005_n*_m2`, `k2_rl_001..005_n*_m2`,
    `k3_uni_001..005_n*_m3`, `k3_rl_001..005_n*_m3` (4 con `rho` firmado),
    más `scaled_n100_uni_m4/m5/m8/m10`.

### 0.4 Paralelismo y persistencia (resumen)

- Búsqueda: pool de **procesos**, 1 tarea por (individuo × instancia);
  `workers: 0` = todo lo asignado (6, 8, 12, 110… dinámico, nunca fijo).
- Persistencia incremental: `candidates/<id>.json` por individuo evaluado +
  costes (`progress.txt`/`costs.json`) al instante; checkpoints por
  generación; `run.json` final con ranking y artefactos Best/Middle/Worst.

---

## 1. Búsqueda GE (entrenamiento del operador)

Config de producción: `configs/train-100-ge.json`, semilla **42**, contexto
`train-100-morales-grammar`, gramática `grammars/morales-naturals.bnf`
(textualmente idéntica a la original de Morales).

### 1.1 Bucle evolutivo y variación (fiel a Morales `generation/params.py`)

| Parámetro | Producción | Morales original | Estado |
|---|---|---|---|
| `population_size` | 50 | 50 | ✓ |
| `generations` | 30 | 30 | ✓ |
| `elite_size` | 15, **incondicional** (los 15 mejores padres sobreviven siempre; élite externa) | 15 | ✓ |
| `offspring_size` | **50 nuevos/generación** | 35 (50−15) | **Desviación aceptada** |
| `genome_length` | **100** (en este config; default del dataclass: 16) | 100 (`INIT_GENOME_LENGTH`) | ✓ |
| `codon_values` | 256 (dominio [0,255]) | `CODON_SIZE`=255 máx | ✓ |
| `tournament_size` | 3 | 3 | ✓ |
| Cruce genoma | K-point **k=2**, 2 padres, prob. **1.0**, cortes `k1=1`, `k2∈[2,max_used)`, swap `[1:k2]`, acotado por `used_codons` | `KPointCrossover` k=2 | ✓ |
| Mutación genoma | BitFlip **p=0.01** por codón, δ∈[−5,4] enmascarado, clip [0,255] | `BitFlipMutation` 0.01 | ✓ |
| Inicialización | uniforme 0..255 ×100, rechazo de inválidos **y duplicados de fenotipo** (factor 30) | `Rvd` | ✓ |
| `reject_duplicate_phenotypes` | **true** | siempre on | ✓ (corregido) |
| Mapper | Morales exacto: `max_wraps=0`, `max_depth=90`, producción `genome[used % L] % alternativas`, `used_codons` = expansions consumidas | `MAX_WRAPS=0`, `MAX_TREE_DEPTH=90` | ✓ (`mapping_morales`, cableado vía `map_genome_for_profile` en init/offspring/resume) |
| `variation_profile` | `morales-operator-distributions-v1` (exigido en producción) | — | ✓ |

Notas honestas de fidelidad (no bloqueantes):

- El snapshot de fenotipos de padres **no se actualiza con hermanos
  aceptados** (duplicados entre hermanos posibles): es el comportamiento
  exacto del original, conservado a propósito.
- `candidate_validator` (validez funcional determinista) es más estricto
  que el `test_individual` estocástico original (`eval` sobre permutaciones
  de 4). Cambia tasas de aceptación, no la distribución de operadores válidos.
- Los intentos de offspring están acotados (`offspring × 30`, error explícito);
  el original iteraba sin cota.
- RNG: una sola semilla (`default_rng(42)`) vs globales de Python/numpy del
  original — distribucionalmente equivalente, no reproducible traza a traza.

### 1.2 Evaluación durante la búsqueda

- MOEA interno: **el perfil canónico de §0.1** (105×300, Riesz-energy, sin
  mutación), 1 ejecución por (operador × instancia de train).
- Tamaño: gen 0 = 50 × 100 = **5 000 runs**; generaciones siguientes =
  50 nuevos × 100 = **5 000** (la élite se conserva de la caché por genoma,
  no se re-evalúa).
- Ranking: histórico (ver §5.2). Semillas MOEA internas por instancia
  (`seed_for_instance`), deterministas por contexto.

---

## 2. Búsqueda LLaMEA (LLM)

Config de clúster vigente: `configs/validation/llamea-cluster-experiment.json`.
**Ojo**: es config de *validación* (50 iteraciones, 3 instancias), no la
corrida de producción sobre las 100 de train. El perfil anota 1500
iteraciones como default deseado; ningún config real lo usa aún.

### 2.1 Parámetros de búsqueda

| Campo | Valor (config clúster) |
|---|---|
| `iterations` | 50 |
| `accept_equal` | false |
| `generation_retries` | 2 |
| `workers` | 1 (la búsqueda LLM es secuencial; el paralelismo va en el fitness interno) |
| `diversity` | true |
| `operator_memory` | 12 |
| `prior_every` / `prompt_history` / `summary_every` | 10 / 8 / 10 |
| `prompt_template` / `operator_policy` | `"cluster"` / `"cluster"` |
| `feedback.policy` | `"ranking"` |
| `initial_source` | `llamea-local/initial.py` |
| `strong_priors` | cx, pmx, ox, pbx, uobx |
| `sandbox` | 30 s · 64 KiB salida · 256 MiB memoria |
| `seed` | 42 |
| Contexto | `cluster-llamea-50`, split `train` |
| Instancias | 3 (`KC10-2fl-3rl`, `KC20-2fl-1uni`, `KC30-3fl-1rl`, matrices inline) |

### 2.2 Generación LLM (proveedores y razonamiento)

| Campo | Valor |
|---|---|
| `provider` | `vllm` (OpenAI-compatible) |
| `model` | `openai/gpt-oss-20b` |
| `parameters` | `temperature=0`, `max_tokens=16384` |
| `max_requests` | 200 |
| `endpoint` | sin fijar → `MOHH_OPENAI_ENDPOINT` del job (mismo nodo GPU, `127.0.0.1:<puerto>/v1`) |
| Thinking (`think`) | se traduce a `enable_thinking` **solo** si el modelo tiene toggle en el registro; gpt-oss **siempre razona** (Harmony, canal `analysis`) |

Registro `configs/reasoning.json` (compartido servidor/cliente):

| Match | Parser | Toggle | max_tokens | server_args / env |
|---|---|---|---|---|
| `gpt-oss` | `openai_gptoss` | — | 16384 | — (`code_in_reasoning=true`) |
| `qwen3.8-27b-mxfp4`, `qwen3.8` | `qwen3` | true | 32768 | `--enable-auto-tool-choice --tool-call-parser qwen3_coder --mm-encoder-tp-mode data`, `VLLM_USE_RUST_FRONTEND=1` |
| `glm-4.5` / `glm-4` | `glm45` | — | 32768 / 16384 | `--trust-remote-code` |
| `qwen3-coder` | — | true | 32768 | `--quantization awq_marlin` |
| defaults | — | false | 8192 | — |

### 2.3 MOEA interno de LLaMEA

**El mismo perfil canónico inmutable de §0.1** (105×300, Riesz-energy,
sin mutación), exigido en `from_mapping`. Una ejecución independiente por
(instancia × operador candidato), igual que GE.

### 2.4 Ejecución en clúster

```bash
bash deploy/slurm/llama-all.sh   # login: entorno si falta, modelo si falta, 1 job GPU (vLLM+search)
```

Modelos disponibles (perfiles `MODEL_PROFILE`): `gpt-oss-20b` (13 GB,
razonador), `qwen38-mxfp4` (~19 GB), `qwen3-32b-awq` (~19 GB). Pesos en
`models/` del proyecto (verificados, nunca descargados en cómputo).

---

## 3. Evaluación final (protocolo científico común)

La genera `scripts/analysis/final_ge_config.py` (para GE) desde el
`run.json` de la búsqueda, o su equivalente LLM. Todo sale del perfil
canónico de §0.2 — la config generada no inventa parámetros.

### 3.1 Candidatos (operadores a comparar)

| Candidato | Método | Origen |
|---|---|---|
| `ge` | `ge` | operador **Best** real de la búsqueda GE (artefacto ligado por `operator_artifact_id`, `generator_moea_id=moead`, representante `Best`) |
| `llamea` | `llamea` | operador producido por la búsqueda LLM (cuando existe) |
| `cx` | `cx` | clásico de confianza (`trusted-classical-cx-v1`) |
| `pmx` | `pmx` | clásico de confianza (`trusted-classical-pmx-v1`) |
| `ox` | `ox` | clásico de confianza (`trusted-classical-ox-v1`) |

`pbx`/`uobx` existen en el registro y en los frames, pero **no se declaran**
en la config generada por defecto. `ppx` está registrado, fuera de frames.

### 3.2 Evaluadores (los 5 solvers, simétricos)

Cada entrada: `evaluator_moea_id`, `parameters`, `mutation_id="none"`,
`mutation_probability=0.0`, `crossover_probability=1.0`.

- `moead`: `{population_size:105, direction_method:"energy", generations:500, neighbors:10, prob_neighbor_mating:0.9, mutation_enabled:false, mutation_probability:0.0}`
- `nsga2`, `smsemoa`, `rvea`, `nsga3`: `{population_size:105, generations:500}` (el resto, defaults pymoo del adapter; RVEA `alpha=2.0`, `adapt_freq=0.1` por default del adapter).

### 3.3 Protocolo

- Dataset: **test** (46 instancias, manifiesto verificado por sha256).
- Repeticiones: **31** por celda (semillas 0–30). Cada repetición = 1
  ejecución MOEA completa e independiente.
- Presupuestos: **10500 / 31500 / 52500** evaluaciones nominales →
  checkpoints en generaciones **100 / 300 / 500** (el contador real de
  evaluaciones del recorder es el autoritativo).
- Muestreo: `morales-random-keys-seeded-v1`, **`paired_initial_population=true`**
  (misma población inicial por instancia/repetición para todos los
  candidatos y evaluadores).
- Celdas: con los 4 candidatos GE actuales × 46 instancias × 31 reps × 5
  solvers = **28 520 ejecuciones** de 500 generaciones. Con GE+LLM+3
  clásicos (5 candidatos) = 35 650.

### 3.4 Frames y métodos

Specs inmutables (`evaluation/final_contracts.py`); mutación `none` p=0 y
cruce 1.0 en todos:

| Frame | Métodos | Cuándo se publica |
|---|---|---|
| `ge_vs_classics` | ge, cx, pmx, ox (+pbx, uobx si se declaran) | siempre que haya candidato GE |
| `llamea_vs_classics` | llamea, cx, pmx, ox (+pbx, uobx) | solo si hay candidato LLM |
| `llamea_vs_ge` | llamea, ge | solo si hay ambos generadores |
| `all` | ge, llamea, cx, pmx, ox (+pbx, uobx) | solo con ambos generadores |

Métodos obligatorios del protocolo: `{ge, llamea, cx, pmx}` (`ox` adicional
declarable). Sin candidato LLM, los frames de LLaMEA se **omiten** (no
rompen la publicación): una campaña GE-only publica `ge_vs_classics`.

---

## 4. Operadores clásicos (semántica)

Baselines **Chips-n-Salsa** (registro `operators/registry.py`), no port del
crossover original de Morales:

| Operador | Semántica actual | Nota vs Morales original |
|---|---|---|
| `cx` | CX propio alternante por ciclos (determinista) | El CX activo original era 1-ciclo sesgado con inicio aleatorio |
| `pmx` | Segmento + mapeo inverso por posición | Cortes en `[0,n]`; original muestreaba `[0,n−1]` |
| `ox` | OX con relleno frontal izquierdo→derecho | No es el fill circular Davis OX1 (desde el segmento) |
| `pbx`, `uobx` | Registrados; no declarados por defecto | — |

---

## 5. Proceso científico: ranking, frente consolidado, POF (vs Morales)

### 5.1 Justicia del presupuesto (por qué población 105 para todos)

Con presupuesto nominal fijo, la generación del checkpoint es
`budget // población`. Si cada solver usara su default pymoo (NSGA-II y
SMS-EMOA: 100; NSGA-III/RVEA: según direcciones), los checkpoints caerían
en generaciones distintas (105/315/525 vs 100/300/500) y nadie compararía
lo mismo. Fijar **105 para los 5** alinea los tres cortes en 100/300/500
para todos: mismo presupuesto, mismas generaciones, mismos tamaños de
frente. Es un requisito del contrato, no un tuning.

### 5.2 Ranking — idéntico a Morales

1. **Archivo histórico por instancia**: unión de todos los frentes
   evaluados, podada a su frente no dominado (igual que
   `instance.non_dominated_front` original, nunca limpiado).
2. **Nadir histórico** = máximo por coordenada del consolidado (sin margen).
3. **HV por candidato** de la cohorte contra ese nadir (pymoo `HV`).
4. **Rank por instancia**: HV descendente, empates con promedio
   (1-based). **Fitness = media de ranks** entre instancias; menor mejor.
5. La cohorte rankeada = población actual + hijos de la generación
   (pre-reemplazo), exactamente como el original.

Divergencia latente a vigilar: existe opción `ranking_indicator="riesz"`
(energía de pares) en el ledger; producción usa `hypervolume` por defecto
y ningún config lo cambia.

### 5.3 Frente consolidado y normalización (final)

1. Pool por (frame, instancia, presupuesto): unión de frentes de todos los
   candidatos/solvers/reps de la celda → únicos → **frente no dominado
   fuerte** (peel para bounds/mediana).
2. Normalización: `(x − min) / (max − min)` con bounds del frente
   consolidado **del frame** (Morales: pool global; misma fórmula).
   Ancho cero → instancia excluida con diagnóstico (original: NaN visible).
3. **HV final**: sobre el frente normalizado, referencia fija **1.1** por
   objetivo (`FINAL_REFERENCE=1.1`) — idéntico a Morales (`[1.1, 1.1]`).
4. **Riesz final** (extensión, no existe en Morales): potencial
   `log(1+U)`, `s = m+1`, sobre el frente normalizado (menor = más uniforme).
   No confundir con las direcciones Riesz-energy (`s=2m`) ni con el
   indicador de ranking opcional.

### 5.4 POFs y tablas

- Formato de archivo idéntico al original: cabecera `# N M`, filas en
  notación `1.6e` separadas por espacios.
- Layout: `budgets/<10k|30k|50k>/raw/<instancia>/` y `.../norm/<instancia>/`,
  ordenado por (instancia, frame, presupuesto, candidato, MOEA, repetición),
  más `pofs.zip` determinista (miembros ordenados).
- Conteo (config GE: 4 candidatos): 3 presupuestos × 2 (raw/norm) × 46
  instancias × 4 candidatos × 31 reps × 5 solvers = **170 640 `.pof`**
  (más medianas y consolidados como artefactos del frame).
- Selección de mediana por frame: la corrida cuya HV está en la posición
  `len//2` tras ordenar (idéntico al original).
- Tablas en `results/ge-final/final/analysis/`: HV (ref. 1.1 normalizada)
  y Riesz `log(1+U)` por presupuesto, con media/desviación de las 31 reps.
  ⚠️ El analizador `.pof` tiene *otro default* de referencia
  (`nadir + 0.1·(nadir−ideal)`) y normalización por-frente si no se le pasan
  bounds consolidados: las tablas del job usan el path de frames (1.1), no
  ese default.

---

## 6. Comandos extremo a extremo

```bash
# GE + evaluación final (un solo job): busca sobre 100 train, evalúa sobre 46 test
CONFIG_GE=configs/train-100-ge.json OUTPUT=results/ge-final sbatch deploy/slurm/ge-final.slrm

# LLaMEA (un solo comando en login): entorno -> modelo si falta -> 1 job GPU vLLM+search
bash deploy/slurm/llama-all.sh

# Por etapas (inspeccionable/reanudable):
CONFIG=configs/train-100-ge.json OUTPUT=results/ge-search sbatch deploy/slurm/ge-search.slrm
CONFIG=... OUTPUT=results/final-eval ARTIFACT_DIRS="results/ge-search" sbatch deploy/slurm/final-evaluation.slrm
```

Variables de la evaluación final (defaults canónicos): `FINAL_INSTANCES=46`,
`FINAL_REPS=31` (semillas 0–30), `FINAL_SEED=0`, `FINAL_WORKERS`=cores del job.
`FINAL_REPS=3` solo para pruebas rápidas.

---

## 7. Desviaciones conocidas (lista cerrada)

1. **Offspring 50 vs 35** (aceptada): la población crece a 65 tras gen 1;
   la élite (15) se conserva incondicionalmente vía `replace`.
   Consecuencia: cohorte de ranking 100 vs 85 en el original.
2. **CX/PMX/OX son baselines Chips-n-Salsa**, no el crossover hand-rolled
   original (§4).
3. **Validador funcional determinista** más estricto que el `eval`
   estocástico original; intentos acotados con error explícito.
4. **RNG**: semilla NumPy única vs RNGs globales del original
   (distribucionalmente equivalente).
5. **Pool de normalización por frame** (no global) en la evaluación final.
6. **Riesz final** es extensión BenchMarkApp; Morales no lo tiene.
7. **LLaMEA de producción sobre 100 train aún no existe como config**
   (solo la de validación 3×50); el camino está cableado (mismo perfil
   canónico, mismo generador de config final con candidato `llamea`).
