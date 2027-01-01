# LLM-MOHH

Code for designing and evaluating multiobjective permutation crossover
operators. GE and LLaMEA generate operators that use the same fitness, ranking,
MOEA adapters and final-evaluation protocol.

## 1. Scope

The platform studies **crossover operators for permutation problems**. A
candidate operator is a function

```
crossover(parent_a, parent_b, random_seed) -> (child_a, child_b)
```

that maps two parent permutations of the same length to two children, each a
permutation of the same values. Every candidate is evaluated by embedding it in
a multiobjective evolutionary algorithm (MOEA) and measuring the quality of the
resulting Pareto front on a set of problem instances.

Two generators produce candidates:

- **GE (grammatical evolution)**: an evolutionary search over integer genomes
  that a BNF grammar maps to a composition of trusted permutation primitives.
- **LLaMEA (large language model evolutionary algorithm)**: an LLM proposes
  Python source code for the operator, which is executed in a sandbox.

Both generators persist operators with content-addressed identities and submit
them to the same final evaluation.

## 2. The multiobjective quadratic assignment problem (mQAP)

The benchmark problem is the multiobjective quadratic assignment problem
([Knowles and Corne](https://doi.org/10.1162/106365601750190398)). Given `n`
facilities assigned to `n` locations by a permutation `π`, `K` flow matrices
`F_k` and one distance matrix `D`, the objective vector is

```
f_k(π) = Σ_{i=1..n} Σ_{j=1..n} F_k[i, j] · D[π(i), π(j)],    k = 1..K
```

and the problem is to minimize all `K` objectives simultaneously
(`src/mohh/problems/mqap.py`). A solution is valid only if `π` is a permutation
of `{0, ..., n-1}`; objectives are computed in signed 64-bit integer arithmetic
and the constructor rejects instances whose objective may overflow.

Instances are read from Knowles–Corne text files (`src/mohh/problems/kc.py`):
a header `facilities = n objectives = K ...`, the distance matrix, and one flow
matrix per objective. The problem is exposed through the registry
`default_problem_registry()` under the name `mqap`; any builder returning an
object with `evaluate`, `n_var`, `n_obj` and `representation` can be registered.

### Dataset

```
data/mqap/
  kc/original/          22 original Knowles-Corne instances (test)
  generated/
    train/              50 synthetic instances for training
    test/               synthetic instances for final testing
```

- **Original KC (22)**: 8 instances with `n = 10, K = 2`, 8 with `n = 20, K = 2`
  and 6 with `n = 30, K = 3`, mixing the `uni` and `rl` families. These are the
  public instances always used for testing.
- **Generated train (50)**: 25 `uni` and 25 `rl` instances drawn by Latin
  hypercube sampling over
  `n in [10, 100]`, `K in [2, 5]` and `rho in [-1, 1]` (families `uni`/`rl`),
  with deterministic seeds; 20 instances were moved from the old test split.
- **Generated test**: 11 instances with `K = 2` and 11 with `K = 3`,
  using Latin hypercube sampling of `n` over `[10, 100]` and `rho` over
  `[-1, 1]`, mixing the `uni` and `rl` generator families as in training;
  plus one `n = 100`, `rho = 0` base instance expanded to `K = 4, 5, 8, 10`.

For final evaluation, SMS-EMOA is intentionally excluded only from these four
scaled hard instances because of its cost; it remains enabled for every KC and
generated 2/3-objective instance. Other final MOEAs are unchanged. A custom
per-evaluator exclusion can be declared with `exclude_instance_ids` in the
evaluator entry; omitted means all instances.

The final test split combines both sources: `kc/original` and
`generated/test`; the manifest is built dynamically from the files in both
test directories. Per-instance parameters (`class`,
`n`, `K`, family, `rho`, seed) are recorded in
`data/mqap/generated/test-metadata.csv`, and `data/mqap/test-manifest.json`
hashes all manifest files (verify with `uv run mohh dataset-verify
data/mqap/test-manifest.json --root .`). The previous 50-instance layout
(22 generated + 6 `hard/`) is retired and must not be mixed with this
definition in one evaluation.

#### Optional reduced training bundle: 50 LHS instances

The canonical repository training split is the 50-instance set above. A
separate, untracked bundle can also be generated beside the repository for
backup or alternative seeds. It contains exactly **50 training
instances** sampled with the same Latin-hypercube design:

- 25 `uni` instances and 25 `rl` instances;
- `n` in `[10, 100]`;
- `K` in `[2, 5]`;
- `rho` in `[-1, 1]`;
- seed `23453464` by default.

The bundle is written to `../LLM-MOHH-data/train-50/`, outside Git and outside
the repository's canonical configuration directory. It contains the generated
files, `train-manifest.json`, `configs/train-50-ge.json`, and
`configs/cluster-50-experiment.json`. Regenerating this external bundle does
not modify the tracked repository dataset.

Generate and verify it from the repository root:

```bash
source .venv/bin/activate
.venv/bin/python scripts/datasets/build_train50_bundle.py
uv run mohh dataset-verify ../LLM-MOHH-data/train-50/train-manifest.json \
  --root ../LLM-MOHH-data/train-50
```

Use the reduced split explicitly for the corresponding search pipelines:

```bash
CONFIG_GE=../LLM-MOHH-data/train-50/configs/train-50-ge.json \
  bash deploy/slurm/submit-pipeline.sh ge-all

CONFIG_LLM=../LLM-MOHH-data/train-50/configs/cluster-50-experiment.json \
  bash deploy/slurm/submit-pipeline.sh llm-all
```

This reduces only the training/search workload. Final evaluation continues to
use every instance declared by the test manifest unless a separate final configuration
selects another test set.

`data/mqap/generated/README.md` documents the generator parameters, seeds and
family equivalences in full. Manifests are built and verified with

```bash
uv run python scripts/datasets/build_manifest.py data/mqap/generated out/manifest.json
uv run mohh dataset-manifest out/manifest.json --root data/mqap/generated
uv run mohh dataset-verify out/manifest.json --root data/mqap/generated
```

Instances are consumed through `mohh.dataset_sampling`: by default 100% of the
declared list, or a reproducible subset (`random` mini-batch of
`round(fraction * N)`, or `incremental` nested prefixes) declared in the
optional `dataset` block of any generator configuration:

```json
"dataset": {"mode": "random", "fraction": 0.5, "seed": 7}
```

## 3. Architecture

Scientific logic lives in `src/mohh`, third-party libraries are isolated behind
adapters, and the CLI only coordinates configured runs. A static test checks
the import graph and prevents scientific modules from importing the CLI.

```
src/mohh/
  core/            shared primitives: arrays, identity, storage, parallel,
                   provenance, fronts, manifests
  data/            dataset loading, registries and sampling policies
  demo/            synthetic demonstrations and bundled data
  problems/        mQAP and KC reader, problem registry
  operators/       permutation primitives (cx, pmx, ox, pbx, uobx, ppx)
  grammar/         BNF parsing, genome mapping, phenotype interpretation
  moea/            MOEA adapters (MOEA/D, NSGA-II, NSGA-III, SMS-EMOA, RVEA)
  ranking/         hypervolume ranking, historical archives, snapshots
  evaluation/      shared evaluation contracts and final-frame protocol
  experiments/     configured GE/LLaMEA runs and final evaluation orchestration
  search/ge/       grammatical-evolution search scheme
  search/llamea/   LLM-driven search scheme (prompts, proposals, feedback)
  infrastructure/  LLM providers, sandbox, checkpoints, artifact stores
  analysis/        descriptive statistics, bootstrap inference, POF indicators,
                   code-diversity statistics
  indicators/      hypervolume and optional IGD
  characterization/ operator characterization
  telemetry/       immutable events and reusable computational-cost metrics
  adapters/        pymoo problem and operator adapters
  cli*.py          command-line interface
deploy/slurm/      SLURM scripts for LLM search, GE search and final evaluation
scripts/
  analysis/        POF indicator tables and code-diversity reports
  campaigns/       GE, LLM and LLM-vs-GE campaign launchers
  datasets/        mQAP dataset generator and split manifest
  quality/         code-size and branch-coverage gates
  characterization/ reference rank capture
```

The package root contains only the package initializer and the private LLaMEA
experiment parser.

## 4. Generators

### 4.1 GE

Configuration (`configs/train-50-ge.json`):

| Field | Canonical default | Source |
|---|---|---|
| `population_size` | 50 | `moea/profile.py` |
| `generations` | 30 | `moea/profile.py` |
| `external_archive_size` | 15 | `search/ge/configuration.py` |
| `offspring_size` | 50 | `moea/profile.py` |
| `survival_strategy` | `mu_plus_lambda` | `search/ge/configuration.py` |
| `elite_size` | 0 | `search/ge/configuration.py` |
| `genome_length` | 16 | `search/ge/configuration.py` |
| `tournament_size` | 2 | `search/ge/configuration.py` |
| `crossover_probability` | 1.0 | `search/ge/configuration.py` |
| `search.mutation_probability` | 0.01 | GE externo: mutación de codones, `search/ge/configuration.py` |
| `codon_values` | 256 | `search/ge/configuration.py` |
| `reject_duplicate_phenotypes` | true | `search/ge/configuration.py` |
| `variation_profile` | `modern` | `search/ge/configuration.py` |

The grammar is a BNF file (for example `configs/grammars/morales-naturals.bnf`). Each
mapped phenotype is a tuple of primitive names interpreted by
`interpret_permutation`, which produces the Python implementation used by the
shared evaluator. GE persists its population, ranking, representatives
(`Best`, `Middle`, `Worst`) and content-addressed operator artifacts, plus a
versioned checkpoint per generation that supports resume.

The two mutation probabilities must not be confused:

- `search.mutation_probability` is the outer GE probability. It applies
  the configured codon mutation profile. In the paper-aligned profile
  (`configs/train-50-ge.json`) it is `0.1` and uses uniform integer
  perturbations in `[-5, 5]`.
- `moea.parameters.mutation_probability` is the inner MOEA probability. The
  canonical MOEA profile disables inner permutation mutation (`0.0`); this
  does not disable GE codon mutation.

#### Reduced GE training profile

`configs/train-50-ge.json` is the reduced training configuration used for the
current GE experiments. It keeps the 50-instance Latin-hypercube training
split and uses the paper's genome, crossover and uniform-mutation settings:

| Parameter | Value |
|---|---:|
| Population / offspring / elite | 50 / 50 / 0 in the current survival policy |
| Genome length | 200 codons |
| Crossover probability | 1.0 |
| Codon mutation | Uniform integer perturbation in `[-5, 5]` |
| Mutation probability | 0.1 per codon |
| Tournament size | 3 |
| Generations | 30 |

The crossover is always applied. Mutation selects codons independently with
probability `0.1`, adds the uniform integer perturbation, and clips the codon
to `[0, 255]`. The population/survival row is intentionally the current
reduced-run policy, not a claim that this file is an exact reproduction of
every paper setting. Smoke configurations retain smaller genomes and lower
mutation rates for quick validation.

#### GE survival policy

The canonical GE run uses generational ``(mu + lambda)`` truncation without
protected-parent elitism:

```text
50 parents + 50 offspring
        -> evaluate the 100-candidate cohort
        -> rank all 100 candidates globally
        -> publish the best 50 candidates
```

Every generation boundary therefore contains exactly 50 individuals, while
each subsequent generation evaluates a 100-entry cohort. The cache reuses the
50 parents, so only 50 new scientific candidate evaluations are required per
generation. ``elite_size = 0`` records this policy explicitly. The
``Best``, ``Middle`` and ``Worst`` artifacts remain available as representatives
of the published population; they are not protected parents. Set
``survival_strategy = "protected_elitism"`` and a positive ``elite_size`` only
for controlled compatibility experiments. For a ``(mu, lambda)`` strategy
generation, select ``survival_strategy = "lambda_only"`` and configure
``offspring_size >= population_size``. These policies are validated in the
configuration and can be changed without modifying the evolutionary loop.

Each run publishes an independent archive under `archive/`: immutable
candidate records are stored in `archive/records/`, and global top-15 views are
written as `generation-XXXX-top15.json` plus `final-top15.json`. The archive
uses the same historical indicator context and includes candidates discarded
from the GE population; it never feeds candidates back into evolution or
resume.

### 4.2 LLaMEA

Configuration (`configs/llamea/cluster-50-experiment.json`,
`configs/validation/llamea-local-experiment.json`):

| Field | Canonical default | Notes |
|---|---|---|
| `iterations` | 1550 | `moea/profile.py` |
| `accept_equal` | false | |
| `generation_retries` | 0 | local configs use 2 |
| `provider` | `ollama` | endpoint `http://127.0.0.1:11434` |
| `model` | (config) | e.g. `qwen2.5-coder:7b-instruct`, `gpt-oss:20b` |
| `temperature` | (config) | starting temperature, fixed when `temperature_end` is omitted |
| `num_predict` | (config) | 512–4096 |
| `think` | (config) | optional reasoning capture |
| `max_requests` | (config) | provider request budget |
| `feedback.policy` | `ranking` | |
| `sandbox.max_seconds` | (config) | Docker or bubblewrap |

The generator renders a strategy prompt (create or refine), calls the LLM, parses
the returned Python source, and validates it before sandboxed execution. The
provider ledger records every request, attempt and response; when the model
emits reasoning text it is stored in the `thinking` field of the response
artifact. The incumbent operator is persisted as a
`llamea-permutation-source-1` artifact, and checkpoints allow resume.

LLaMEA evaluation results also use a persistent content-addressed cache by
default. It reuses a completed MOEA evaluation only when the operator source,
dataset instances, seed and MOEA configuration are identical. The cache stores
raw evaluation evidence, never ranking or fitness values. Ranking is rebuilt
from the current active cohort on every call, so adding or removing candidates
still changes the ranking correctly. Configure it in the `evaluation` block:

```json
"evaluation": {
  "context_id": "cluster-llamea-50",
  "dataset_split": "train",
  "cache": {
    "enabled": true,
    "directory": ".cache/llamea/evaluations"
  }
}
```

Set `enabled` to `false` for a clean evaluation, or change `directory` to a
shared filesystem location when several runs should reuse the same evidence.
The cache is safe to remove; it does not contain experiment checkpoints or
published operators.

Prompts come from a named catalog (`search/llamea/prompt_templates.py`). The
default is `cluster`, with mQAP mathematics, the
`crossover(parent_a, parent_b, random_seed)` contract, structural cues and
the `# Name / # Mechanism / # Modification / # Complexity / # Code` output format. The
previous short CX prompt remains available as `compact`, and `skeleton` fixes
only the interface. Select one with `search.prompt_template`; extra templates
register through `MOHH_PROMPT_MODULES`, the same way MOEAs extend their registry.

Two prompt-only ablations are available and default off: set
`search.variation_prompts` to `simplify_perturb` to use an exploratory structural
perturbation prompt for CREATE and a simplification prompt for REFINE; set
`search.prompt_rank_spread` to `true` to append the anonymous Q25/median/Q75 of
paired per-instance rank deltas. The latter includes no instance identities or
observation counts. These settings change model context and should be recorded
as separate prompt conditions; ranking and acceptance remain unchanged.

Optional mechanisms are grouped into named profiles
(`search/llamea/mechanisms.py`): `cluster` (mechanism memory of 12, periodic
prior refinement every 10 iterations) is the default and `minimal` keeps the
historical behaviour. Periodic refinement cycles through the configured priors in order.
The selected prior supplies the prompt source while the incumbent remains
the comparison baseline. Between periodic refinements, COMBINE supplies the incumbent and the
least-used eligible prior, skipping identical artifacts. CREATE starts from
scratch. REFINE uses the incumbent. REPAIR supplies bounded failed code and
a sanitized diagnostic on parsing or synthetic validation errors. Each history entry describes its own pair. The prompt reports the previous
pair's mean ranks, signed difference, direction and acceptance decision.
Instance identities and outcome counts stay out of the feedback.

The 50-instance LLaMEA configuration allows 4,650 requests for 1,550 iterations
with up to two retries each. Temperature decreases linearly from 0.8 to 0.3
by iteration. Parsing and validation repairs with repair context are capped
at 0.1 and do not advance the schedule. Remove `generation.temperature_end`
for fixed sampling. The endpoints are experimental settings, inspired by
[adaptive sampling in LMEA](https://arxiv.org/abs/2310.19046), and have
not been tuned for GPT-OSS. Family counts summarize the last 12 proposals
using identifier tokens and model descriptions. Recent comparisons include
the proposed mechanism when provided. Descriptions and complexity estimates
in `results/llamea-result.json` are unverified model annotations.
`results/behavior-fingerprints.json` reports matches on deterministic
synthetic parent pairs tested in the configured sandbox before evaluation.
Matches never reject candidates or affect scores. The coordinator must
support the configured sandbox. Set `search.operator_memory` to zero to omit them.

Code-diversity statistics (CrystalBLEU, Eghbali & Pradel) are analysis only:
they never enter the prompt, the ranking or the evaluator. The report is
written every 10 codes by `scripts/analysis/code_diversity.py`, with the exact
metric when `crystalbleu` and `nltk` are installed and a labelled n-gram
approximation otherwise.

## 5. MOEAs

`parallel_moead` is the default GE search MOEA. It uses pymoo's batch-update
`ParallelMOEAD` with vectorized MQAP evaluation and one process; `moead` remains
available as an explicit sequential baseline. The registry (`moea/composition.py`,
`moea/registry.py`) allows compatible pymoo algorithms to be registered without
changing the search core.

GE and LLaMEA use one fixed inner MOEA per search by default. Production
search accepts `moead`, `parallel_moead`, `nsga3` and `agemoea2`; every search
uses 300 generations, mutation off and a default population of 105. Change
only the component name to select another fixed MOEA:

```json
"moea": {"name": "nsga3", "parameters": {}}
```

GE also has an opt-in robust rotation. It keeps one independent historical
ledger per MOEA, cycles the list by outer generation, then evaluates the final
population under every listed MOEA and selects the operator with the best mean
rank. The per-MOEA and global rankings are persisted in the result payload.
The default remains the fixed parallel MOEA/D profile; omit `moea_strategy` for
the normal run.

```json
"moea": {"name": "moead", "parameters": {}},
"moea_strategy": {
  "name": "rotating_moea_robust",
  "cycle": [
    {"name": "moead", "parameters": {}},
    {"name": "nsga3", "parameters": {}},
    {"name": "agemoea2", "parameters": {}}
  ]
}
```

`cycle[generation % len(cycle)]` determines the MOEA for each outer GE
generation. This strategy uses the configured MOEA for that generation; it
does not carry a population between different algorithms. LLaMEA stays on the
fixed component today.

### Random MOEA blocks (experimental)

To give each operator a reproducible random order of 100-generation blocks,
use `random_moea_blocks_robust`. The default fixed strategy is still MOEA/D;
this block strategy is opt-in and currently applies to GE:

```json
"moea": {"name": "moead", "parameters": {}},
"moea_strategy": {
  "name": "random_moea_blocks_robust",
  "block_generations": 100,
  "cycle": [
    {"name": "moead", "parameters": {}},
    {"name": "nsga3", "parameters": {}},
    {"name": "agemoea2", "parameters": {}}
  ]
}
```

The cycle can be edited directly to test another combination of approved
search MOEAs without changing the GE loop. Each operator receives its own
reproducible random order, carries the final population from one block to the
next, and is evaluated with every listed MOEA at the end. Global selection
uses mean rank; per-MOEA rankings are retained. Mutation is forced off for all
search MOEAs.

For a GE job, add that block to a copy of `configs/train-50-ge.json` and run:

```bash
bash deploy/slurm/submit-pipeline.sh ge
```

For LLaMEA, keep the normal fixed `"moea": {"name": "moead"}` block in
`configs/llamea/cluster-50-experiment.json`; LLaMEA does not activate the
experimental GE rotation yet:

```bash
bash deploy/slurm/submit-pipeline.sh llm
```

Search algorithm summary:

- `moead`: canonical MOEA/D with Riesz-energy directions, ASF decomposition,
  10 neighbors and 0.9 neighbor mating probability.
- `parallel_moead`: the parallel MOEA/D adapter with the same scientific
  parameters; use it only when explicitly configured.
- `nsga3`: pymoo NSGA-III with the shared Riesz-energy reference directions.
- `agemoea2`: pymoo AGE-MOEA2, enabled as the lower-cost replacement for
  SMS-EMOA in search strategies.

`smsemoa`, `nsga2` and `rvea` remain final-
evaluation algorithms and are intentionally not enabled for production search.

The final evaluation uses the same population size and nominal budgets for all
five MOEAs where a solver is applicable. Every run uses population `105`, `500` generations, mutation off,
and crossover probability `1.0`. The checkpoints correspond to `10,500`,
`31,500` and `52,500` objective evaluations, reached at generations `100`,
`300` and `500`.

| MOEA | Final population | Final configuration |
|---|---:|---|
| `moead` | 105 | Riesz Energy directions, cardinality 105, seed 1, `s = 2 * n_obj`, ASF decomposition, `neighbors = 10`, `prob_neighbor_mating = 0.9`, mutation off |
| `nsga2` | 105 | 500 generations, duplicate elimination enabled, mutation off |
| `nsga3` | 105 | 500 generations, the same Riesz Energy directions as MOEA/D, mutation off |
| `smsemoa` | 105 | 500 generations, mutation off |
| `rvea` | 105 | 500 generations, the same Riesz Energy directions as MOEA/D, `alpha = 2.0`, `adapt_freq = 0.1`, mutation off |

SMS-EMOA is the only intentional exception: the generated hard instances
`scaled_n100_uni_k4`, `k5`, `k8` and `k10` omit it because of its cost. It is
still evaluated on all KC and generated K=2/K=3 instances. Any evaluator can
be restricted manually by adding `"exclude_instance_ids": [...]` to its JSON
entry; without that field it applies to every declared instance.

MOEA/D, NSGA-III and RVEA use the Riesz Energy reference directions with
cardinality 105. The direction matrix is resolved at runtime because its
number of objectives depends on the problem instance. The canonical final
profile is defined in `moea/profile.py` and `configs/moead-profile.json`.

## 6. Search schemes

A search scheme is a generator plus an evaluator. Both schemes share the
evaluator contract in `evaluation/permutation.py`
(`evaluate_permutation_operator`, `evaluate_permutation_cohort`) and the
configured MOEA runner in `experiments/moea_runner.py`.

- **GE** (`mohh search ge`): generational loop over a population of genomes.
  The evaluator ranks candidates against a historical archive of consolidated
  fronts per instance and returns hypervolume ranks.
- **LLaMEA** (`mohh search llamea`): (1+1) loop that proposes, evaluates and
  accepts or rejects a candidate. Feedback is rendered from the ranking
  artifact for the next prompt.

Both persist checkpoints, operands and operators, and can be resumed.

Generated operators and their audit records are stored in generation-scoped
folders. GE uses `candidates/generation-XXXX/`, `archive/records/generation-XXXX/`
and `operators/generation-XXXX/`; LLaMEA uses
`operators/generation-XXXX/`, with `operators/best.py` retained as a pointer to
the current incumbent. This keeps long searches readable without changing
content-addressed identities or resume behavior.

## 7. Module configurations

Configurations are JSON files validated by strict parsers. Examples are under
`configs/`:

- `train-50-ge.json`: canonical GE search configuration (grammar, search block,
  instances, MOEA, seed).
- `llamea/cluster-50-experiment.json`: canonical 50-instance LLaMEA search
  configuration (schema `llamea-experiment-1`).
- `validation/llamea-local-experiment.json`: local validation configuration.
- `validation/final-full-smoke.json`: final evaluation configuration.
- `moead-profile.json`: the canonical MOEA/D profile.
- `grammars/*.bnf`: grammars for GE.

The final evaluation configuration declares `dataset_root`, `manifest_path`,
`dataset_split`, `instance_ids`, `candidates`, `evaluators`, `repetitions`,
`budgets`, `sampling_configuration_id`, `paired_initial_population` and
`provenance`. Paths of the dataset are resolved relative to `dataset_root`, and
`manifest_path` relative to that root.

## 8. Final evaluation

The default final candidate set is `ge`, `llamea`, `cx`, `pmx` and `ox`.
`pbx` and `uobx` are supported optional candidates and can be added in the
final configuration. The complete supported set is `ge`, `llamea`, `cx`,
`pmx`, `ox`, `pbx` and `uobx`. The default final run uses only `Best` for the
generated operator plus `cx`, `pmx` and `ox`. All candidates use the raw
`moeas-BenchMarkApp` statistical protocol.

- **Budgets 10k/30k/50k**: one canonical run of 500 generations (105 individuals
  × 500) with generation-boundary checkpoints at 10 500 (generation 100),
  31 500 (generation 300) and 52 500 (generation 500) nominal evaluations.
  Smaller smoke budgets (8, 16, 24) are used in validation configurations.
- **Seeds**: 31 repetitions (`FINAL_EXPERIMENT_SEEDS = 0..30`) with a paired
  initial population per seed.
- **Variation**: mutation disabled, crossover probability one.
- **Parallelism**: independent cells (candidate × evaluator × instance ×
  repetition) can run concurrently with `"workers": N` in the configuration
  (0 uses every available CPU). Results are returned in the declared order, so
  the output is identical to a sequential run. `search.ge` and `search.llamea`
  accept the same `workers` key for per-generation and per-cohort evaluation.
- **Comparison**: two independent comparisons are produced: `ge` with
  `cx/pmx/ox`, and `llamea` with `cx/pmx/ox`. GE and LLaMEA are not ranked
  against each other by default.
- **Reference**: raw objective coordinates and one common `nadir × 1.1`
  hypervolume reference per MOEA Benchmark `(MOP, m, POF row count)` scenario.
- **Outputs**: one result per budget and frame, consolidated and median fronts
  as `.pof` files (`# N M` header, `f"{value:1.6e}"` rows), a deterministic
  `pofs.zip` archive with the same entries, and a JSON frame payload with
  bounds, diagnostics, fronts, scores and medians. POFs are published under
  `results/raw/<instance>/` and `results/norm/<instance>/`, ordered dynamically
  by instance, frame, budget, candidate, MOEA and repetition. The canonical
  format is `core/pof_format.py`: every generator writes through it, and
  `pof_from_problem(problem, solutions)` builds a POF from any
  `Problem` by evaluating its objective matrix. Every `.pof` contains only the
  MOEA Benchmark body: `# n_points n_objectives`, then objective rows.
  MOHH-specific coordinates are stored in the matching `.pof.json` sidecar,
  including the actual population size, MOEA, run, frame, budget, candidate,
  coordinate space and artifact kind. Readers still accept older POFs with
  embedded `# mohh-pof ...` metadata.
- **Classic crossovers**: all six follow the Chips-n-Salsa definitions
  (checked against its worked examples):
  `cx` exchanges exactly one random cycle (Oliver et al. 1987);
  `pmx` exchanges one shared segment and resolves conflicts by mapping
  (Goldberg & Lingle 1985); `ox` copies one shared segment with circular
  fill after it (Davis 1985); `pbx` swaps a random subset of parent targets
  and fills by target, then opposite target, then leftmost free slot
  (Barecke & Detyniecki 2007); `uobx` keeps masked absolute positions from
  each parent and orders the rest relatively (Syswerda 1991); `ppx` takes
  a left prefix from each parent, `|i-j|+1` elements from the other parent,
  then the remainder in own order (Bierwirth et al. 1996). They are
  registered in `operators/registry.py`; `ox`, `pbx` and `uobx` participate
  in the final frames when a plan declares them, and older plans without
  them remain valid. Diagnostic tests pin each operator to its documented
  Chips-n-Salsa example
  (`tests/unit/test_classic_operators_diagnostics.py`).
- **Operators, individuals and best**: every distinct operator is persisted
  as Python source (`operators/<source_sha256>.py`) with its JSON record;
  the current best is additionally mirrored to `operators/best.py` on each
  checkpoint. Completed runs also write `results/individuals.json` ordered
  by creation (`gen-XXXX/ind-XXXX`) with score, acceptance and hashes.
- **Computational cost and progress**: `core/costs.py::CostTracker` (shared
  by GE and LLaMEA, local and cluster) appends one `progress.txt` line per
  generation/iteration — elapsed/CPU seconds, RSS, system memory, disk
  used/free, GPU memory/utilization/power/voltage/temperature/clock when
  `nvidia-smi` exposes them, CPU clock/cores, LLM calls split into
  input/output/thinking tokens, and MOEA evaluation counts with an explicit
  operations proxy (operations/second; not a hardware FLOP counter) — and
  maintains `costs.json` totals/peaks and replaces `progress.status.txt` at
  every completed generation/iteration. On the cluster, inspect that one-line
  file with `cat results/<run>/progress.status.txt`. GE status carries both
  `best_genome` (reproduction) and `best_phenotype` (interpretation), the
  content hash of the best operator, per-instance `hv_zero_count`, and
  `archive_nadir` vs `cohort_nadir` with `reference_source=cohort`. LLaMEA
  status carries `best_file` (a path relative to the run directory),
  `best_sha256`, `source_preview`, grouped failure counts, `accept_reason`
  and `incumbent_changed`. Sampling is best-effort and never feeds fitness,
  ranking or acceptance. All reported artifact paths are relative to the
  run directory.
- **Per-instance evaluation progress**: GE, LLaMEA and final evaluation also
  append `evaluation-progress.jsonl`, one event per operator/instance cell.
  It records started, completed and failed executions, objective-evaluation
  counts and cache hits without changing ranking. Materialize the current
  operator-by-instance matrix with:

  ```bash
  uv run --no-sync python -m mohh.search.llamea.evaluation_progress \
    results/<run>/evaluation-progress.jsonl --write-snapshot
  ```

  This writes `evaluation-progress.json`; the JSONL file remains the live,
  append-only audit trail and is safe for concurrent cluster workers.

  LLaMEA refreshes `evaluation-progress.totals.json` at checkpoint boundaries.
  The full matrix is refreshed at powers of two and on shutdown.

Each final evaluation run (one per shard on Slurm) publishes `progress.txt`.
Use `watch -n 10 cat <run>/progress.txt`. The worker pool updates the file
at most once every ten seconds on cell completion, plus start and shutdown.
The percentage includes reused cells. ETA uses throughput since this launch.
Completion covers MOEA executions only. Persistence, merging and reporting
can still be running.

Configured LLaMEA runs store standalone checkpoints initially, every 100
checkpoint writes (including retries), and at the target iteration. Keep
each `llamea-delta-2` file with its predecessors back to the nearest full
checkpoint under their original names. The loader verifies the hash chain
and accepts standalone version 1 and earlier `llamea-delta-1` files.

LLaMEA keeps recent decisions in `prompt_history`. Older designs share
`operator_memory` with up to four repeatedly rejected modifications
(at most one third of the window). Matching uses normalized description
text and an acceptance clears the corresponding rejection count.
These experimental hints affect prompts only. Recent decisions take priority.
Set `MOHH_TOKENIZER_JSON` to a local tokenizer.json matching the model.
The GPU launcher sets this automatically. Without the file or the optional
tokenizers package, the budget uses an estimate of three UTF-8 bytes per token.
The prompt budget reserves 256 tokens for server formatting.

Operator resolution is the only method-dependent step
(`experiments/final_operator_resolver.py`): GE artifacts are interpreted from
their phenotype, LLaMEA artifacts are executed in the sandbox.

## 9. Pipeline example

```bash
# 0. Environment
uv sync --locked --group dev

# 1. Generate candidate operators
uv run mohh search ge validate configs/train-50-ge.json
uv run mohh search ge run configs/train-50-ge.json --output-dir results/ge/run1

uv run mohh search llamea validate configs/llamea/cluster-50-experiment.json
MOHH_SANDBOX_BACKEND=docker uv run mohh search llamea run \
  configs/llamea/cluster-50-experiment.json --output-dir results/llm/run1

# 2. Final evaluation over all candidates
MOHH_SANDBOX_BACKEND=docker uv run mohh evaluate final validate fast/final.json
MOHH_SANDBOX_BACKEND=docker uv run mohh evaluate final run fast/final.json \
  --output-dir fast/final \
  --operator-artifact-dir fast/ge/run1 \
  --operator-artifact-dir fast/llm/run1/<run-id>

# 3. Unified raw benchmark analysis: per-run values, common references,
#    median POFs, candidate tables and statistical rank reports.
uv run python scripts/analysis/analyze_pofs.py fast/final --out fast/final/analysis
```

The final run retains frame payloads as audit snapshots. The only scoring
protocol is the raw MOEA Benchmark report under `benchmark/`; snapshots are
evidence and never determine scores, medians or statistical conclusions.

The final evaluation can be resumed with
`uv run mohh evaluate final resume <run_dir> --output-dir <out> --operator-artifact-dir ...`.

## 10. Quality indicators

- **Hypervolume (HV)**: volume of the objective space dominated by a front with
  respect to a reference point (`indicators/`, `analysis/pof/indicators.py`).
  Reference-point modes are `nadir`, `nadir_x1.1` (nadir + 10% of the range, the
  default) and `fijo` (user-supplied vector). Higher is better.
- **Reference directions**: MOEA/D, NSGA-III and RVEA continue to use pymoo's
  `RieszEnergyReferenceDirectionFactory` through
  `moea/reference_directions.py`; that factory generates directions for the
  search and is not the final POF quality indicator above.
- **Optional — inverted generational distance (IGD)**: distance from a
  reference front to the approximation (lower is better). IGD is available for
  analyses that provide a reference front; it is not part of the default final
  evaluation protocol.
- **Ranking**: per instance, HV values are ordered descending and ties receive
  the average rank
  (`ranking/positions.py`); the fitness of a candidate is the mean rank across
  instances. The fitness indicator is selectable through the MOEA
  configuration key `ranking_indicator` (`hypervolume` by default), and the
  choice is recorded in the search ranking snapshot. Final benchmarking uses
  HV only.

## 11. Statistical analysis

- **Descriptive statistics** (`analysis/descriptive.py`): count, missing values,
  mean, median, standard deviation, minimum, maximum and inclusive quartiles;
  missing values are never treated as zero.
- **Inference** (`analysis/inference.py`): percentile bootstrap confidence
  interval of the mean, with configurable confidence (default 0.95), resamples
  (default 2000) and seed (default 0). The procedure uses its own generator and
  does not alter the scientific RNG state.
- **Comparative tables**: the port in `analysis/pof/performance_table.py`
  follows `moeas-BenchMarkApp`/`createIndicatorTable.R`: one table per
  indicator, rows grouped by (MOP, m, POF row count, candidate, configuration), mean and
  sample standard deviation and `n` per MOEA, rank by mean with ties broken by
  declaration order, and a
  one-sided Mann-Whitney U test of the winner against each rival at α = 0.05
  (independent runs, no multiple-testing correction). LaTeX output preserves
  the reference cell marks (`0.5` gray for rank 1, `0.8` for rank 2, `\#` when
  significant) and renders missing cells as `N/A`; CSV and Markdown expose the
  same structured table.
- **31 repetitions**: all run values remain in one HV statistical record per
  scope; the median POF is only an additional representative artifact. A scope
  is never silently merged with another candidate or evaluation configuration.
- **Global comparison**: `analyze_pofs.py` writes HV global-rank
  JSON/Markdown reports and critical-difference PNG diagrams.
  Each report ranks MOEAs per complete `(MOP, m, POF row count)` scenario, then records
  average ranks, Friedman (when applicable), Nemenyi comparisons and the
  critical difference. The result record exposes an immutable generic
  `indicator_values` mapping so adding a catalogued indicator does not require
  duplicating the grouping or report pipeline.

### 11.1 Raw benchmark protocol

The final evaluation scores raw POFs. Its primary comparison groups operators
by the experiment design; an optional view retains MOEA Benchmark grouping by
source POF point count.

- Input POFs must be `artifact=run, space=raw` files with a JSON sidecar (older
  embedded-metadata POFs remain readable). Median, consolidated and normalized
  POFs are rejected. In-memory nondominated filtering leaves source files
  untouched.
- The default group is `(MOP, m, population size, evaluator MOEA, budget)`.
  Candidate/operator is the treatment and repetition is the paired observation;
  different POF point counts do not split a comparison.
- HV uses one reference per default group, computed from the union of its
  nondominated points as `nadir + 0.1 * (nadir - ideal)`. The table's `N`
  column is configured population size, not POF row count.
- For the older MOEA Benchmark grouping by source POF point count, use
  `--grouping moea-benchmark` with `scripts/analysis/analyze_pofs.py`, or set
  `ANALYSIS_GROUPING=moea-benchmark` in the Slurm final launcher. Default:
  `design`.
- Statistics use all 31 HV run values. The median is a representative POF and
  is never substituted for the 31-run sample. Candidate comparison tables are
  written separately for each
  evaluator MOEA, with the operator candidate as the treatment, under
  `benchmark/budgets/<budget>/ge/` and `benchmark/budgets/<budget>/llamea/`.
- The raw Riesz formula is unchanged and is not normalized by POF point count.
  Treat it as secondary descriptive evidence when front cardinalities differ;
  HV is the primary cross-operator metric.

Run it with:

```bash
uv run python scripts/analysis/analyze_benchmark_raw.py \
  <raw-run-pof-directory> \
  --candidate-id <candidate> \
  --configuration-id <configuration> \
  --out <output-directory>
```

The report writes `per-run-values/HV.csv`, the combined audit CSV, common
scenario references, HV median POFs, HV performance tables and
critical-difference reports. The normalized frame snapshots remain available
as audit artifacts and are not another scoring entry point.

## 12. Extending the platform

To add a new problem, generator or MOEA:

1. **Problem**: implement the `Problem` contract (`problems/contracts.py`:
   `n_var`, `n_obj`, `representation`, `evaluate`) and register the builder in
   `problems/registry.py`. Readers for new file formats live under
   `problems/` and return a registered problem.
2. **MOEA**: implement the contract in `moea/contracts.py`, declare
   capabilities in `moea/pymoo_contracts.py` (or a dedicated contract such as
   `moea/moead_contract.py`) and register the adapter in
   `moea/composition.py` through `MoeaRegistration`.
3. **Generator**: implement the proposal loop under `search/<name>/` reusing
   `evaluation/permutation.py`, `experiments/moea_runner.py` and
   `data/dataset_sampling.py` for instance selection. Then expose it in the CLI:
   add its parser builder and handler to `cli/search_methods.py` (one
   `SearchMethodRegistration` entry), implement the parser in
   `cli/_cli_search_commands.py`, and add the handler under `cli/`. The search
   dispatch is driven by that registry, so no `if` chain needs editing.
4. Persist operators through the artifact store (`infrastructure/`), with a
   documented schema and content-addressed identity.
5. Add validation, checkpoint and final-frame tests; publish POFs with the
   shared format.
6. Document the configuration in this README and add an example under
   `configs/`.

## 13. Reproducibility and provenance

- Fully determined by configuration, seeds and the lockfile.
- Artifacts are append-only and content-addressed; each experiment index record
  binds path, size and SHA-256, and `verify` checks identities, files and
  unindexed content (`experiments/artifacts.py`).
- The MOEA/D profile, canonical seeds and budgets are exported by
  `moea/profile.py` and mirrored in `configs/moead-profile.json`.
- Code provenance is captured per run as `code_sha256` and `lock_sha256`.

## 14. Development

```bash
uv sync --locked --group dev
uv run pytest -q
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy
uv run bandit -q -r src/mohh -c pyproject.toml
uv run python scripts/quality/audit_dependencies.py
uv run python scripts/quality/check_code_size.py src/mohh --check
uv run python scripts/quality/check_branch_coverage.py coverage.json --minimum 85

# Complete campaigns (search + final evaluation).
scripts/campaigns/run_ge_campaign.sh
scripts/campaigns/run_llm_campaign.sh
scripts/campaigns/run_llm_vs_ge_campaign.sh
```

Integration tests that require the original KC instances are skipped when the
dataset folder is not available; tests requiring Docker are skipped when the
daemon is not reachable. See `CONTRIBUTING.md` for the gates and contribution rules; the architecture,
extension guide and seeds are in sections 3, 12 and 13 of this document.

### Cluster (SLURM, ixachi)

The commands below assume the repository is already on LUSTRE:

```bash
cd /LUSTRE/<usuario>/LLM-MOHH
```

#### 1. Load the ixachi module and activate the project environment

The cluster module is `python/miniforge`, exactly as documented by ixachi.
The Slurm scripts load it automatically, but load it explicitly on the login
node before using the launchers:

```bash
module load python/miniforge
eval "$(conda shell.bash hook)"
conda activate /LUSTRE/<usuario>/LLM-MOHH/.conda-env
module list
```

The expected environment is:

```text
/LUSTRE/<usuario>/LLM-MOHH/.conda-env
```

Do not use `uv`, `.venv` or an environment under `$HOME` for cluster jobs.

For LLaMEA with the local vLLM server, install the GPU extra once on the
login node:

```bash
WITH_VLLM=1 bash deploy/slurm/ixachi-setup-env.sh
```

Reactivate the environment after the setup command and verify the installation
before submitting a GPU job:

```bash
module load python/miniforge
eval "$(conda shell.bash hook)"
conda activate /LUSTRE/<usuario>/LLM-MOHH/.conda-env
which python
python -c "import vllm; print(vllm.__version__)"
```

`which python` must point to `.conda-env/bin/python`. If setup reports
`[Errno 28] No space left on device`, the vLLM installation is incomplete and
the GPU jobs must not be submitted yet. Check the available space with
`df -h` and `df -ih`, inspect the conda/pip caches, free space according to
the cluster policy, and rerun the setup command.

#### 2. GE search + shared final evaluation

GE is one evolutionary run. Its single coordinator keeps the seed, archive
and ranking, while evaluation tasks use two Ixachi nodes (52 processes per
node). No independent replicas are created:

```bash
bash deploy/slurm/submit-pipeline.sh ge
```

After the GE jobs complete:

```bash
mkdir -p results/final-ge
# Omit --instances to use every manifest entry; use --instances N for a smoke run.
python scripts/analysis/final_ge_config.py \
  results/ge-search/seed-42 \
  --output results/final-ge/final.json \
  --workers 0

CONFIG=results/final-ge/final.json \
OUTPUT=results/final-ge \
ARTIFACT_DIRS=results/ge-search \
NODES=10 MERGE=1 \
bash deploy/slurm-cluster/submit-final.sh
```

The final job creates one balanced shard per node, launches them with `srun`,
uses all assigned CPUs (`52` per ixachi node), and merges the result under
`results/final-ge/benchmark`.

#### 3. LLaMEA search + shared final evaluation

The default configuration is
`configs/llamea/cluster-50-experiment.json`: it uses the same 50 training
instances as GE, runs for `1550` LLaMEA iterations, and resolves `workers: 0`
from the Slurm allocation.

LLaMEA is also one run: one GPU/vLLM coordinator and evaluation workers on two
allocated nodes. Set `FINAL_EVAL=0` so the final evaluation is submitted
afterward as one shared multinode CPU job:

```bash
export FINAL_EVAL=0
bash deploy/slurm/submit-pipeline.sh llm
```

The defaults are `LLM_NODES=2`, `LLM_TASKS_PER_NODE=52` and `SHARDS=2` for
the final evaluation. LLaMEA uses one `gpu` node for the sole vLLM/search
coordinator and two CPU-only `ixachi` nodes for 104 evaluation workers; it
does not request two GPUs. Keep
`LLM_REPLICAS=1`; values greater than one are rejected because they are
independent experiments, not acceleration.

Generated crossovers remain isolated with Bubblewrap. The cluster path keeps
one Bubblewrap namespace per operator evaluation and forks a fresh bounded
child for each crossover batch, avoiding repeated namespace and interpreter
startup while preserving process isolation and the configured CPU, memory and
output limits.

After the LLaMEA jobs complete, create the final configuration from a
completed LLaMEA run and submit the shared final evaluation:

```bash
mkdir -p results/final-llm
# Omit --instances to use every manifest entry; use --instances N for a smoke run.
python scripts/analysis/final_llm_vs_classics.py \
  results/llm-search/seed-42 \
  --output results/final-llm/final.json \
  --workers 0

CONFIG=results/final-llm/final.json \
OUTPUT=results/final-llm \
ARTIFACT_DIRS=results/llm-search \
NODES=10 MERGE=1 \
bash deploy/slurm-cluster/submit-final.sh
```

The final LLaMEA results are stored under `results/final-llm/benchmark`.
`NODES` is capped automatically by the number of nodes reported by `sinfo`;
if the requested nodes are busy, Slurm leaves the job pending until the
allocation is available.

The final GE and LLaMEA comparisons use the same dataset contract: both
searches use the 50-instance training split (`configs/train-50-ge.json` and
`configs/llamea/cluster-50-experiment.json`), and both final-evaluation
builders default to all instances in `data/mqap/test-manifest.json`. They
also share the canonical 31 repetitions (seeds `0..30`) and MOEA profile.
Smoke configurations are intentionally kept only as test fixtures and are not
part of the execution surface documented here.

## 15. References

- [MOHH-Specialized-Operators](https://github.com/AdrianMP1/MOHH-Specialized-Operators):
  reference scientific logic (hypervolume ranking, consolidated front, `.pof`
  format and the hierarchical permutation grammar).
- [moeas-BenchMarkApp](https://github.com/CibrianA04/moeas-BenchMarkApp):
  quality indicators (HV and Riesz) and indicator tables.
- [Chips-n-Salsa](https://github.com/cicirello/Chips-n-Salsa): official
  permutation operators ported into the operator registry.
- [Knowles and Corne, 2000](https://doi.org/10.1007/3-540-36970-8_21):
  KC mQAP instances.

The repository keeps the reference evaluation logic while providing separate
GE and LLaMEA search schemes, configurable MOEA adapters, parallel execution
and SLURM support.

GE exposes its final tournament representatives as `Best`, `Middle`, and
`Worst` in `run.json` under `historical_selection`; the authoritative complete
record remains the generation-scoped archive and checkpoints. LLaMEA exposes
the final tournament winner as `operators/tournament-best.py`. The online
`operators/best.py` remains the incumbent mirror and is not overwritten by
the tournament.

### LLaMEA final historical selection

The 1+1 search uses the current incumbent and proposal for each online
decision. After the configured iteration budget, the completed run performs a
separate final selection over the unique accepted incumbents. It reuses the
stored per-instance fronts; it does not rerun the MOEA. A common CNDF is built
from those incumbents, followed by one `1.1 × nadir` reference, hypervolume and
mean-rank calculation. The selected operator is recorded in
`results/llamea-result.json` under `historical_selection`, including the
candidate IDs, ranks, per-instance values, nadirs, and the flags
`fronts_reused=true` and `reevaluation=false`. The same block is also written
to `results/final-selection.json` for tools that only need the final
selection artifact. `results/llamea-result.json` also records
`selected_operator_sha256`.

This final ranking is separate from the online `best_score` state: the latter
controls the `(1+1)` search, while `historical_selection.best_id` is the
scientific winner among the accepted search trajectory under one common
reference.
