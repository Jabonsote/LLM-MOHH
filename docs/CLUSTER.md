# Cluster ixachi: modules, environment, models and jobs

How this project runs on ixachi, the way the old `MOOHH-R/slurm` scripts did
it: **everything goes through cluster modules**. There is no bare
`python`/`pip`/`uv` from `$HOME` on the jobs; each job loads the module and
activates the project-local conda environment.

## 1. The rule: modules first, `.conda-env` in LUSTRE

```bash
module load python/miniforge
eval "$(conda shell.bash hook)"
conda activate "$SLURM_SUBMIT_DIR/.conda-env"
```

- `python/miniforge` is the cluster module that provides conda/python 3.12.
  Nothing is loaded by default; it must be loaded explicitly, on the login
  node and inside every job.
- `.conda-env/` is a conda prefix **inside this project on LUSTRE**, so the
  same environment is visible from the login node and from compute nodes.
  It never depends on `$HOME` (wiped, invisible to compute nodes) nor on a
  local `.venv` from another machine.
- Jobs call the environment directly: `mohh ...`, `python ...`, and
  `vllm serve ...` from the activated env. No `uv run`, no `uv sync`.

## 2. Environment setup (once, login node)

```bash
bash deploy/slurm/ixachi-setup-env.sh                 # CPU env (GE/final)
WITH_VLLM=1 bash deploy/slurm/ixachi-setup-env.sh      # + vLLM serving
```

For the first GPU/LLaMEA setup from `/LUSTRE/<usuario>/LLM-MOHH`, use
the following complete sequence so pip uses temporary space on LUSTRE rather
than filling `/tmp` or the home directory:

```bash
module load python/miniforge
eval "$(conda shell.bash hook)"
conda activate /LUSTRE/<usuario>/LLM-MOHH/.conda-env

export TMPDIR=/LUSTRE/<usuario>/LLM-MOHH/.pip-tmp
mkdir -p "$TMPDIR"
export PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

WITH_VLLM=1 bash deploy/slurm/ixachi-setup-env.sh
```

When it finishes, verify the environment before submitting a GPU job:

```bash
conda activate /LUSTRE/<usuario>/LLM-MOHH/.conda-env
which python
python -c "import vllm; print(vllm.__version__)"
```

Expected result: Python comes from `.conda-env/bin/python`, `mohh OK` is
printed by setup, and the vLLM import reports its installed version.

`ixachi-setup-env.sh` loads the module, creates `.conda-env/` if needed,
installs the package editable with the `llamea` extra (low-weight: the
search providers + `huggingface_hub` for one-time downloads), adds the
heavy `vllm` extra only with `WITH_VLLM=1`, creates `logs/`, `results/` and
`models/`, and verifies `mohh`, `huggingface_hub` and (optionally) `vllm`.

### Disk-space check before installing vLLM

The vLLM extra is large and can exhaust either the filesystem quota or the
inode quota. Before retrying an installation that reported `No space left on
device`, run these commands from the project root:

```bash
df -h
df -ih
du -sh ~/.cache/pip .conda-env 2>/dev/null
df -h /tmp "$PWD" "$HOME"
df -ih /tmp "$PWD" "$HOME"
```

Do not submit a GPU LLaMEA job until the installation completes and the
active environment verifies vLLM:

```bash
module load python/miniforge
eval "$(conda shell.bash hook)"
conda activate /LUSTRE/<usuario>/LLM-MOHH/.conda-env
python -c "import vllm; print(vllm.__version__)"
```

The setup script places pip's temporary files in `.pip-tmp/` on LUSTRE and
disables pip's download cache. If a previous failed installation left large
temporary files there, inspect them before retrying:

```bash
du -sh .pip-tmp .conda-env 2>/dev/null
```

You rarely run this by hand: the single command below creates the
environment automatically on the very first run.

## 3. Models: downloaded once, only on the login node

Weights live in the persistent root inside the project
(`LLM-MOHH/models/`, override with `MOHH_MODELS_DIR`), named with the
filesystem-safe id (`openai--gpt-oss-20b`, `Qwen--Qwen3-32B-AWQ`,
`RedHatAI--Qwen3.8-27B-MXFP4`). The login node has internet; compute nodes
do not download anything.

- **First ever run (or incomplete weights):** the command below downloads
  the model on the login node and verifies it (config, tokenizer, non-empty
  shards, every shard listed in the index).
- **Already downloaded:** the same command only verifies that the folder is
  complete and goes straight to the job. No download, no waiting.

## 4. The single command: prepare, download-if-needed, run

```bash
bash deploy/slurm/llama-all.sh
bash deploy/slurm/llama-all.sh openai/gpt-oss-20b
MODEL_PROFILE=qwen38-mxfp4 bash deploy/slurm/llama-all.sh
```

`llama-all.sh` (login node only; it refuses to run inside a job):

1. `module load python/miniforge`; prepares `.conda-env` **with vLLM only
   on the first run** (later runs just activate it).
2. `ensure_model(...)`: downloads the weights once, on the login node, when
   they are missing/incomplete; verify-only when already present.
3. Submits **exactly one GPU job** (`llamea-gpu.slrm`): vLLM serves the
   model on `127.0.0.1` of that same node and the LLaMEA search runs
   against it; vLLM is stopped when the search ends.

Resolved reasoning flags and env per model come from
`configs/reasoning.json` (shared with the client, so server and search
agree). Thinking is on by default: gpt-oss always reasons; Qwen3.8 with
`--reasoning-parser qwen3` reasons unless the request sets
`enable_thinking=false`. Set `WAIT=1` to wait for the job and see its tail.

## 5. Jobs (also usable separately)

Every script sources `deploy/slurm/lib/ixachi.sh`: one shared library for
logging (timestamped lines to the `.out`/`.err` files, `SLURM_DEBUG=1` adds
`bash -x`), the job banner (nodes, cpus, partition, memory actually granted),
dynamic worker sizing and a provenance record per run.

The launcher `deploy/slurm/submit-pipeline.sh` sizes each job from the cluster
it runs on and logs the exact `sbatch` command:

```bash
bash deploy/slurm/submit-pipeline.sh ge      # GE search
bash deploy/slurm/submit-pipeline.sh llm     # LLaMEA search (vLLM + search, GPU)
bash deploy/slurm/submit-pipeline.sh final   # final evaluation, sharded
bash deploy/slurm/submit-pipeline.sh all     # searches (+ final when its config exists)
bash deploy/slurm/submit-pipeline.sh status  # my jobs right now
DRY_RUN=1 ...                               # print the sbatch commands
```

By default, each search is one scientific run. The coordinator keeps the
single seed, archive and ranking, while independent candidate/instance MOEA
evaluations are distributed across two nodes:

```bash
bash deploy/slurm/submit-pipeline.sh ge
bash deploy/slurm/submit-pipeline.sh llm
```

The defaults are `GE_NODES=2`, `GE_TASKS_PER_NODE=52`, `LLM_NODES=2`,
`LLM_TASKS_PER_NODE=52` and `SHARDS=2` for the final evaluation. LLaMEA uses
one `gpu` node for its sole vLLM/search coordinator and two CPU-only `ixachi`
nodes for the evaluation workers; it does not request two GPUs. Values
greater than one for `GE_REPLICAS` or
`LLM_REPLICAS` are rejected because they would be independent experiments,
not acceleration. Slurm may still leave a job pending because of QOS limits.

| Stage | Script | Partition | Notes |
|---|---|---|---|
| LLaMEA coordinator, one run | `deploy/slurm/llamea-gpu.slrm` | `gpu` | sole vLLM/search process; paired with the CPU worker job |
| LLaMEA evaluation workers | `deploy/slurm-cluster/llamea-workers.slrm` | `ixachi` | two CPU nodes by default, one process per core, shared LUSTRE queue |
| LLaMEA, combined allocation (optional) | `deploy/slurm-cluster/llamea-multinode.slrm` | `gpu` | requires one GPU per node; not the default |
| LLaMEA, single GPU job | `deploy/slurm/llamea-gpu.slrm` | `gpu` | normal single-node path |
| vLLM persistent server | `deploy/slurm/vllm-server.slrm` | `gpu` | separate, reused server |
| LLaMEA search vs external server | `deploy/slurm/llm-search.slrm` | `ixachi` | `LLAMEA_SERVER_HOST=<node>` |
| GE search | `deploy/slurm/ge-search.slrm` | `ixachi` | CPU |
| GE + final evaluation, one job | `deploy/slurm/ge-final.slrm` | `ixachi` | builds final config from GE output |
| Final evaluation (job array) | `deploy/slurm/final-evaluation.slrm` | `ixachi` | one task per instance shard |
| Full chain | `deploy/slurm/submit-pipeline.sh` | both | searches + final with `afterok` |

### Sizing jobs to the cluster (why not one core per task)

ixachi has 12 nodes, **632 physical cores** (SLURM reports **796 CPUs**
because graphos1 and graphos3 enable 2 threads per core). Verified with
`sinfo -N -l` / `scontrol show nodes`:

| Nodes | Physical cores | SLURM CPUs | Threads/core | RAM |
|---|---|---|---|---|
| nodo1-nodo8 | 52 each (2 x 26 Xeon Gold 5320) | 52 | 1 | 256 GB |
| graphos1 | 56 (2 x 28) | 112 | 2 | ~1 TB |
| graphos2 | 56 (2 x 28) | 112 | 2 | ~1 TB |
| graphos3 | 52 (2 x 26) | 104 | 2 | ~515 GB |
| graphos4 | 52 (2 x 26) | 52 | 1 | ~515 GB |

SMT does not double throughput for CPU-bound pymoo work: count physical
cores when comparing nodes, and prefer the 1-thread nodes (nodo1-8) for the
wide final evaluation. Requesting one core per independent task is the
wrong model for the searches:

- **GE**: a generation is 50 candidates x 100 instances = 5000 independent
  MOEA tasks. Rank 0 remains the single evolutionary process and shared
  historical ledger; workers on two nodes consume those tasks from LUSTRE.
- **LLaMEA**: each iteration proposes one operator and evaluates it on 100
  instances. The GPU coordinator is the only LLM/search process; workers on
  the allocation consume those 100 MOEA tasks.
- **Final evaluation**: the real sweep (31 repetitions x 5 solvers x test
  instances x candidates). It is split into balanced instance shards
  (`scripts/analysis/final_shards.py`), one node per shard, merged afterwards
  (`scripts/analysis/merge_final_shards.py`).

Node shapes are read from the allocation (`SLURM_CPUS_PER_TASK`), never
hardcoded: `workers: 0` in a config resolves to the assigned cores, so the
same configuration runs on a laptop, a 52-core node or a 110-core allocation.
The distributed path is opt-in through the SLURM scripts and
`MOHH_SLURM_QUEUE_ROOT`; when that variable is absent, normal local process
and thread execution is unchanged.

### Persistence during a GE run

## 6. GPU nodes: CUDA/MIG normalization

ixachi may expose the assigned GPU at a physical index, or as a MIG slice
whose ordinal visible to torch is 0. vLLM failures like
`NVMLError_InvalidArgument` or "0 GPUs" come from that. The old
`slurm/llamea-cuda-env.sh` solved it by enumerating candidates (inherited
`CUDA_VISIBLE_DEVICES`, `0`, `1`, MIG UUIDs), probing free memory with
torch, and exporting the visible device with enough free VRAM. If a GPU job
fails with CUDA errors, apply that normalization right after activating
`.conda-env` and before launching vLLM.

## 7. Monitoring

```bash
squeue -u $USER
tail -f logs/mohh-<stage>-<jobid>.out
tail -f logs/mohh-<stage>-<jobid>.err
```

Logs of every job live in `logs/`; the vLLM server log of the single GPU job
lives in `<output>/vllm-server.log`.

## 8. What was rescued from the old project, what was fixed

Rescued (it worked): modules + `.conda-env` in LUSTRE; weights only in the
persistent root, downloaded once on the login; single GPU job with vLLM +
search (`llamea-single.slrm` → `llamea-gpu.slrm`); GPU profiles
(`gpt-oss-20b`, `qwen38-mxfp4`, `qwen3-32b-awq`); `logs/` always created;
reasoning registry shared by server and client.

Fixed (bad practices): no conda assumed by default in the old scripts was
replaced by explicit module+env activation; no `uv` in jobs (`.venv` from
another machine is invisible/unreliable on compute nodes); no downloads on
compute nodes; no separate manual download step: `llama-all.sh` groups
environment, first-time download, verification and submission in one
command.

## 9. Parallelism: one core per MOEA x instance task (GE)

GE evaluation is embarrassingly parallel at the finest grain, exactly like
the old `MOOHH-R/slurm` project (`mohh-generate.slrm`: generation 0 =
50 x 80 = 4 000 independent MOEA tasks; `llamea-single.slrm`:
`FITNESS_WORKERS = CPUs - 4` for vLLM):

- **One task = one (candidate, instance) MOEA run.** The pool is a
  `ProcessPoolExecutor` sized by the resolved workers, so you can request
  as many cores as the node offers and every core gets its own task.
  Results are reassembled in declared order: parallelism never changes
  the science (same seeds, same fronts, same ranking).
- **Processes, not threads, for the heavy path.** pymoo/numpy work is
  CPU-bound and the GIL makes thread pools run on ~1 core (that was the
  102 % CPU / 10 h job 24747). Threads remain only as fallback.
- **Workers rebuild what they need.** The live runner/registry graph is not
  picklable (`mappingproxy` parameters, pymoo dataclass metadata), and the
  grammar operator is a closure. So each task carries picklable data only
  (phenotype tokens, problem, seed, MOEA name + parameters) and the worker
  rebuilds the operator and the default registry/runner inside the process.
  Custom runners that cannot be rebuilt from config (e.g. bound population
  plans, injected callables) automatically use the thread path.

### Choosing workers (dynamic, never fixed)

`workers` in the search config: `0` (the default) means **all assigned
cores**, resolved dynamically from `MOHH_WORKERS` >
`SLURM_CPUS_PER_TASK` > CPU affinity -- the same configuration runs on a
6-core laptop, an 8-core workstation, a 12-core job or a 110-core big node
without touching the config. An explicit number only ever *caps* that
resolution (e.g. to leave headroom for the parent process or a co-resident
server); nothing is anchored to a specific core count.

Sizing rules (as in the old scripts), independent of the actual count:

- Request the cores with `-c N` and leave the config at `workers: 0`:
  the pool takes `min(assigned, tasks)`, so it saturates whatever you
  were given and caps itself on small machines.
- Reserve headroom only when something shares the node: a few cores for
  SLURM/the OS always, and a few more for vLLM tokenization when the
  search shares the GPU node (`workers = cpus - reserve`, via an explicit
  cap or `MOHH_WORKERS`). On an exclusive node, take everything.
- Never request more workers than tasks; a generation of
  population x instances tasks saturates any reasonable node.
- Keep 1 BLAS thread per worker (`OMP_NUM_THREADS=1`) whenever more than
  one worker runs, so numpy does not oversubscribe the assignment.

### Persistence during a GE run

Saving is incremental, not generation-only:

- `candidates/<candidate_id>.json`: one file per evaluated candidate
  (evaluations, per-instance front sizes), written as soon as the candidate
  finishes all its instances. A 50 x 100 generation produces visible files
  from the first candidates onward.
- `progress.txt` + `costs.json`: one cost line per evaluated candidate
  (cumulative objective evaluations, RSS, disk, elapsed), then the usual
  per-generation line at each checkpoint.
- `progress.status.txt`: one-line live status, replaced after every completed
  GE generation or LLaMEA iteration. This is the file to inspect while a job
  runs:

  ```bash
  cat results/ge-search/seed-42/progress.status.txt
  cat results/llm-search/seed-42/progress.status.txt
  ```

  GE adds `best_phenotype`, `best_operator_sha256`, `hv_zero_count`,
  `archive_nadir` vs `cohort_nadir`, and `reference_source` to that line.
  LLaMEA adds `best_file` (relative to the run directory), `best_sha256`,
  `source_preview`, grouped failure counts, `accept_reason` and
  `incumbent_changed`. These are observability fields only: they never feed
  fitness, ranking or acceptance.
- `evaluation-progress.jsonl`: concurrent per-operator/per-instance events
  for GE, LLaMEA and final evaluation. The matrix and counters can be rebuilt
  at any time, including while a job is running:

  ```bash
  uv run --no-sync python -m mohh.search.llamea.evaluation_progress \
    results/llm-search/seed-42/evaluation-progress.jsonl --write-snapshot
  ```
- `checkpoints/generation-XXXX.json`: full resumable snapshot per
  generation (unchanged schema), plus `run.json` with the final ranking at
  the end. GE records the finalist tournament under `historical_selection`
  in `run.json` and keeps the raw top-k history under `archive/`. LLaMEA
  records its final tournament in `results/final-selection.json` and the
  winner source in `operators/tournament-best.py`; `operators/best.py` still
  means the online incumbent. Both tournaments reuse cached fronts with
  `fronts_reused=true` and `reevaluation=false`.

So a long run is inspectable/reanudable at any moment: tail
`progress.txt`, count `candidates/`, and resume from the last checkpoint.


## 10. Canonical final-evaluation profile (immutable)

The final evaluation is fixed by one immutable profile
(`canonical-final-evaluation-v1`, `src/mohh/moea/profile.py`); configs are
generated from it, never hand-tuned per run:

- **Solvers:** MOEA/D, NSGA-II, SMS-EMOA, RVEA, NSGA-III.
- **Repetitions:** 31 per instance/operator/solver, seeds 0..30.
- **Budgets:** 10k/30k/50k nominal evaluations = 10500/31500/52500, captured
  at generations 100/300/500.
- **Population 105 for every solver, 500 generations.** Checkpoints are
  generation boundaries (`budget // population_size`), so population 105 is
  *required* for budget alignment: every solver then checkpoints at the same
  generations (100/300/500) with identical front sizes. pymoo defaults
  (NSGA-II/SMS-EMOA pop 100, NSGA-III/RVEA derived from their reference
  directions) would misalign generations per budget -- a smaller default
  population silently buys extra generations. Same nominal budget for all is
  the fairness contract, and 500 generations is the minimum that captures
  all three checkpoints.
- **Reference directions:** Riesz energy, cardinality 105, seed 1,
  `s = 2 * n_obj` -- shared by MOEA/D (`direction_method=energy`), NSGA-III
  and RVEA (resolved at run time, since the direction matrix shape depends
  on the objective count).
- **Variation:** mutation off (`none`, probability 0) and crossover
  probability 1.0 for every solver, so only the candidate operator varies.
- **Operators:** GE (plus LLaMEA when present) against Chip-and-Salsa
  classics `cx`, `pmx`, `ox`. Frames: `ge_vs_classics`,
  `llamea_vs_classics`, `llamea_vs_ge` (the LLaMEA frames publish only when
  an LLaMEA candidate exists; GE-only runs publish `ge_vs_classics`).

`scripts/analysis/final_ge_config.py` builds configs from this profile
(`--repetitions`/`--first-seed` still override the canonical 31 / seed 0);
`configs/moead-profile.json` mirrors it in the `final_evaluation` block.
