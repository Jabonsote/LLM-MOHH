# Development guide

Technical guide for working on LLM-MOHH. Scientific logic lives in `src/mohh`;
the CLI and the scripts are thin interfaces over it.

## Environment

```bash
uv sync --locked --group dev
uv run pytest -q
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy
```

Python `>=3.11,<3.14`. Runtime dependencies: `numpy`, `pymoo`, `rfc8785`.
`scipy` is available transitively through the lockfile.

## Architecture

Layered, dependency-inverted, acyclic:

```
problems -> operators/grammar -> moea -> evaluation -> ranking
                                               ^
search/ge, search/llamea  ----------------------+
experiments (orchestration)  ->  cli (thin facade)
adapters (pymoo)  <-  infrastructure (LLM, sandbox, artifacts)
```

A static test (`tests/test_architecture.py`) enforces the import graph and
forbids scientific modules from importing the CLI. Keep modules small: the CI
gate `scripts/quality/check_code_size.py` enforces module, function and class
limits.

## Single sources of truth

- **Fitness / ranking**: `evaluation/history.py` (`HistoricalRankingLedger`)
  and `ranking/`. The indicator is selectable with the MOEA key
  `ranking_indicator` (`hypervolume` default, `riesz` optional).
- **Consolidated front and `.pof`**: `evaluation/final_fronts.py`,
  `evaluation/_final_scaling.py`, `evaluation/_final_scoring.py` and
  `experiments/final_pof.py`. Do not duplicate normalization or POF writing.
- **MOEA adapters**: `moea/`. MOEA/D keeps its canonical profile; every other
  pymoo adapter keeps pymoo's own defaults.
- **Instance selection**: `dataset_sampling.py` (`DatasetSelection`,
  `select_instances`, `incremental_schedule`), shared by every generator.

## Adding a generator

1. Create `search/<name>/` with the proposal loop, reusing
   `evaluation/permutation.py` and `experiments/moea_runner.py`.
2. Persist candidates and operators through `infrastructure/` artifact stores
   with a documented schema and content-addressed identity.
3. Add a configuration model and a strict parser, plus an example under
   `configs/`.
4. Write tests for configuration validation, checkpoint round trips and the
   final-frame path, and document the configuration in the README.

## Adding a MOEA

1. Implement the contract in `moea/contracts.py`.
2. Declare capabilities in `moea/pymoo_contracts.py` or a dedicated contract.
3. Register it in `moea/composition.py` with `MoeaRegistration`.
4. For non-MOEA/D pymoo algorithms, keep pymoo's defaults and inject only
   crossover and mutation.

## Adding a problem

Implement the `Problem` contract (`n_var`, `n_obj`, `representation`,
`evaluate`), register the builder in `problems/registry.py`, and add a reader
under `problems/` for any new file format.

## Dataset

- `data/mqap/kc/original/`: 22 original KC instances (public test).
- `data/mqap/generated/train/`: 100 synthetic instances (default training).
- `data/mqap/generated/test/`: 22 synthetic test instances, with scaled hard
  variants under `test/hard/`.
- Generator and dataset parameters: `data/mqap/generated/README.md`.

## Seeds and reproducibility

Every search persists its seed (and any sampling seed) in the resolved
configuration and checkpoints. Dataset subsets are deterministic for a given
`(mode, fraction, seed)` and are recorded in the resolved configuration.

## Commits

- One logical change per commit, with an emoji prefix
  (`🐛 fix`, `🎯 profile`, `📐 indicator`, `⚖️ dataset`, `🧪 tests`,
  `📚 docs`, `🧹 cleanup`, `🚚 move`).
- Run the full gate (tests, ruff, format, mypy) before committing.
- Plain pushes to the working branch; never force-push shared history.
