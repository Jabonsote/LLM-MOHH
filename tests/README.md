# Test layout

The suite is grouped by the component it protects:

- `core/`: storage, identities, arrays, fronts, manifests and shared utilities.
- `configuration/` and `data/`: configuration loading and dataset contracts.
- `grammar/` and `operators/`: grammar mapping and permutation operators.
- `moea/`: MOEA registries, adapters and checkpoint contracts.
- `ranking/`: archives, indicators and historical ranking.
- `search/ge/` and `search/llamea/`: both search engines and their persistence.
- `evaluation/`: final evaluation, observations and execution plans.
- `experiments/` and `checkpoints/`: experiment/run persistence and resumes.
- `infrastructure/` and `cluster/`: sandboxes, queues and distributed workers.
- `cli/`, `analysis/`, `telemetry/`: user-facing commands and reporting.
- `integration/`: tests requiring external services, Docker or real datasets.
- `unit/`: small cross-component contract tests that do not belong to one domain.

All test modules now live under a component directory; `integration/` is kept
separate because it may require Docker, a model server or a complete dataset.
The default `pytest` discovery remains recursive. Run a component directly, for
example:

```bash
pytest -q tests/search/ge
pytest -q tests/search/llamea
pytest -q tests/evaluation
pytest -q tests/integration
```

For the fast repository gate, use the project environment and omit integration
tests:

```bash
.venv/bin/pytest -q --ignore=tests/integration
```
