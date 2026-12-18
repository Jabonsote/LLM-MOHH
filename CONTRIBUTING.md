# Contributing

## Gates

Run these before pushing (the same commands run in CI):

```bash
uv sync --locked --group dev
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
uv run mypy
uv run bandit -q -r src/mohh -c pyproject.toml
uv run python scripts/quality/audit_dependencies.py
uv run python scripts/quality/check_code_size.py src/mohh --check
uv run pytest -q --ignore=tests/integration
uv run pytest --cov=mohh --cov-branch --cov-report=json:coverage.json --cov-fail-under=90
uv run python scripts/quality/check_branch_coverage.py coverage.json --minimum 85
```

`pre-commit` runs ruff check and format locally. Do not bypass hooks with `--no-verify`.

## Architecture

Do not add an import edge forbidden by `tests/architecture/test_architecture.py`.
If the architecture must change, change that test first and explain why in the PR.
Third-party libraries stay behind adapters; the CLI only coordinates runs.

## Tests

Put new tests in the matching `tests/<domain>/` directory described in
`tests/README.md`. Use `tests/integration/` only for Docker, model or real-dataset
cases. Code with a branch, parser or data write needs a test that fails when it
breaks.

## Generated state

Do not edit `data/mqap/**`, manifests, `coverage*`, `.artifacts/`, `results/`,
`.venv/` or `*.pof` by hand. Regenerate them through the documented scripts.

## Dependencies

A new dependency or a relaxed gate requires updating `uv.lock`, CI and this file,
with a short justification in the PR.
