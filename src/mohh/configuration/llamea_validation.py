"""Cross-field validation for LLaMEA experiment configuration."""

from __future__ import annotations

from pathlib import Path

from mohh.configuration.models import ComponentConfig
from mohh.infrastructure.sandbox import SandboxPolicy


def validate_relative_source_path(value: str, label: str = "initial source") -> None:
    """Reject absolute or traversing source paths."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or Path(value).is_absolute()
        or ".." in Path(value).parts
    ):
        raise ValueError(f"{label} must be a safe relative path")


def validate_strong_priors(paths: tuple[str, ...], initial_source_path: str) -> None:
    """Reject duplicate or ambiguous strong-prior paths."""
    if not isinstance(paths, tuple) or any(not isinstance(path, str) for path in paths):
        raise ValueError("strong priors must be an immutable tuple")
    if len(set(paths)) != len(paths) or initial_source_path in paths:
        raise ValueError("strong prior source paths must be unique")
    for path in paths:
        validate_relative_source_path(path, "strong prior")


def validate_ledger_filename(value: str | None) -> None:
    """Require the LLM ledger to be a single filename inside the run."""
    if value is None:
        return
    path = Path(value)
    if path.is_absolute() or len(path.parts) != 1 or path.name in {"", ".", ".."}:
        raise ValueError("LLM ledger path must be a filename stored in this run")


def validate_execution(
    moea: ComponentConfig, context_id: str, dataset_split: str, seed: int
) -> None:
    """Validate the MOEA, context, split and seed used by a LLaMEA run."""
    if not isinstance(moea, ComponentConfig):
        raise ValueError("MOEA component is required")
    if not isinstance(context_id, str) or not context_id.strip():
        raise ValueError("evaluation context identity is required")
    if dataset_split not in ("train", "synthetic"):
        raise ValueError("LLaMEA may only consume train or synthetic instances")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be between zero and 2**32 - 1")


def validate_moea_exercises_operator(moea: ComponentConfig) -> None:
    """Require a second generation so the generated operator is actually used."""
    generations = (moea.parameters or {}).get("generations")
    if generations is None:
        return
    if type(generations) is not int or generations < 2:
        raise ValueError(
            "LLaMEA MOEA generations must be at least 2 so the generated "
            "operator is exercised"
        )


def validate_policies(policy: str, sandbox: SandboxPolicy) -> None:
    """Validate feedback policy and sandbox limits."""
    if policy not in ("disabled", "ranking"):
        raise ValueError("feedback policy must be disabled or ranking")
    if not isinstance(sandbox, SandboxPolicy):
        raise ValueError("sandbox policy is required")
