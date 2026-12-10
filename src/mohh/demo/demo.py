"""Backward-compatible facade for the small classical demonstration."""

from typing import Any

from mohh.configuration import DemoConfig
from mohh.core.manifest import manifest_hash, save_run, verify_run
from mohh.experiments.classical import run_classical


def run_demo(method: str, seed: int) -> dict[str, Any]:
    """Execute the default short, sequential run."""
    return run_classical(DemoConfig(operator=method, seed=seed))


def run_experiment(settings: DemoConfig) -> dict[str, Any]:
    """Compatibility alias for the classical experiment use case."""
    return run_classical(settings)


__all__ = [
    "manifest_hash",
    "run_demo",
    "run_experiment",
    "save_run",
    "verify_run",
]
