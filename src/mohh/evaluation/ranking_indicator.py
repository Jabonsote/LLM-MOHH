"""Resolve the ranking indicator declared by a configured MOEA runner."""

from collections.abc import Mapping


def ranking_indicator(run_moea: object, default: str = "hypervolume") -> str:
    """Read ``ranking_indicator`` from a runner's MOEA configuration."""
    config = getattr(run_moea, "_config", None) or getattr(run_moea, "config", None)
    parameters = getattr(config, "parameters", None)
    if not isinstance(parameters, Mapping):
        return default
    value = parameters.get("ranking_indicator", default)
    if value not in ("hypervolume", "riesz"):
        raise ValueError("ranking_indicator must be hypervolume or riesz")
    return str(value)
