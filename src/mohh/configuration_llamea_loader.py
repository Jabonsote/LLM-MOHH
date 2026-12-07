"""Strict JSON file loader for LLaMEA experiment configuration."""

from __future__ import annotations

import json
from pathlib import Path

from mohh.configuration_llamea_json import (
    reject_duplicate_json_keys,
    reject_nonstandard_json_constant,
)
from mohh.configuration_llamea_models import LLaMEAExperimentConfig


def load_llamea_experiment_config(
    path: Path,
) -> tuple[LLaMEAExperimentConfig, Path]:
    """Load a strict JSON configuration and return its source directory."""
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=reject_nonstandard_json_constant,
            object_pairs_hook=reject_duplicate_json_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read LLaMEA configuration: {path}") from error
    return LLaMEAExperimentConfig.from_mapping(value), path.resolve().parent
