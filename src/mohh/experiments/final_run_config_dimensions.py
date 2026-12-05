"""Parsing for repetition and evaluation-budget dimensions."""

from __future__ import annotations

from typing import Any

from mohh.experiments.final_run_config_fields import (
    nonnegative_int,
    object_list,
    require_exact_keys,
    require_unique,
    required_string,
)
from mohh.experiments.final_run_contracts import FinalRunBudget, FinalRunRepetition


def parse_repetitions(value: Any) -> tuple[FinalRunRepetition, ...]:
    entries = object_list(value, "repetitions")
    result = []
    for index, entry in enumerate(entries):
        label = f"repetitions[{index}]"
        require_exact_keys(entry, {"repetition", "seed"}, set(), label)
        result.append(
            FinalRunRepetition(
                nonnegative_int(entry["repetition"], f"{label}.repetition"),
                nonnegative_int(entry["seed"], f"{label}.seed"),
            )
        )
    require_unique(tuple(item.repetition for item in result), "repetition IDs")
    return tuple(result)


def parse_budgets(value: Any) -> tuple[FinalRunBudget, ...]:
    entries = object_list(value, "budgets")
    result = []
    for index, entry in enumerate(entries):
        label = f"budgets[{index}]"
        require_exact_keys(entry, {"budget_id", "evaluations"}, set(), label)
        evaluations = entry["evaluations"]
        if type(evaluations) is not int or evaluations < 1:
            raise ValueError(f"{label}.evaluations must be a positive integer")
        result.append(
            FinalRunBudget(required_string(entry, "budget_id", label), evaluations)
        )
    require_unique(tuple(item.budget_id for item in result), "budget IDs")
    require_unique(tuple(item.evaluations for item in result), "budget evaluations")
    return tuple(result)
