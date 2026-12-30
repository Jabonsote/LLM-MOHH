"""Canonical MOEA/D profile shared by search and final evaluation."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

MOEAD_PROFILE_ID = "moead-riesz-energy-v1"
MOEAD_POPULATION_SIZE = 105
MOEAD_ELITE_SIZE = 15
MOEAD_GENERATIONS = 500
MOEAD_NEIGHBORS = 10
MOEAD_PROB_NEIGHBOR_MATING = 0.9
MOEAD_CROSSOVER_PROBABILITY = 1.0
# MOEA interno: mutación de permutaciones desactivada en el perfil canónico.
MOEAD_MUTATION_ENABLED = False
MOEAD_MUTATION_PROBABILITY = 0.0
MOEAD_ENERGY_SEED = 1
GE_POPULATION_SIZE = 50
GE_GENERATIONS = 30
GE_OFFSPRING_SIZE = 50
GE_ELITE_SIZE = 0
LLM_ITERATIONS = 1550
DEFAULT_SEARCH_MOEA = "moead"
FINAL_EXPERIMENT_SEEDS = tuple(range(31))


def moead_profile_payload() -> dict[str, Any]:
    """Return the canonical MOEA/D profile as JSON-compatible data."""
    return {
        "profile_id": MOEAD_PROFILE_ID,
        "algorithm": "moead",
        "population_size": MOEAD_POPULATION_SIZE,
        "elite_size": MOEAD_ELITE_SIZE,
        "generations": MOEAD_GENERATIONS,
        "reference_directions": {
            "method": "riesz_energy",
            "cardinality": MOEAD_POPULATION_SIZE,
            "seed": MOEAD_ENERGY_SEED,
            "energy_dimension_rule": "s = 2 * n_obj",
        },
        "decomposition": {
            "method": "asf",
            "implementation": "pymoo.decomposition.asf.ASF",
        },
        "neighbors": MOEAD_NEIGHBORS,
        "prob_neighbor_mating": MOEAD_PROB_NEIGHBOR_MATING,
        "crossover_probability": MOEAD_CROSSOVER_PROBABILITY,
        "mutation": {
            "enabled": MOEAD_MUTATION_ENABLED,
            "probability": MOEAD_MUTATION_PROBABILITY,
        },
        "final_experiment": {
            "n_experiments": len(FINAL_EXPERIMENT_SEEDS),
            "seeds": list(FINAL_EXPERIMENT_SEEDS),
        },
        "final_budgets": {
            "nominal-evaluations-10k": 10_500,
            "nominal-evaluations-30k": 31_500,
            "nominal-evaluations-50k": 52_500,
        },
        "final_evaluation": final_evaluation_payload(),
        "search_defaults": {
            "ge": {
                "population_size": GE_POPULATION_SIZE,
                "generations": GE_GENERATIONS,
                "offspring_size": GE_OFFSPRING_SIZE,
                "elite_size": GE_ELITE_SIZE,
            },
            "llamea": {
                "iterations": LLM_ITERATIONS,
            },
        },
    }


def canonical_moea_parameters() -> dict[str, Any]:
    """Return parameters accepted by the MOEA/D registry configuration."""
    return {
        "population_size": MOEAD_POPULATION_SIZE,
        "direction_method": "energy",
        "generations": MOEAD_GENERATIONS,
        "neighbors": MOEAD_NEIGHBORS,
        "prob_neighbor_mating": MOEAD_PROB_NEIGHBOR_MATING,
        "mutation_enabled": MOEAD_MUTATION_ENABLED,
        "mutation_probability": MOEAD_MUTATION_PROBABILITY,
    }


# ---------------------------------------------------------------------------
# Canonical immutable final-evaluation profile
# ---------------------------------------------------------------------------
# Fairness rationale (why every solver shares population_size=105):
#
# Final checkpoints are generation-boundary snapshots: a nominal budget B is
# captured at generation ``B // population_size`` (see
# ``mohh.moea.checkpoints.EvaluationBudgetRecorder``). With the canonical
# budgets 10500/31500/52500 and population 105 that is generations
# 100/300/500 for *every* solver, so generations are directly comparable
# across solvers and front sizes are identical. Population 105 is therefore
# REQUIRED for budget alignment -- it is not a free tuning choice: pymoo
# defaults would misalign the checkpoints (NSGA-II and SMS-EMOA default to
# pop_size=100, so 10500//100 = 105 generations instead of 100; NSGA-III and
# RVEA derive their population from the reference-direction count). Giving
# every solver the same nominal budget at the same generations is the
# fairness contract ("survival of the fairest setup"): no solver gets extra
# generations merely because its default population is smaller.
# ``FINAL_GENERATIONS = 500`` is the minimum that captures all three
# checkpoints (52500 // 105 = 500).
#
# Reference/weight vectors: MOEA/D, NSGA-III and RVEA share the canonical
# Riesz-energy directions (cardinality 105, seed 1, s = 2 * n_obj). MOEA/D
# pins them explicitly through ``direction_method="energy"`` (the config
# schema accepts it and derives population_size=105). NSGA-III/RVEA cannot
# pin directions in JSON parameters: directions depend on the problem's
# objective count (matrix shape (105, n_obj)), which is unknown at config
# time. Their configs therefore keep ``reference_directions=()`` and their
# adapters resolve the default at run time through
# ``effective_reference_directions("energy", n_obj, population_size=105)``
# -- the same directions as MOEA/D (see ``mohh.moea.nsga3`` /
# ``mohh.moea.rvea``). Mutation is OFF for every solver (mutation_id "none",
# probability 0) and crossover probability is 1.0, so the candidate operator
# is the only variation source.

FINAL_PROFILE_ID = "canonical-final-evaluation-v1"
FINAL_SOLVERS: tuple[str, ...] = (
    "moead",
    "nsga2",
    "smsemoa",
    "rvea",
    "nsga3",
)
FINAL_SEEDS: tuple[int, ...] = tuple(range(31))
FINAL_N_EXPERIMENTS = len(FINAL_SEEDS)
FINAL_BUDGETS: Mapping[str, int] = MappingProxyType(
    {
        "nominal-evaluations-10k": 10_500,
        "nominal-evaluations-30k": 31_500,
        "nominal-evaluations-50k": 52_500,
    }
)
FINAL_POPULATION_SIZE = MOEAD_POPULATION_SIZE
FINAL_GENERATIONS = MOEAD_GENERATIONS
FINAL_MUTATION_ID = "none"
FINAL_MUTATION_PROBABILITY = 0.0
FINAL_CROSSOVER_PROBABILITY = 1.0
FINAL_CLASSICAL_METHODS: tuple[str, ...] = ("cx", "pmx", "ox")
FINAL_HARD_GENERATED_PREFIX = "generated:scaled_n100_uni_k"
FINAL_FRAME_IDS: tuple[str, ...] = (
    "ge_vs_classics",
    "llamea_vs_classics",
    "llamea_vs_ge",
)

#: Exact key set of one evaluator entry in a final-run configuration.
FINAL_EVALUATOR_KEYS: frozenset[str] = frozenset(
    {
        "evaluator_moea_id",
        "parameters",
        "mutation_id",
        "mutation_probability",
        "crossover_probability",
    }
)


def _final_evaluator_parameters(solver: str) -> dict[str, Any]:
    if solver == "moead":
        return {
            "population_size": FINAL_POPULATION_SIZE,
            "direction_method": "energy",
            "generations": FINAL_GENERATIONS,
            "neighbors": MOEAD_NEIGHBORS,
            "prob_neighbor_mating": MOEAD_PROB_NEIGHBOR_MATING,
            "mutation_enabled": MOEAD_MUTATION_ENABLED,
            "mutation_probability": MOEAD_MUTATION_PROBABILITY,
        }
    # NSGA-II / SMS-EMOA variants / NSGA-III / RVEA: pin population and generations
    # only. NSGA-III and RVEA keep reference_directions empty so their
    # adapters resolve the canonical Riesz-energy directions (105 points,
    # seed 1) for the problem's objective count at run time.
    parameters = {
        "population_size": FINAL_POPULATION_SIZE,
        "generations": FINAL_GENERATIONS,
    }
    return parameters


def canonical_final_evaluators(
    instance_ids: tuple[str, ...] | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return the five canonical final-evaluation evaluator dicts.

    Each dict matches the exact schema the strict final parser accepts
    (``evaluator_moea_id``/``parameters``/``mutation_id``/
    ``mutation_probability``/``crossover_probability``), in
    :data:`FINAL_SOLVERS` order, with population 105, 500 generations,
    mutation off and crossover probability 1.0. Fresh dicts are returned on
    every call so callers may serialize or tweak them without mutating the
    immutable profile constants.
    """
    hard_instances = {
        instance_id
        for instance_id in (instance_ids or ())
        if str(instance_id).startswith(FINAL_HARD_GENERATED_PREFIX)
    }
    evaluators = []
    for solver in FINAL_SOLVERS:
        evaluator = {
            "evaluator_moea_id": solver,
            "parameters": _final_evaluator_parameters(solver),
            "mutation_id": FINAL_MUTATION_ID,
            "mutation_probability": FINAL_MUTATION_PROBABILITY,
            "crossover_probability": FINAL_CROSSOVER_PROBABILITY,
        }
        if solver == "smsemoa" and hard_instances:
            evaluator["exclude_instance_ids"] = sorted(hard_instances)
        evaluators.append(evaluator)
    return evaluators


def canonical_final_budgets_payload() -> list[dict[str, Any]]:
    """Return the canonical budgets as final-config ``budgets`` entries."""
    return [
        {"budget_id": budget_id, "evaluations": evaluations}
        for budget_id, evaluations in FINAL_BUDGETS.items()
    ]


def canonical_final_repetitions(
    first_seed: int | None = None, repetitions: int | None = None
) -> list[dict[str, int]]:
    """Return canonical repetitions: 31 repeats, seeds 0..30 by default.

    ``first_seed``/``repetitions`` override the canonical start/count (the
    generator CLI exposes them); without overrides the seeds are exactly
    :data:`FINAL_SEEDS`.
    """
    start = FINAL_SEEDS[0] if first_seed is None else first_seed
    count = FINAL_N_EXPERIMENTS if repetitions is None else repetitions
    return [{"repetition": index, "seed": start + index} for index in range(count)]


def final_evaluation_payload() -> dict[str, Any]:
    """Return the canonical final-evaluation profile as JSON-compatible data."""
    return {
        "profile_id": FINAL_PROFILE_ID,
        "solvers": list(FINAL_SOLVERS),
        "n_experiments": FINAL_N_EXPERIMENTS,
        "seeds": list(FINAL_SEEDS),
        "budgets": dict(FINAL_BUDGETS),
        "checkpoint_generations": {
            budget_id: evaluations // FINAL_POPULATION_SIZE
            for budget_id, evaluations in FINAL_BUDGETS.items()
        },
        "population_size": FINAL_POPULATION_SIZE,
        "generations": FINAL_GENERATIONS,
        "reference_directions": {
            "method": "riesz_energy",
            "cardinality": FINAL_POPULATION_SIZE,
            "seed": MOEAD_ENERGY_SEED,
            "energy_dimension_rule": "s = 2 * n_obj",
            "applies_to": ["moead", "nsga3", "rvea"],
            "note": (
                "MOEA/D pins direction_method=energy; NSGA-III/RVEA resolve "
                "the same Riesz-energy directions (105 points, seed 1) at "
                "run time because the direction matrix shape depends on "
                "n_obj, unknown at config time."
            ),
        },
        "mutation": {
            "id": FINAL_MUTATION_ID,
            "probability": FINAL_MUTATION_PROBABILITY,
        },
        "crossover_probability": FINAL_CROSSOVER_PROBABILITY,
        "classical_operators": list(FINAL_CLASSICAL_METHODS),
        "frames": list(FINAL_FRAME_IDS),
        "immutable": True,
        "fairness": (
            "Shared nominal budgets checkpoint at budget//population "
            "generations (100/300/500 at population 105), so population_size "
            "=105 is REQUIRED for every solver and generations>=500 captures "
            "all checkpoints; pymoo defaults (e.g. NSGA-II pop 100) would "
            "misalign generations per budget. Same nominal budget for all "
            "solvers is the fairness contract."
        ),
    }
