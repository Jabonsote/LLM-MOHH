"""Canonical MOEA/D profile shared by search and final evaluation."""

from typing import Any

MOEAD_PROFILE_ID = "moead-riesz-energy-v1"
MOEAD_POPULATION_SIZE = 50
MOEAD_PARENT_POPULATION_SIZE = 50
MOEAD_OFFSPRING_POPULATION_SIZE = 50
MOEAD_ELITE_SIZE = 15
MOEAD_GENERATIONS = 300
MOEAD_NEIGHBORS = 10
MOEAD_PROB_NEIGHBOR_MATING = 0.9
MOEAD_CROSSOVER_PROBABILITY = 1.0
MOEAD_MUTATION_ENABLED = False
MOEAD_MUTATION_PROBABILITY = 0.0
MOEAD_WEIGHT_EPSILON = 1e-6
MOEAD_ENERGY_SEED = 1
GE_POPULATION_SIZE = 50
GE_GENERATIONS = 30
GE_OFFSPRING_SIZE = 50
LLM_ITERATIONS = 1500
DEFAULT_SEARCH_MOEA = "moead"
FINAL_EXPERIMENT_SEEDS = tuple(range(31))


def moead_profile_payload() -> dict[str, Any]:
    """Return the canonical MOEA/D profile as JSON-compatible data."""
    return {
        "profile_id": MOEAD_PROFILE_ID,
        "algorithm": "moead",
        "population_size": MOEAD_POPULATION_SIZE,
        "mu": MOEAD_PARENT_POPULATION_SIZE,
        "lambda": MOEAD_OFFSPRING_POPULATION_SIZE,
        "elite_size": MOEAD_ELITE_SIZE,
        "generations": MOEAD_GENERATIONS,
        "reference_directions": {
            "method": "riesz_energy",
            "cardinality": MOEAD_POPULATION_SIZE,
            "seed": MOEAD_ENERGY_SEED,
            "energy_dimension_rule": "s = 2 * n_obj",
            "zero_weight_epsilon": MOEAD_WEIGHT_EPSILON,
        },
        "decomposition": {
            "method": "asf",
            "zero_weight_epsilon": MOEAD_WEIGHT_EPSILON,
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
            "nominal-evaluations-5k": 5_000,
            "nominal-evaluations-15k": 15_000,
            "nominal-evaluations-25k": 25_000,
        },
        "search_defaults": {
            "ge": {
                "population_size": GE_POPULATION_SIZE,
                "generations": GE_GENERATIONS,
                "offspring_size": GE_OFFSPRING_SIZE,
                "elite_size": MOEAD_ELITE_SIZE,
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
