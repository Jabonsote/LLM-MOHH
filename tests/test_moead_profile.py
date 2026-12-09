"""Tests for the canonical MOEA/D profile and zero-safe ASF."""

import json
from pathlib import Path

import numpy as np
import pytest

from mohh.moea import MoeadRunConfig, SafeASFDecomposition
from mohh.moea.mutation import profile_mutation
from mohh.moea.profile import FINAL_EXPERIMENT_SEEDS, moead_profile_payload
from mohh.moea.reference_directions import (
    direction_count,
    effective_reference_directions,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_profile_payload_locks_canonical_moead_values():
    payload = moead_profile_payload()

    assert payload["profile_id"] == "moead-riesz-energy-v1"
    assert payload["population_size"] == 50
    assert payload["mu"] == 50
    assert payload["lambda"] == 50
    assert payload["elite_size"] == 15
    assert payload["generations"] == 300
    assert payload["reference_directions"]["method"] == "riesz_energy"
    assert payload["reference_directions"]["cardinality"] == 50
    assert payload["crossover_probability"] == 1.0
    assert payload["mutation"]["enabled"] is False
    assert payload["mutation"]["probability"] == 0.0
    assert len(payload["final_experiment"]["seeds"]) == 31
    assert payload["search_defaults"]["ge"] == {
        "population_size": 50,
        "generations": 30,
        "offspring_size": 50,
        "elite_size": 15,
    }
    assert payload["search_defaults"]["llamea"] == {"iterations": 1500}


def test_external_profile_json_matches_canonical_seeds():
    profile = json.loads(
        (REPOSITORY_ROOT / "configs/moead-profile.json").read_text(encoding="utf-8")
    )

    assert profile["profile_id"] == "moead-riesz-energy-v1"
    assert profile["population_size"] == 50
    assert profile["final_experiment"]["seeds"] == list(FINAL_EXPERIMENT_SEEDS)
    assert profile["search_defaults"] == moead_profile_payload()["search_defaults"]


def test_safe_asf_clips_zero_weights():
    decomposition = SafeASFDecomposition()
    values = decomposition.do(
        np.array([[1.0, 2.0]]),
        np.array([[0.0, 1.0]]),
        ideal_point=np.array([0.0, 0.0]),
    )

    assert values[0] == pytest.approx(1_000_000.0)


def test_riesz_energy_cardinality_is_independent_of_objective_count():
    two = effective_reference_directions("energy", 2, population_size=5)
    three = effective_reference_directions("energy", 3, population_size=5)

    assert two.shape == (5, 2)
    assert three.shape == (5, 3)


def test_default_moead_run_config_is_canonical():
    config = MoeadRunConfig()

    assert config.direction_method == "energy"
    assert config.population_size == 50
    assert config.generations == 300
    assert config.neighbors == 10
    assert config.prob_neighbor_mating == 0.9
    assert config.mutation_enabled is False
    assert config.mutation_probability == 0.0


def test_mutation_profile_default_is_off():
    assert type(profile_mutation(False, 0.0)).__name__ == "NoMutation"


def test_direction_count_uses_arbitrary_weight_cardinality():
    assert direction_count(4, None, 50) == 50
    assert direction_count(3, 13, None) == 105
