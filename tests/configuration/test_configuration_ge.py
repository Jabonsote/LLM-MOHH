"""Validation of file-based GE experiment configuration."""

from dataclasses import replace

import pytest

from mohh.configuration.ge import GEExperimentConfig


def _mapping():
    return {
        "grammar": "grammars/test.bnf",
        "search": {
            "population_size": 4,
            "genome_length": 8,
            "generations": 2,
            "offspring_size": 2,
        },
        "instances": [
            {
                "id": "train-1",
                "problem": {"name": "mqap", "parameters": {"distance": [[0]]}},
            }
        ],
        "moea": {"name": "moead", "parameters": {"generations": 1}},
        "evaluation": {"context_id": "smoke"},
        "profile": "smoke",
        "seed": 7,
    }


def test_ge_configuration_resolves_immutable_components():
    config = GEExperimentConfig.from_mapping(_mapping())

    assert config.instances[0].instance_id == "train-1"
    assert config.search.generations == 2
    assert config.moea.name == "moead"
    assert config.resolved("a" * 64)["grammar_sha256"] == "a" * 64
    assert config.search.reject_duplicate_phenotypes is True


@pytest.mark.parametrize("name", ["nsga3", "agemoea2"])
def test_ge_production_search_accepts_each_fixed_moea(name):
    values = _mapping()
    values.pop("profile")
    values["moea"] = {"name": "moead", "parameters": {}}
    values["moea"] = {"name": "moead", "parameters": {}}
    values["moea"] = {"name": name, "parameters": {}}

    config = GEExperimentConfig.from_mapping(values)

    assert config.moea.name == name
    assert config.moea.parameters["population_size"] == 105
    assert config.moea.parameters["generations"] == 300


def test_ge_search_rejects_expensive_smsemoa():
    values = _mapping()
    values.pop("profile")
    values["moea"] = {"name": "smsemoa", "parameters": {}}

    with pytest.raises(ValueError, match="search MOEA must be one of"):
        GEExperimentConfig.from_mapping(values)


def test_ge_accepts_extensible_rotating_moea_strategy():
    values = _mapping()
    values.pop("profile")
    values["moea"] = {"name": "moead", "parameters": {}}
    values["moea_strategy"] = {
        "name": "rotating_moea_robust",
        "cycle": [
            {"name": "moead", "parameters": {}},
            {"name": "nsga3", "parameters": {}},
            {"name": "agemoea2", "parameters": {}},
        ],
    }

    config = GEExperimentConfig.from_mapping(values)

    assert config.moea_strategy is not None
    assert [item.name for item in config.moea_strategy.cycle] == [
        "moead",
        "nsga3",
        "agemoea2",
    ]
    assert config.moea_strategy.for_generation(4).name == "nsga3"
    assert config.resolved("a" * 64)["moea_strategy"]["name"] == (
        "rotating_moea_robust"
    )


def test_rotating_strategy_rejects_duplicate_moeas():
    values = _mapping()
    values.pop("profile")
    values["moea_strategy"] = {
        "name": "rotating_moea_robust",
        "cycle": [{"name": "moead"}, {"name": "moead"}],
    }

    with pytest.raises(ValueError, match="duplicates"):
        GEExperimentConfig.from_mapping(values)


def test_random_block_strategy_accepts_a_configured_cycle():
    values = _mapping()
    values.pop("profile")
    values["moea"] = {"name": "moead", "parameters": {}}
    values["moea_strategy"] = {
        "name": "random_moea_blocks_robust",
        "cycle": [
            {"name": "moead"},
            {"name": "nsga3"},
            {"name": "agemoea2"},
        ],
    }
    config = GEExperimentConfig.from_mapping(values)
    assert config.moea_strategy is not None
    assert config.moea_strategy.name == "random_moea_blocks_robust"
    assert config.moea_strategy.block_generations == 100


def test_smoke_profile_survives_dataclass_replacement_and_resolution():
    config = GEExperimentConfig.from_mapping(_mapping())
    replaced = replace(config, seed=99)
    assert replaced.profile == "smoke"
    assert replaced.resolved("a" * 64)["profile"] == "smoke"


def test_duplicate_policy_is_part_of_effective_experiment_identity():
    values = _mapping()
    values["search"]["reject_duplicate_phenotypes"] = False
    relaxed = GEExperimentConfig.from_mapping(values)
    strict = GEExperimentConfig.from_mapping(_mapping())

    assert relaxed.experiment_id("a" * 64, {}) != strict.experiment_id("a" * 64, {})


def test_resolved_moea_budget_lists_remain_json_compatible():
    values = _mapping()
    values["moea"]["parameters"]["evaluation_budgets"] = [10, 20]

    resolved = GEExperimentConfig.from_mapping(values).resolved("a" * 64)

    assert resolved["moea"]["parameters"]["evaluation_budgets"] == [10, 20]


def test_ge_experiment_identity_uses_effective_moea_defaults():
    implicit = _mapping()
    implicit["moea"]["parameters"] = {}
    explicit = _mapping()
    explicit["moea"]["parameters"] = {
        "population_size": 105,
        "direction_method": "energy",
        "generations": 500,
        "neighbors": 10,
        "prob_neighbor_mating": 0.9,
        "mutation_enabled": False,
        "mutation_probability": 0.0,
    }
    provenance = {"code_sha256": "code", "lock_sha256": None}

    first = GEExperimentConfig.from_mapping(implicit).experiment_id(
        "a" * 64, provenance
    )
    second = GEExperimentConfig.from_mapping(explicit).experiment_id(
        "a" * 64, provenance
    )

    assert first == second


@pytest.mark.parametrize(
    "change, message",
    [
        ({"unexpected": True}, "fields are invalid"),
        ({"seed": True}, "seed must be an integer"),
        ({"instances": []}, "nonempty list"),
        ({"evaluation": {"context_id": "x", "budget_id": "x"}}, "only context_id"),
    ],
)
def test_ge_configuration_rejects_invalid_root_fields(change, message):
    values = {**_mapping(), **change}
    with pytest.raises(ValueError, match=message):
        GEExperimentConfig.from_mapping(values)


def test_ge_configuration_rejects_duplicate_instance_ids():
    values = _mapping()
    values["instances"].append(values["instances"][0])

    with pytest.raises(ValueError, match="unique"):
        GEExperimentConfig.from_mapping(values)


@pytest.mark.parametrize(
    "grammar", ["../outside.bnf", "/tmp/absolute.bnf", "C:\\outside.bnf"]
)
def test_ge_configuration_rejects_grammar_paths_outside_config(grammar):
    values = _mapping()
    values["grammar"] = grammar

    with pytest.raises(ValueError, match="relative"):
        GEExperimentConfig.from_mapping(values)
