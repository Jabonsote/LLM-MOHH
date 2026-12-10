"""Contract tests for malformed GE configuration boundaries."""

from copy import deepcopy

import pytest

from mohh.configuration.ge_validation import parse_configuration


def _valid_mapping():
    return {
        "grammar": "grammars/valid.bnf",
        "search": {
            "population_size": 4,
            "genome_length": 8,
            "generations": 2,
            "offspring_size": 2,
        },
        "instances": [{"id": "train-a", "problem": {"name": "mqap", "parameters": {}}}],
        "moea": {"name": "moead", "parameters": {"neighbors": 2}},
        "evaluation": {"context_id": "smoke"},
    }


@pytest.mark.parametrize("value", [None, [], "config", 42])
def test_root_must_be_mapping(value):
    with pytest.raises(ValueError, match="fields are invalid"):
        parse_configuration(value)


def test_required_root_fields_are_reported_without_mutating_input():
    values = {"grammar": "grammar.bnf"}
    original = deepcopy(values)

    with pytest.raises(ValueError, match="missing required fields"):
        parse_configuration(values)

    assert values == original


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("grammar", "", "grammar path must be a nonempty string"),
        ("grammar", "   ", "grammar path must be a nonempty string"),
        ("grammar", "folder\\grammar.bnf", "grammar path must stay relative"),
        ("grammar", "D:grammar.bnf", "grammar path must stay relative"),
        ("grammar", "./grammar.bnf", None),
        ("search", [], "search must be an object"),
        ("moea", {"name": "moead", "extra": 1}, "moea component fields"),
        ("evaluation", {"context_id": " "}, "context_id must be a nonempty string"),
    ],
)
def test_nested_fields_enforce_path_component_and_context_contracts(
    field, value, message
):
    config = _valid_mapping()
    config[field] = value
    if message is None:
        assert parse_configuration(config)[0] == "grammar.bnf"
    else:
        with pytest.raises(ValueError, match=message):
            parse_configuration(config)


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.0, "7"])
def test_seed_rejects_bool_non_integer_and_out_of_range_values(seed):
    config = _valid_mapping()
    config["seed"] = seed

    with pytest.raises(ValueError, match="seed must be an integer"):
        parse_configuration(config)


@pytest.mark.parametrize(
    ("instances", "message"),
    [
        (None, "instances must be a nonempty list"),
        ([], "instances must be a nonempty list"),
        (
            [{"id": "x", "problem": {"name": "mqap"}, "split": "train"}],
            "only id and problem",
        ),
        ([{"id": "x", "problem": {"name": "mqap"}}] * 2, "IDs must be unique"),
        (
            [{"id": "x", "problem": {"name": "mqap", "parameters": []}}],
            "parameters must be a mapping",
        ),
    ],
)
def test_instance_list_and_component_shapes_are_rejected(instances, message):
    config = _valid_mapping()
    config["instances"] = instances

    with pytest.raises(ValueError, match=message):
        parse_configuration(config)


def test_successful_parse_is_canonical_and_does_not_mutate_nested_input():
    config = _valid_mapping()
    original = deepcopy(config)

    grammar, search, instances, moea, context, seed, selection = parse_configuration(
        config
    )

    assert (grammar, context, seed) == ("grammars/valid.bnf", "smoke", 42)
    assert selection.mode == "all"
    assert search.population_size == 4
    assert instances[0][0] == "train-a"
    assert moea.parameters["neighbors"] == 2
    assert config == original
