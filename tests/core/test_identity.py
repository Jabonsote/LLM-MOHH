"""Independent identity contracts; not a scientific regression test."""

import pytest

from mohh.cli.main import main
from mohh.core.identity import config_id, experiment_id


def test_key_order_is_irrelevant():
    assert config_id({"seed": 42, "budget": 10}) == config_id(
        {"budget": 10, "seed": 42}
    )


def test_seed_and_list_order_are_significant():
    assert config_id({"seed": 42}) != config_id({"seed": 43})
    assert config_id({"instances": ["a", "b"]}) != config_id({"instances": ["b", "a"]})


def test_immutable_tuple_configuration_values_use_json_array_identity():
    assert config_id({"budgets": (100, 200)}) == config_id({"budgets": [100, 200]})


def test_equivalent_json_numbers_have_same_identity():
    assert config_id({"temperature": 1.0}) == config_id({"temperature": 1})


@pytest.mark.parametrize("key", ["api_key", "api-key", "APIKey", "client_secret"])
def test_credentials_are_rejected(key):
    with pytest.raises(ValueError, match="secrets"):
        config_id({"provider": {key: "example"}})


def test_token_budget_is_not_treated_as_a_secret():
    assert config_id({"max_tokens": 100})


def test_cli_rejects_duplicate_keys(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"seed":1,"seed":2}', encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["identify", str(config)])
    assert error.value.code == 2


def test_experiment_identity_includes_all_provenance():
    provenance = {
        "dataset_sha256": "a" * 64,
        "code_sha256": "b" * 64,
        "lock_sha256": "c" * 64,
    }
    first = experiment_id({"seed": 42}, **provenance)
    assert first == experiment_id({"seed": 42}, **provenance)
    for key in provenance:
        changed = {**provenance, key: "d" * 64}
        assert experiment_id({"seed": 42}, **changed) != first
    assert experiment_id({"seed": 43}, **provenance) != first


def test_experiment_identity_rejects_short_hashes():
    with pytest.raises(ValueError, match="SHA-256"):
        experiment_id(
            {}, dataset_sha256="abc", code_sha256="b" * 64, lock_sha256="c" * 64
        )


@pytest.mark.parametrize("value", [float("nan"), {1: "bad"}, {"bad": object()}])
def test_unsupported_values_are_rejected(value):
    with pytest.raises(ValueError):
        config_id({"value": value})
