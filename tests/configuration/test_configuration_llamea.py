"""Validation for configurable and path-safe LLaMEA experiments."""

import json

import pytest

from mohh.configuration.llamea import (
    LLaMEAExperimentConfig,
    load_llamea_experiment_config,
)


def _config():
    return {
        "schema_version": "llamea-experiment-1",
        "profile": "smoke",
        "search": {"iterations": 2, "accept_equal": False, "generation_retries": 1},
        "generation": {
            "provider": "ollama",
            "model": "qwen2.5-coder:7b-instruct",
            "parameters": {"temperature": 0, "num_predict": 512},
            "max_requests": 3,
            "endpoint": "http://127.0.0.1:11434",
        },
        "instances": [
            {"id": "train-1", "problem": {"name": "mqap", "parameters": {"size": 4}}}
        ],
        "moea": {"name": "moead", "parameters": {"generations": 2}},
        "evaluation": {
            "context_id": "llamea-small-local",
            "dataset_split": "synthetic",
        },
        "initial_source": "initial/cx.py",
        "seed": 42,
        "feedback": {"policy": "ranking"},
        "sandbox": {
            "max_seconds": 2,
            "max_output_bytes": 16384,
            "max_memory_bytes": 256000000,
        },
    }


def test_llamea_configuration_round_trips_effective_settings():
    config = LLaMEAExperimentConfig.from_mapping(_config())

    assert config.generation.model == "qwen2.5-coder:7b-instruct"
    assert config.search.iterations == 2
    assert config.instances[0].instance_id == "train-1"
    assert config.feedback_policy == "ranking"
    assert LLaMEAExperimentConfig.from_mapping(config.to_mapping()) == config


@pytest.mark.parametrize("name", ["nsga3", "agemoea2"])
def test_llamea_production_search_accepts_each_fixed_moea(name):
    values = _config()
    values.pop("profile")
    values["moea"] = {"name": name, "parameters": {}}

    config = LLaMEAExperimentConfig.from_mapping(values)

    assert config.moea.name == name
    assert config.moea.parameters["population_size"] == 105
    assert config.moea.parameters["generations"] == 300


def test_llamea_configuration_accepts_saved_provenance_metadata():
    values = _config()
    values.update(
        initial_source_sha256="a" * 64,
        strong_prior_source_sha256=["b" * 64],
        llm_ledger_policy="run-local",
    )
    config = LLaMEAExperimentConfig.from_mapping(values)
    assert config.search.iterations == 2


def test_prompt_ablation_options_round_trip_without_changing_defaults():
    baseline = LLaMEAExperimentConfig.from_mapping(_config())
    assert baseline.search.variation_prompts == "baseline"
    assert baseline.search.prompt_rank_spread is False

    values = _config()
    values["search"].update(
        variation_prompts="simplify_perturb", prompt_rank_spread=True
    )
    configured = LLaMEAExperimentConfig.from_mapping(values)

    assert configured.search.variation_prompts == "simplify_perturb"
    assert configured.search.prompt_rank_spread is True
    assert LLaMEAExperimentConfig.from_mapping(configured.to_mapping()) == configured


def test_llamea_configuration_reads_initial_source_inside_config_root(tmp_path):
    config = LLaMEAExperimentConfig.from_mapping(_config())
    source = tmp_path / "initial" / "cx.py"
    source.parent.mkdir()
    source.write_text("def crossover(a, b, random_seed):\n    return a, b\n")

    assert config.read_initial_source(tmp_path).startswith(b"def crossover")


def test_llamea_configuration_reads_optional_strong_prior_sources(tmp_path):
    values = _config()
    values["strong_priors"] = ["priors/first.py"]
    config = LLaMEAExperimentConfig.from_mapping(values)
    prior = tmp_path / "priors" / "first.py"
    prior.parent.mkdir()
    prior.write_text("def crossover(a, b, random_seed):\n    return b, a\n")

    assert config.read_strong_prior_sources(tmp_path) == (prior.read_bytes(),)
    assert LLaMEAExperimentConfig.from_mapping(config.to_mapping()) == config


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda value: value.update(extra=True), "schema is invalid"),
        (lambda value: value.update(schema_version="future"), "schema is invalid"),
        (lambda value: value.update(initial_source="../outside.py"), "safe relative"),
        (
            lambda value: value.update(strong_priors=["../outside.py"]),
            "strong prior must be a safe relative path",
        ),
        (lambda value: value["sandbox"].update(network=True), "network access"),
        (lambda value: value["feedback"].update(policy="fitness"), "feedback policy"),
        (
            lambda value: value["moea"]["parameters"].update(generations=1),
            "at least 2",
        ),
    ],
)
def test_llamea_configuration_rejects_invalid_options(change, message):
    values = _config()
    change(values)

    with pytest.raises(ValueError, match=message):
        LLaMEAExperimentConfig.from_mapping(values)


def test_llamea_configuration_rejects_duplicate_instances():
    values = _config()
    values["instances"].append(values["instances"][0])

    with pytest.raises(ValueError, match="unique and nonempty"):
        LLaMEAExperimentConfig.from_mapping(values)


def test_llamea_configuration_rejects_duplicate_strong_prior_paths():
    values = _config()
    values["strong_priors"] = ["prior.py", "prior.py"]

    with pytest.raises(ValueError, match="strong prior source paths must be unique"):
        LLaMEAExperimentConfig.from_mapping(values)


def test_llamea_configuration_rejects_resolved_source_path_escape(tmp_path):
    config = LLaMEAExperimentConfig.from_mapping(_config())
    source_root = tmp_path / "config"
    initial_directory = source_root / "initial"
    initial_directory.mkdir(parents=True)
    outside_source = tmp_path / "outside.py"
    outside_source.write_text("outside")
    (initial_directory / "cx.py").symlink_to(outside_source)

    with pytest.raises(ValueError, match="escapes"):
        config.read_initial_source(source_root)


def test_llamea_configuration_rejects_strong_prior_symlink_escape(tmp_path):
    values = _config()
    values["strong_priors"] = ["priors/linked.py"]
    config = LLaMEAExperimentConfig.from_mapping(values)
    source_root = tmp_path / "config"
    prior_directory = source_root / "priors"
    prior_directory.mkdir(parents=True)
    outside_source = tmp_path / "outside.py"
    outside_source.write_text("outside")
    (prior_directory / "linked.py").symlink_to(outside_source)

    with pytest.raises(ValueError, match="escapes"):
        config.read_strong_prior_sources(source_root)


def test_component_parameters_are_deeply_immutable_and_json_serializable():
    values = _config()
    nested = {"size": 4, "options": ["a", {"enabled": True}]}
    values["instances"][0]["problem"]["parameters"] = nested
    config = LLaMEAExperimentConfig.from_mapping(values)

    nested["options"][1]["enabled"] = False
    resolved = config.to_mapping()
    parameters = resolved["instances"][0]["problem"]["parameters"]
    assert parameters["options"][1]["enabled"] is True
    assert parameters["options"] == ["a", {"enabled": True}]


@pytest.mark.parametrize("bad_value", [object(), float("nan"), float("inf")])
def test_component_parameters_reject_non_json_values(bad_value):
    values = _config()
    values["moea"]["parameters"]["unsupported"] = bad_value

    with pytest.raises(ValueError, match="JSON-compatible|non-finite"):
        LLaMEAExperimentConfig.from_mapping(values)


def test_initial_source_must_be_a_regular_file(tmp_path):
    config = LLaMEAExperimentConfig.from_mapping(_config())
    (tmp_path / "initial").mkdir()
    (tmp_path / "initial" / "cx.py").mkdir()

    with pytest.raises(ValueError, match="regular file"):
        config.read_initial_source(tmp_path)


def test_initial_source_size_is_bounded(tmp_path):
    config = LLaMEAExperimentConfig.from_mapping(_config())
    source = tmp_path / "initial" / "cx.py"
    source.parent.mkdir()
    source.write_bytes(b"x" * (1_048_576 + 1))

    with pytest.raises(ValueError, match="1 MiB"):
        config.read_initial_source(tmp_path)


def test_configuration_error_names_missing_and_unknown_fields():
    values = _config()
    values["feedback"].pop("policy")
    values["feedback"]["unexpected"] = True

    with pytest.raises(ValueError, match="missing: policy; unknown: unexpected"):
        LLaMEAExperimentConfig.from_mapping(values)


def test_configuration_file_loader_returns_directory_for_relative_source(tmp_path):
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(_config()), encoding="utf-8")

    config, directory = load_llamea_experiment_config(path)

    assert directory == tmp_path
    assert config.initial_source_path == "initial/cx.py"


def test_configuration_file_loader_rejects_nonstandard_json_numbers(tmp_path):
    path = tmp_path / "experiment.json"
    path.write_text('{"value": NaN}', encoding="utf-8")

    with pytest.raises(ValueError, match="non-standard JSON number"):
        load_llamea_experiment_config(path)


def test_configuration_parser_rejects_non_object_values():
    with pytest.raises(ValueError, match="must be an object"):
        LLaMEAExperimentConfig.from_mapping([])


@pytest.mark.parametrize("contents", [b"{", b"\xff"])
def test_configuration_file_loader_reports_invalid_json_or_encoding(tmp_path, contents):
    path = tmp_path / "invalid.json"
    path.write_bytes(contents)

    with pytest.raises(ValueError, match="cannot read LLaMEA configuration"):
        load_llamea_experiment_config(path)


def test_configuration_file_loader_reports_missing_file(tmp_path):
    with pytest.raises(ValueError, match="cannot read LLaMEA configuration"):
        load_llamea_experiment_config(tmp_path / "missing.json")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("instances", [], "nonempty array"),
        ("moea", {"parameters": {}}, "name is required"),
        ("moea", {"name": "nsga2", "parameters": []}, "must be an object"),
        (
            "evaluation",
            {"context_id": "", "dataset_split": "train"},
            "context identity",
        ),
        ("seed", True, "seed must be"),
        ("initial_source", "", "safe relative path"),
    ],
)
def test_configuration_parser_rejects_invalid_contract_fields(field, value, message):
    values = _config()
    values[field] = value

    with pytest.raises(ValueError, match=message):
        LLaMEAExperimentConfig.from_mapping(values)


def test_configuration_accepts_explicitly_disabled_sandbox_network():
    values = _config()
    values["sandbox"]["network"] = False

    config = LLaMEAExperimentConfig.from_mapping(values)

    assert config.sandbox.network is False


def test_configuration_rejects_absolute_or_nested_ledger_paths():
    values = _config()
    values["generation"]["ledger_path"] = "../shared-events.jsonl"

    with pytest.raises(ValueError, match="filename stored in this run"):
        LLaMEAExperimentConfig.from_mapping(values)
