"""Easy A10 LLM configuration checks for gpt-oss and quantized Qwen models."""

from pathlib import Path

import pytest

from mohh.configuration_llamea import load_llamea_experiment_config

REPO_ROOT = Path(__file__).parents[1]
CONFIG_ROOT = REPO_ROOT / "configs" / "validation" / "a10"


@pytest.mark.parametrize(
    ("filename", "model"),
    [
        ("llamea-gpt-oss-20b.json", "gpt-oss:20b"),
        ("llamea-qwen-quantized.json", "qwen4:8b-q4_K_M"),
    ],
)
def test_a10_generation_config_is_valid_and_easy_to_configure(filename, model):
    config, directory = load_llamea_experiment_config(CONFIG_ROOT / filename)

    assert config.generation.provider == "ollama"
    assert config.generation.model == model
    assert config.generation.endpoint == "http://127.0.0.1:11434"
    assert config.generation.parameters == (("num_predict", 1024), ("temperature", 0))
    assert config.generation.max_requests == 3
    assert config.generation.ledger_path == "llm-ledger.jsonl"
    assert config.search.iterations == 1
    assert config.seed == 42

    source = config.read_initial_source(directory)
    assert source.decode("utf-8").startswith("def crossover")
