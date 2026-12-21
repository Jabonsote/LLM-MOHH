"""Execution-path tests for the configured final evaluation."""

import json
from dataclasses import fields, replace
from hashlib import sha256

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2  # type: ignore[import-untyped]

from mohh.experiments.configured_final_evaluation import (
    run_configured_final_evaluation,
)
from mohh.experiments.final_plan_reader import read_final_evaluation_plan
from mohh.moea.composition import default_moea_registry
from mohh.moea.pymoo_adapter import MoeaCapabilities
from tests.evaluation.test_configured_final_evaluation import _configured_final_setup

_TIMING_FIELDS = frozenset({"moea_elapsed_ns", "adapter_setup_ns", "pymoo_run_ns"})

# Captured from the code before the registry injection and plan-id caching
# changes: the scientific outputs of this tiny final configuration must not move.
_EXPECTED_PLAN_ID = (
    "final-plan-v1:4dcb8d2b63d0095ff08943c9cc342e62ccc5945bcd5c9a4855a7543ad4497da6"
)
_EXPECTED_OBSERVATION_DIGESTS = (
    "3d270008828218723762bc56f35dd45349f24ff1b1d461d633fe172a0701a4af",
    "36b1fc3eaeae951a05a3daa38c18ea044a7d9562c54d88106bc36c027fde8f7d",
    "56b8bc918e0ea23b07c426639c64fcc726010d1b086dc71fcbbb3cc66e66d00b",
    "f960a9582adb1ef56451edc7113be3fecc59bc82b33d64a0a2391858e83ad559",
    "39413fa1c3624183b5db2a27bea1b54773bfcf681ef6b762fdb9471fc28eae08",
    "266745cd8bcea2791db0c15470b6576cf49bd52fba40f943a5bd491d007fdbfe",
    "b7b7734042ba5105261ae3d96b811c5240a092feefd8b2034ffbcea42b2f8edf",
    "3b9195b3fd4a18161cdaeff1c02cdaf38f47b01024394fadb393b330b3eed0de",
    "fa21fcc65a11cbcffd7ac6f0ff9ed0c46da03e85aa154b6d51ee14e37a178376",
    "1cf5dc6d8369eaada27558b40fe8ace7624fcdf4e46a9ae3d69464fde16b1e40",
    "5022ee9e0340f1c92dce1e1eae660806d4735ff474089af2602cd44f89d9ad22",
    "a557a0df46d5b1edc704a5af22d698496531fbe15ac105afae068cf7b5104feb",
    "0b125540f9dec5b4f58252150b8c27727fd4ff8cf344cf187a29b2ed4c1a24e7",
    "66e211e072c8fb1c5b7c8c44514019068929a8e9dc7115ae75b7b701444e05da",
    "c1a44ddbbfe4e1808fe1914a5509dae6db4ffcdac25c721ac83247c8faef84aa",
    "e6ff9784709476aee3aebc5f106c1cc2069d3c65363f0e9e945366143706af8d",
)


def test_run_cell_uses_the_injected_registry(tmp_path):
    config, operators = _configured_final_setup(tmp_path)
    built = []

    def factory(moea_config, sampling, crossover, mutation):
        built.append(moea_config)
        options = (
            {}
            if moea_config.population_size is None
            else {"pop_size": moea_config.population_size}
        )
        return NSGA2(
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            eliminate_duplicates=moea_config.eliminate_duplicates,
            **options,
        )

    registry = default_moea_registry().register_pymoo(
        "sentinel-nsga2",
        MoeaCapabilities("sentinel-nsga2", ("permutation",), supports_checkpoints=True),
        factory,
    )
    evaluator = replace(config.evaluators[0], evaluator_moea_id="sentinel-nsga2")
    sentinel_config = replace(config, evaluators=(evaluator, config.evaluators[1]))

    result = run_configured_final_evaluation(
        sentinel_config,
        tmp_path / "sentinel-results",
        operator_resolver=lambda candidate: operators[candidate.operator_id],
        registry=registry,
    )

    assert result.status == "completed"
    assert len(result.observations) == 16
    assert len(built) == 4
    (progress,) = (tmp_path / "sentinel-results").rglob("progress.txt")
    assert "100.00%" in progress.read_text()
    assert "Remaining   0" in progress.read_text()


def test_tiny_final_config_published_observations_are_unchanged(tmp_path):
    config, operators = _configured_final_setup(tmp_path)
    result = run_configured_final_evaluation(
        config,
        tmp_path / "results",
        operator_resolver=lambda candidate: operators[candidate.operator_id],
    )
    plan = read_final_evaluation_plan(
        result.run.directory / "raw" / "final-evaluation-plan.json"
    )

    assert plan.plan_id == _EXPECTED_PLAN_ID
    assert (
        tuple(_observation_digest(item) for item in result.observations)
        == _EXPECTED_OBSERVATION_DIGESTS
    )


def _observation_digest(observation) -> str:
    payload = {
        field.name: _json_value(getattr(observation, field.name))
        for field in fields(observation)
        if field.name not in _TIMING_FIELDS
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def _json_value(value):
    if isinstance(value, np.ndarray):
        return {
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "data": value.tolist(),
        }
    return value
