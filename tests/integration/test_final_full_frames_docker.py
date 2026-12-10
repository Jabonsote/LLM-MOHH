"""Full four-frame final evaluation executed with Docker-isolated LLaMEA code."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mohh.evaluation.final import evaluate_final_budget_series
from mohh.experiments.configured_final_evaluation import (
    run_configured_final_evaluation,
)
from mohh.experiments.final_operator_resolver import build_final_operator_resolver
from mohh.experiments.final_run_config import parse_final_run_config
from mohh.infrastructure import (
    DockerSandbox,
    GEPermutationArtifact,
    PermutationSourceArtifact,
    SandboxPolicy,
)
from tests.integration.test_llamea_local_model import _INITIAL_CX_SOURCE

CONFIG_PATH = Path("configs/validation/final-full-smoke.json")
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_OBSERVATIONS = 48
SCENARIO_AVAILABLE = Path("plan/ref-cluster/datasets/mqap_original/test").is_dir()


def _docker_ready() -> bool:
    try:
        return (
            subprocess.run(
                ["docker", "info"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def _write_artifact(artifact, tmp_path: Path) -> Path:
    root = tmp_path / f"artifact-{artifact.artifact_sha256[:8]}"
    (root / "operators").mkdir(parents=True)
    payload_path = root / "operators" / f"{artifact.artifact_sha256}.json"
    payload_path.write_text(json.dumps(artifact.to_payload()), encoding="utf-8")
    return root


@pytest.mark.skipif(
    not _docker_ready() or not SCENARIO_AVAILABLE,
    reason="docker daemon or reference dataset unavailable",
)
def test_final_full_frames_publish_llamea_candidate_under_docker(tmp_path):
    config = parse_final_run_config(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    config = replace(config, dataset_root=str(REPOSITORY_ROOT))
    ge_artifact = GEPermutationArtifact.create(("cx", "pmx"))
    llamea_artifact = PermutationSourceArtifact.create(_INITIAL_CX_SOURCE)
    roots = (
        _write_artifact(ge_artifact, tmp_path),
        _write_artifact(llamea_artifact, tmp_path),
    )
    candidates = tuple(
        replace(
            item,
            operator_artifact_id=(
                ge_artifact.artifact_sha256
                if item.method == "ge"
                else llamea_artifact.artifact_sha256
            ),
        )
        for item in config.candidates
    )
    config = replace(config, candidates=candidates)

    resolver = build_final_operator_resolver(
        config.candidates,
        artifact_roots=roots,
        sandbox=DockerSandbox(),
        sandbox_policy=SandboxPolicy(max_seconds=3.0, max_output_bytes=16_384),
    )
    result = run_configured_final_evaluation(
        config, tmp_path / "out", operator_resolver=resolver
    )

    assert result.status == "completed"
    assert len(result.observations) == EXPECTED_OBSERVATIONS
    assert {item.method for item in result.observations} == {
        "cx",
        "ge",
        "llamea",
        "pmx",
    }

    frames = evaluate_final_budget_series(result.observations)
    assert ("nominal-evaluations-24", "all") in frames
    for (budget_id, frame_id), frame in frames.items():
        if frame_id != "all":
            continue
        assert set(frame.candidate_ids) == {"cx", "ge", "llamea", "pmx"}, budget_id
        assert all(np.isfinite(score.hypervolume) for score in frame.scores)
        assert frame.instance_bounds
        assert frame.instance_diagnostics == {}
    assert any("final-frame-all-" in item["path"] for item in result.frame_artifacts)
