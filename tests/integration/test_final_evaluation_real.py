"""Opt-in real test-set smoke for all four final-evaluation frames."""

import os

import pytest

from tests.integration.smoke_configuration import selected_test_instances
from tests.integration.smoke_final import run_final_smoke


@pytest.mark.skipif(not os.getenv("MOHH_OLLAMA_MODEL"), reason="local model opt-in")
def test_final_evaluation_runs_all_frames_on_two_real_kc_test_instances(tmp_path):
    result = run_final_smoke(
        os.environ["MOHH_OLLAMA_MODEL"], tmp_path / "experiment-store"
    )

    assert result["dataset_split"] == "test"
    assert len(result["instances"]) == 2
    assert result["candidate_runs"] == 16
    assert set(result["frame_ids"]) == {
        "ge_vs_classics",
        "llamea_vs_classics",
        "llamea_vs_ge",
        "all",
    }
    assert len(result["frame_snapshot_ids"]) == 4


def test_final_smoke_rejects_a_directory_outside_the_reserved_test_split(tmp_path):
    with pytest.raises(ValueError, match="held-out test split"):
        selected_test_instances(tmp_path)
