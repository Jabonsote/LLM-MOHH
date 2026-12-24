import json
from pathlib import Path

from scripts.analysis.merge_final_shards import _run_directories


def _write_run(path: Path, count: int, status: str) -> None:
    raw = path / "raw"
    raw.mkdir(parents=True)
    (raw / "final-observations.json").write_text(
        json.dumps({"schema": "test", "observations": [{}] * count}),
        encoding="utf-8",
    )
    (path / "status-0000.json").write_text(
        json.dumps({"status": status}), encoding="utf-8"
    )


def test_merge_selects_largest_run_per_shard(tmp_path):
    shard = tmp_path / "shard-00" / "experiment" / "runs"
    _write_run(shard / "seed-0", 2, "failed")
    _write_run(shard / "seed-0-run-02", 3, "failed")

    assert _run_directories(tmp_path) == [shard / "seed-0-run-02"]
