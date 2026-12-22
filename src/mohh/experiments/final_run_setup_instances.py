"""Dataset manifest and instance resolution for final evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mohh.data.datasets import verify_manifest
from mohh.experiments.final_run_config import FinalRunConfig
from mohh.problems.contracts import Problem
from mohh.problems.kc import load_kc


def load_final_instances(
    config: FinalRunConfig,
) -> tuple[dict[str, Any], dict[str, tuple[Problem, str]]]:
    """Load the declared instances after validating their manifest and split."""
    root = Path(config.dataset_root).resolve(strict=True)
    manifest_path = Path(config.manifest_path)
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not verify_manifest(root, manifest):
        raise ValueError("final evaluation dataset manifest is invalid")
    records = {item["id"]: item for item in manifest["instances"]}
    if set(config.instance_ids) - records.keys():
        raise ValueError("final evaluation references unknown manifest instances")
    instances: dict[str, tuple[Problem, str]] = {}
    for instance_id in config.instance_ids:
        record = records[instance_id]
        if record["split"] != config.dataset_split:
            raise ValueError("instance split differs from final evaluation config")
        # verify_manifest already hashed this declared file; avoid hashing it
        # again during resolution, while retaining the root-containment check.
        path = (root / record["path"]).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("manifest instance is outside dataset root")
        problem = load_kc(path)
        instances[instance_id] = (problem, record["sha256"])
    return manifest, instances
