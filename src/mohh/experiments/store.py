"""Content-addressed experiment folders with append-only run artifacts."""

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mohh.core.identity import config_id
from mohh.core.storage import write_new_text
from mohh.experiments.artifacts import ArtifactStore


@dataclass(frozen=True)
class ExperimentRun:
    """One isolated run directory beneath a configuration-hash experiment."""

    experiment_id: str
    run_id: str
    directory: Path

    @property
    def artifacts(self) -> ArtifactStore:
        return ArtifactStore(self.directory, self.experiment_id, self.run_id)

    def verify_artifacts(self) -> tuple[dict[str, Any], ...]:
        """Verify each indexed artifact against its recorded path, size and hash."""
        return self.artifacts.verify()

    def verify(self) -> tuple[dict[str, Any], ...]:
        """Verify hash-derived experiment metadata and every indexed artifact."""
        experiment = self.directory.parent.parent
        configuration = json.loads((experiment / "configuration.json").read_text())
        provenance = json.loads((experiment / "provenance.json").read_text())
        expected_id = config_id(
            {"configuration": configuration, "provenance": provenance}
        )
        metadata = json.loads((experiment / "experiment.json").read_text())
        if expected_id != self.experiment_id or metadata != {
            "schema": "experiment-1",
            "experiment_id": self.experiment_id,
        }:
            raise ValueError("experiment metadata identity check failed")
        return self.verify_artifacts()

    def write_artifact(
        self, category: str, name: str, content: bytes
    ) -> dict[str, Any]:
        """Atomically persist an artifact and a hash-index record."""
        return self.artifacts.write(category, name, content)

    def publish_status(
        self, status: str, details: dict[str, Any] | None = None
    ) -> Path:
        """Append a numbered status snapshot without rewriting prior evidence."""
        if status not in {
            "created",
            "running",
            "completed",
            "partial",
            "failed",
            "interrupted",
        }:
            raise ValueError("unsupported experiment status")
        snapshots = sorted(self.directory.glob("status-*.json"))
        sequence = len(snapshots)
        payload = {
            "schema": "experiment-status-1",
            "experiment_id": self.experiment_id,
            "run_id": self.run_id,
            "sequence": sequence,
            "status": status,
            "details": details or {},
        }
        path = self.directory / f"status-{sequence:04}.json"
        _publish_json_once(path, payload)
        return path


class ExperimentStore:
    """Create hash-named experiment roots and uniquely identified run folders."""

    def __init__(self, root: Path):
        self.root = root

    def create_run(
        self,
        configuration: dict[str, Any],
        provenance: dict[str, Any],
        seed: int,
    ) -> ExperimentRun:
        if type(seed) is not int or seed < 0:
            raise ValueError("run seed must be a non-negative integer")
        experiment_id = config_id(
            {"configuration": configuration, "provenance": provenance}
        )
        experiment = self.root / experiment_id
        experiment.mkdir(parents=True, exist_ok=True)
        _publish_json_once(experiment / "configuration.json", configuration)
        _publish_json_once(experiment / "provenance.json", provenance)
        _publish_json_once(
            experiment / "experiment.json",
            {"schema": "experiment-1", "experiment_id": experiment_id},
        )
        run_id = f"seed-{seed:010d}-{uuid.uuid4().hex[:12]}"
        directory = experiment / "runs" / run_id
        directory.mkdir(parents=True, exist_ok=False)
        run = ExperimentRun(experiment_id, run_id, directory)
        run.publish_status("created", {"seed": seed})
        return run


def _publish_json_once(path: Path, payload: dict[str, Any]) -> None:
    encoded = (
        json.dumps(
            payload, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2
        )
        + "\n"
    )
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError(f"immutable experiment metadata differs: {path.name}")
        return
    try:
        write_new_text(path, encoded)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != encoded:
            raise ValueError(f"immutable experiment metadata differs: {path.name}")
