"""Create the output directory for a resumed GE run."""

import hashlib
import json
from pathlib import Path
from typing import Any

from mohh.configuration.ge import GEExperimentConfig
from mohh.core.storage import write_new_bytes, write_new_text


def prepare_resume_output(
    output: Path, grammar: bytes, config: GEExperimentConfig, provenance: dict[str, Any]
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "checkpoints").mkdir()
    grammar_hash = hashlib.sha256(grammar).hexdigest()
    write_new_bytes(output / "grammar.bnf", grammar)
    write_new_text(
        output / "config.resolved.json",
        json.dumps(config.resolved(grammar_hash), indent=2) + "\n",
    )
    write_new_text(output / "provenance.json", json.dumps(provenance, indent=2) + "\n")
