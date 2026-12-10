"""Per-model LLM behavior registry (reasoning parser, toggles, token limits).

Matching is a case-insensitive substring test on the model id; the first rule
that matches wins and is merged over the defaults. Adding a model only requires
a new block in ``configs/reasoning.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_REGISTRY = Path(__file__).resolve().parents[3] / "configs" / "reasoning.json"


@dataclass(frozen=True)
class ReasoningSpec:
    """Effective behavior declared for one model id."""

    parser: str = ""
    toggle: bool = False
    code_in_reasoning: bool = False
    max_tokens: int = 4096
    server_args: str = ""
    env: dict[str, str] = field(default_factory=dict)

    @property
    def parser_flag(self) -> str:
        """Server flag for the declared reasoning parser, if any."""
        return f"--reasoning-parser {self.parser}" if self.parser else ""


def load_registry(path: Path | None = None) -> dict[str, Any]:
    """Read the JSON registry; a missing file yields empty defaults."""
    selected = path or DEFAULT_REGISTRY
    if not selected.is_file():
        return {}
    value: Any = json.loads(selected.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


@lru_cache(maxsize=256)
def resolve(model: str, path: Path | None = None) -> ReasoningSpec:
    """Return the effective spec for ``model`` (first substring match wins)."""
    data = load_registry(path)
    base = dict(data.get("defaults") or {})
    name = str(model or "").lower()
    for rule in data.get("models") or []:
        match = str(rule.get("match") or "")
        if match and match.lower() in name:
            base.update(rule)
            break
    base.pop("match", None)
    return ReasoningSpec(
        parser=str(base.get("parser") or ""),
        toggle=bool(base.get("toggle", False)),
        code_in_reasoning=bool(base.get("code_in_reasoning", False)),
        max_tokens=int(base.get("max_tokens") or 4096),
        server_args=str(base.get("server_args") or ""),
        env={str(k): str(v) for k, v in (base.get("env") or {}).items()},
    )
