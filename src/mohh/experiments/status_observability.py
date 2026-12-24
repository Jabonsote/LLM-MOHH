"""Pure helpers for compact, best-effort experiment progress fields."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mohh.core.storage import replace_text
from mohh.experiments.artifacts import ARTIFACT_CATEGORIES

MISSING = "-"


def write_human_progress(
    directory: Path, fields: Mapping[str, object], *, kind: str
) -> None:
    """Publish a compact multi-line view without changing machine status."""
    if kind not in {"ge", "llm"}:
        raise ValueError("unsupported progress view")

    def get(key: str, default: object = MISSING) -> str:
        return str(fields.get(key, default)).replace("_", " ")

    lines: tuple[str, ...]
    if kind == "ge":
        lines = (
            "MOHH | GE SEARCH",
            "=" * 48,
            f"phase        : {get('phase').upper()}",
            f"generation   : {get('generation')} / {get('target')} "
            f"({get('generation_percent')}%)",
            f"population   : {get('population')}",
            f"best         : {get('best_id')}",
            f"best score   : {get('best_score')}   rank {get('best_rank')}",
            f"indicator     : {get('ranking_indicator')}",
            f"eval progress: {get('evaluation_progress')} "
            f"({get('evaluation_percent')}%) remaining={get('evaluation_remaining')}",
            f"cohort       : {get('cohort_size')} candidates",
            f"HV zeros     : {get('hv_zero_summary')}",
            f"degenerate   : {get('degenerate_summary')}",
            f"ranking scope: {get('ranking_scope')}",
            f"reference    : {get('reference_multiplier')} x nadir "
            f"({get('reference_source')})",
            f"best phenotype: {get('best_phenotype')}",
        )
    else:
        lines = (
            "MOHH | LLaMEA SEARCH",
            "=" * 48,
            f"phase        : {get('phase').upper()}",
            f"generation   : {get('generation')} / {get('target')}",
            f"operator     : {get('operator_id')}",
            f"proposal id  : {get('proposal_id')}",
            f"family       : {get('operator_family')}",
            f"accepted     : {get('accepted')}",
            f"incumbent    : {get('incumbent')}  score {get('incumbent_score')}  "
            f"rank {get('incumbent_rank')}",
            f"comparison   : {get('comparison_incumbent_id')}",
            f"proposal     : score {get('proposal_score')}  "
            f"rank {get('proposal_rank')}",
            f"delta        : {get('ranking_delta')} ({get('ranking_direction')})",
            f"ranking scope: {get('ranking_scope')}",
            f"indicator     : {get('indicator')}",
            f"eval progress: {get('operator_progress')}",
            f"failures     : {get('generation_failures')} ({get('failure_counts')})",
            f"LLM attempts : {get('llm_attempts')}",
            f"operator file: {get('operator_file')}",
        )
        progress_path = directory / "evaluation-progress.json"
        try:
            totals = json.loads(progress_path.read_text(encoding="utf-8"))["totals"]
            lines += (
                f"cells        : {totals['completed']} completed | "
                f"{totals['running']} running | {totals['failed']} failed | "
                f"{totals['cached']} cached",
            )
        except (FileNotFoundError, OSError, KeyError, TypeError, json.JSONDecodeError):
            pass
    replace_text(directory / "progress.view.txt", "\n".join(lines) + "\n")


def relative_artifact_path(directory: Path, category: str, name: str) -> str:
    """Return an artifact path relative to its run directory."""
    if category not in ARTIFACT_CATEGORIES:
        raise ValueError(f"unsupported artifact category: {category!r}")
    if not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("artifact name must be a relative path")
    return (directory / category / name).relative_to(directory).as_posix()


def compact_values(values: Iterable[object] | None) -> str:
    """Render a short comma-separated value list without spaces."""
    if values is None:
        return MISSING
    parts = [str(value).replace(" ", "_") for value in values]
    return ",".join(parts) if parts else MISSING


def compact_id_list(ids: Sequence[str], limit: int = 8) -> str:
    """Render a bounded sample of identifiers plus the total count."""
    if not ids or limit < 1:
        return MISSING
    sample = [str(item).replace(" ", "_") for item in ids[:limit]]
    suffix = "" if len(ids) <= limit else f",+{len(ids) - limit}"
    return ",".join(sample) + suffix


def id_digest(ids: Iterable[str]) -> str:
    """Return a stable content digest for an identifier sequence."""
    payload = ",".join(str(item) for item in ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def source_preview(artifact: Any) -> str:
    """Extract a one-line function signature from an operator artifact."""
    source = getattr(artifact, "source", None)
    function_name = getattr(artifact, "function_name", "crossover")
    if not isinstance(source, str):
        return MISSING
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"def {function_name}("):
            return stripped.replace(" ", "_").replace("\t", "_")
    return f"def_{function_name}(...)"


def classify_failures(failures: Iterable[Any]) -> dict[str, int]:
    """Group recorded generation failures by stage and cause type."""
    counts: dict[str, int] = {}
    for failure in failures:
        stage = str(getattr(failure, "stage", "unknown")).replace(":", "_")
        cause = str(getattr(failure, "cause_type", "Unknown")).replace(":", "_")
        key = f"{stage}:{cause}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def failure_count(failures: dict[str, int], *needles: str) -> int:
    """Count grouped failures whose key contains any of the given needles."""
    lowered = [needle.lower() for needle in needles]
    return sum(
        count
        for key, count in failures.items()
        if any(needle in key.lower() for needle in lowered)
    )


def derive_accept_reason(state: Any, scores: Sequence[float]) -> str:
    """Derive a compact acceptance reason from state scores and policy."""
    if len(scores) < 2:
        return "unknown"
    current, proposal = float(scores[-2]), float(scores[-1])
    trace = getattr(state, "accepted", ())
    accepted = bool(trace[-1]) if trace else False
    if not accepted:
        return "rejected"
    if proposal < current:
        return "improved"
    if proposal == current and bool(getattr(state, "accept_equal", False)):
        return "equal"
    return "unknown"


def status_int(status: Mapping[str, object], key: str, default: int = 0) -> int:
    """Read a non-negative integer from a status mapping."""
    value = status.get(key, default)
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def status_float(status: Mapping[str, object], key: str, default: float = 0.0) -> float:
    """Read a finite float from a status mapping."""
    value = status.get(key, default)
    if not isinstance(value, (int, float, str)) or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed
