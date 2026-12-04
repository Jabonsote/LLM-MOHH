"""Pure report assembly from already persisted scientific artifacts."""

from typing import Any

from mohh.analysis.descriptive import NumericSummary


def build_report(
    experiment_id: str,
    commit: str,
    summaries: dict[str, NumericSummary],
    *,
    limitations: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Assemble a JSON-compatible report without deriving new observations."""
    _validate_identity(experiment_id, commit)
    _validate_summaries(summaries)
    _validate_limitations(limitations)
    return {
        "schema_version": "analysis-report-1",
        "experiment_id": experiment_id,
        "commit": commit,
        "summaries": {
            name: _summary_payload(summary) for name, summary in summaries.items()
        },
        "limitations": list(limitations),
    }


def _validate_identity(experiment_id: str, commit: str) -> None:
    if (
        not isinstance(experiment_id, str)
        or not experiment_id.strip()
        or not isinstance(commit, str)
        or not commit.strip()
    ):
        raise ValueError("experiment identity and commit are required")


def _validate_summaries(summaries: dict[str, NumericSummary]) -> None:
    if not isinstance(summaries, dict):
        raise TypeError("summaries must be a dictionary")
    for name, summary in summaries.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("summary names must be non-empty strings")
        if not isinstance(summary, NumericSummary):
            raise ValueError("summaries must contain NumericSummary values")


def _validate_limitations(limitations: tuple[str, ...]) -> None:
    if not isinstance(limitations, tuple):
        raise TypeError("limitations must be a tuple")
    if any(not isinstance(item, str) for item in limitations):
        raise ValueError("limitations must contain strings")


def _summary_payload(summary: NumericSummary) -> dict[str, int | float | None]:
    return {
        "count": summary.count,
        "missing": summary.missing,
        "mean": summary.mean,
        "median": summary.median,
        "standard_deviation": summary.standard_deviation,
        "minimum": summary.minimum,
        "maximum": summary.maximum,
        "q1": summary.q1,
        "q3": summary.q3,
    }
