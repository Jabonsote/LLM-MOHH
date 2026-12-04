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
    if (
        not isinstance(experiment_id, str)
        or not experiment_id.strip()
        or not isinstance(commit, str)
        or not commit.strip()
    ):
        raise ValueError("experiment identity and commit are required")
    if not isinstance(summaries, dict):
        raise TypeError("summaries must be a dictionary")
    if not isinstance(limitations, tuple):
        raise TypeError("limitations must be a tuple")
    if any(not isinstance(name, str) or not name.strip() for name in summaries):
        raise ValueError("summary names must be non-empty strings")
    if any(not isinstance(item, NumericSummary) for item in summaries.values()):
        raise ValueError("summaries must contain NumericSummary values")
    if any(not isinstance(item, str) for item in limitations):
        raise ValueError("limitations must contain strings")
    return {
        "schema_version": "analysis-report-1",
        "experiment_id": experiment_id,
        "commit": commit,
        "summaries": {
            name: {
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
            for name, summary in summaries.items()
        },
        "limitations": list(limitations),
    }
