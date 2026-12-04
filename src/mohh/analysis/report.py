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
    if not experiment_id or not commit:
        raise ValueError("experiment identity and commit are required")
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
