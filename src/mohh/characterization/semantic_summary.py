"""Aggregation of semantic characterization records."""

import numpy as np

from mohh.characterization.semantic_contracts import SemanticRecord, SemanticSummary


def summarize(name: str, records: list[SemanticRecord]) -> SemanticSummary:
    """Aggregate validity, clones, uniqueness and Hamming distances."""
    valid = [flag for record in records for flag in record.valid]
    distances = [
        nearest
        for record in records
        for nearest in (
            min(record.hamming_to_first[index], record.hamming_to_second[index])
            for index in range(2)
        )
        if record.error is None
    ]
    signatures = {
        record.signature
        for record in records
        if record.error is None and all(record.valid)
    }
    valid_count = sum(valid)
    return SemanticSummary(
        name,
        len(records),
        len(records) * 2,
        valid_count,
        len(valid) - valid_count,
        len(signatures),
        sum(sum(record.clones) for record in records),
        float(np.mean(distances)) if distances else 0.0,
        tuple(records),
    )
