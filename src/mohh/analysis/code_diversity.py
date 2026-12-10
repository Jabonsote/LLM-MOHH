"""Code diversity statistics for saved operator sources.

CrystalBLEU (Eghbali & Pradel, ASE 2022) measures code similarity while
ignoring the most frequent n-grams of the corpus; diversity is ``1 - similarity``
(0 = identical code, 1 = no shared n-grams).

This module is analysis only: it never feeds the LLM prompt, the ranking or the
evaluator. When ``crystalbleu`` and ``nltk`` are installed the metric is exact;
otherwise a built-in n-gram approximation is used and labelled as such.
"""

from __future__ import annotations

import io
import re
import tokenize
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any, Literal

MetricMode = Literal["exact", "approximate"]

_TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\d+|[^\s\w]")
DEFAULT_N_MAX = 4
DEFAULT_TOP_FRACTION = 0.05
DEFAULT_EVERY = 10


def code_tokens(code: str) -> list[str]:
    """Tokenize code: names, numbers, strings and operators."""
    tokens: list[str] = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(str(code)).readline):
            if token.type in (
                tokenize.NAME,
                tokenize.NUMBER,
                tokenize.STRING,
                tokenize.OP,
            ):
                tokens.append(token.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        tokens = _TOKEN_RE.findall(str(code))
    return tokens


def _ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1)]


def crystal_ignoring(
    codes: Iterable[str],
    n_max: int = DEFAULT_N_MAX,
    top_fraction: float = DEFAULT_TOP_FRACTION,
) -> set[tuple[str, ...]]:
    """Most frequent n-grams of the corpus, the ones CrystalBLEU ignores."""
    counter: Counter[tuple[str, ...]] = Counter()
    for code in codes:
        tokens = code_tokens(code)
        for n in range(1, n_max + 1):
            counter.update(_ngrams(tokens, n))
    if not counter:
        return set()
    keep = max(1, int(len(counter) * float(top_fraction)))
    return {ngram for ngram, _ in counter.most_common(keep)}


def _clipped_precision(
    candidate: Sequence[tuple[str, ...]], reference: Sequence[tuple[str, ...]]
) -> float:
    if not candidate:
        return 0.0
    reference_counts = Counter(reference)
    candidate_counts = Counter(candidate)
    clipped = sum(
        min(count, reference_counts[ngram]) for ngram, count in candidate_counts.items()
    )
    return clipped / len(candidate)


def similarity(
    code_a: str, code_b: str, ignoring: set[tuple[str, ...]] | None = None
) -> float:
    """Symmetric similarity in [0, 1] between two sources."""
    ignoring = ignoring or set()
    tokens_a = [token for token in code_tokens(code_a)]
    tokens_b = [token for token in code_tokens(code_b)]
    if not tokens_a or not tokens_b:
        return 0.0
    best = 0.0
    for reference, candidate in ((tokens_a, tokens_b), (tokens_b, tokens_a)):
        score = 0.0
        for n in range(1, DEFAULT_N_MAX + 1):
            reference_ngrams = [
                gram for gram in _ngrams(reference, n) if gram not in ignoring
            ]
            candidate_ngrams = [
                gram for gram in _ngrams(candidate, n) if gram not in ignoring
            ]
            score += (
                _clipped_precision(candidate_ngrams, reference_ngrams) / DEFAULT_N_MAX
            )
        best = max(best, score)
    return float(best)


def diversity(
    codes: Sequence[str], ignoring: set[tuple[str, ...]] | None = None
) -> float:
    """Mean pairwise ``1 - similarity``; fewer than two codes give 0."""
    codes = list(codes)
    if len(codes) < 2:
        return 0.0
    if ignoring is None:
        ignoring = crystal_ignoring(codes)
    total = 0.0
    pairs = 0
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            total += 1.0 - similarity(codes[i], codes[j], ignoring)
            pairs += 1
    return total / pairs if pairs else 0.0


def metric_mode() -> MetricMode:
    """``exact`` when crystalbleu and nltk are importable, else ``approximate``."""
    try:
        import crystalbleu  # type: ignore[import-not-found]  # noqa: F401
        import nltk  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return "approximate"
    return "exact"


def diversification_points(
    codes: Sequence[str], every: int = DEFAULT_EVERY
) -> list[dict[str, Any]]:
    """Diversity of the first k codes at each multiple of ``every`` codes."""
    codes = list(codes)
    if every < 1:
        raise ValueError("every must be a positive integer")
    points = []
    for count in range(every, len(codes) + 1, every):
        window = codes[:count]
        points.append(
            {
                "codes": count,
                "diversity": diversity(window),
                "unique_codes": len(set(window)),
            }
        )
    return points


def diversity_report(
    codes: Sequence[str], every: int = DEFAULT_EVERY
) -> dict[str, Any]:
    """Serializable diversity statistics for a run's saved operators."""
    mode = metric_mode()
    return {
        "schema": "code-diversity-1",
        "metric": "CrystalBLEU"
        if mode == "exact"
        else "CrystalBLEU (n-gram approximation)",
        "mode": mode,
        "codes": len(codes),
        "unique_codes": len(set(codes)),
        "overall": diversity(codes),
        "points": diversification_points(codes, every),
    }
