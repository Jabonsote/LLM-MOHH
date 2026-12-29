"""Named prompt templates for LLM operator proposals.

The default cluster template specifies the mQAP domain and output contract.
Compact requests CX and skeleton fixes only the interface.

Adding a template is one registry entry; modules listed in
``MOHH_PROMPT_MODULES`` can register more at import time.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from mohh.infrastructure.code_validation import FORBIDDEN_CALLS

PromptRenderer = Callable[[object | None, str | None], str]

DEFAULT_TEMPLATE = "cluster"

_MQAP_MATH = (
    "The application is the multi-objective Quadratic Assignment Problem (mQAP). "
    "p[i] assigns facility i to location p[i] and each minimized objective "
    "has the form "
    "f_k(p) = sum_i sum_j W_k[i,j] D[p[i],p[j]]. Changing one assignment "
    "affects many pairwise contributions. "
    "The operator receives only two parent permutations and a deterministic seed."
)

_CONTRACT = (
    "IMPLEMENTATION REQUIREMENTS\n"
    "Define exactly one synchronous Python function:\n"
    "def crossover(parent_a, parent_b, random_seed):\n"
    "Parents are permutations of range(n), n >= 2. Use both. "
    "Do not modify either input parent in place.\n"
    "Return a tuple of two independent permutation lists of range(n).\n"
    "When parental disagreement permits it, make both offspring meaningful "
    "recombinations. Identical offspring or parental copies are acceptable "
    "when they arise naturally from the mechanism. Do not add arbitrary "
    "swaps solely to force distinctness. Handle identical parents, small n "
    "and complete "
    "disagreement. Guarantee termination.\n"
    "Python built-ins only, no imports, external access, I/O or global state.\n"
    f"Forbidden calls: {', '.join(sorted(FORBIDDEN_CALLS))}.\n"
    "Derive randomness deterministically from integer random_seed.\n"
    "Prefer O(n) or O(n log n) time and O(n) space. Use position maps, "
    "membership masks or monotonic cursors when appropriate. Avoid repeated "
    "list.index(), list.remove(), linear membership searches inside loops, "
    "repeated sorting of unchanged data and unbounded rejection sampling. "
    "For mapping chains, stop at a visited value or after n steps. "
    "Leave conflicts empty. For each child independently, fill remaining "
    "holes once from unused values in the order chosen by your mechanism. "
    "Every iterative construction must make progress. "
    "Changing subset size, sampling bounds, cut count or fixed proportions "
    "alone is not a new construction decision."
)

_STOCHASTIC_DESIGN = (
    "STOCHASTIC DESIGN\n"
    "You may use deterministic or stochastic inheritance rules. Randomness "
    "may control position selection, segment boundaries, inheritance "
    "proportions, construction order, mapping decisions or structural "
    "transformations. Use random_seed to make every stochastic decision "
    "reproducible. Randomness should support a meaningful structural "
    "mechanism. Avoid unnecessary random operations. Do not use the lowest "
    "bit of a linear-congruential value for repeated binary choices; it can "
    "alternate deterministically. For example, use (state >> 16) & 1 "
    "after updating a 32-bit state."
)

_COMPOSITION = (
    "COMPOSITION\n"
    "You may compose multiple lightweight transformations into a coherent "
    "crossover. Intermediate permutations may be transformed, mapped, "
    "partially preserved or recombined. You may use an intermediate permutation "
    "as input to another inheritance decision. Each construction stage should have "
    "a distinct purpose. Prefer a bounded number of linear-time passes.\n"
    "Before implementing, check two different parent permutations mentally. "
    "The construction must be able to produce offspring that differ structurally "
    "from both parents. Reconstructing or exchanging the parents through "
    "intermediate operations is not meaningful recombination. Check that the "
    "claimed modification changes the resulting offspring. Do not include this "
    "analysis in the response.\n"
    "When completing an offspring, use a cursor or availability structure instead "
    "of restarting a scan from index zero after each assignment."
)

_DOMAIN = (
    "Flow matrices, distance matrices and objective values are unavailable. "
    "Numerical labels and consecutive indices carry no quality or proximity "
    "meaning. A shared assignment may be useful or harmful, so preserving it "
    "is a hypothesis to test. An assignment is a facility-location pair and "
    "changing it affects interactions with other assignments.\n\n"
    "EVOLUTIONARY CONTEXT\n"
    "No separate mutation operator is applied. As parents become similar, "
    "consider how to preserve useful structure while continuing exploration. "
    "You may reorder, exchange, reverse or remap inherited elements to "
    "introduce assignments absent from both parents when this serves a "
    "specific purpose."
)

_FORMAT = (
    "Check that Modification describes an actual change in the executed code. "
    "Do not claim a change already present in the source.\n"
    "Return only the headers and compact code without comments. Do not include "
    "analysis, planning, explanations or text outside these four headers and the "
    "code block.\n"
    "Answer in exactly this format:\n\n"
    "# Name: <short operator name>\n"
    "# Mechanism: <one sentence describing the construction>\n"
    "# Modification: <one sentence: changed decision -> replacement>\n"
    "# Code:\n"
    "```python\n"
    "<complete implementation>\n```"
)

_ROLE = (
    "Design a reusable crossover for permutation-based multi-objective evolutionary "
    "search. Support convergence and diversity."
)

_COMPACT_INSTRUCTION = (
    "Implement Cycle Crossover (CX) for two equal-length permutation lists. "
    "Return only Python source defining exactly "
    "crossover(parent_a, parent_b, random_seed). Use only Python built-ins; "
    "do not import modules, mutate either parent, or seed global randomness. "
    "Both parents are lists of the integers 0..n-1, each appearing exactly "
    "once. Return a tuple of two lists, each containing every parent value "
    "exactly once (no None placeholders, no repeated or missing values). "
    "Build cycles by starting at the first unvisited index, then "
    "following the index of parent_b[index] in parent_a until the cycle "
    "closes. Alternate cycles between parents: even cycles copy parent_a "
    "into child 1 and parent_b into child 2; odd cycles do the reverse. "
    "random_seed is required by the signature but unused. Do not add a "
    "docstring, annotations, defaults, imports, examples, or top-level "
    "execution."
)

_SKELETON = (
    "The interface is fixed by this skeleton. Fill in the mechanism yourself;\n"
    "do NOT copy a known operator verbatim:\n\n"
    "```python\n"
    "def crossover(parent_a, parent_b, random_seed):\n"
    "    n = len(parent_a)\n"
    "    child_a = [None] * n  # build NEW permutations of range(n)\n"
    "    child_b = [None] * n\n"
    "    # ... your mechanism ...\n"
    "    return child_a, child_b\n"
    "```"
)

_PREFIX = "Target mechanism family: {family}. Use ideas from this family."


def append_blocks(prompt: str, *blocks: str) -> str:
    """Insert optional blocks before design guidance and the output contract."""
    suffix = "\n\n" + _FORMAT
    body = prompt.removesuffix(suffix)
    additions = tuple(block.strip() for block in blocks if block.strip())
    if not additions:
        return prompt
    inserted = "\n\n".join(additions)
    marker = "\n\nSTOCHASTIC DESIGN\n"
    if marker in body:
        position = body.index(marker)
        body = f"{body[:position]}\n\n{inserted}{body[position:]}"
        result = body
    else:
        result = "\n\n".join((body, inserted))
    return result + suffix if body != prompt else result


def _cluster(candidate: object | None, family: str | None) -> str:
    parts = [_ROLE, _MQAP_MATH, _CONTRACT, _DOMAIN, _STOCHASTIC_DESIGN, _COMPOSITION]
    if family:
        parts.insert(0, _PREFIX.format(family=family))
    source = getattr(candidate, "source", None)
    if isinstance(source, str) and source.strip():
        parts.append(f"Operator source:\n{source}")
    else:
        parts.append("No candidate source is included in this prompt block.")
    parts.append(_FORMAT)
    return "\n\n".join(parts)


def _compact(candidate: object | None, family: str | None) -> str:
    prefix = f"{_PREFIX.format(family=family)}\n" if family else ""
    source = getattr(candidate, "source", None)
    if not isinstance(source, str) or not source.strip():
        return prefix + (f"{_COMPACT_INSTRUCTION} No incumbent source is provided.")
    return prefix + f"{_COMPACT_INSTRUCTION} Current operator source:\n{source}"


def _skeleton(candidate: object | None, family: str | None) -> str:
    prefix = f"{_PREFIX.format(family=family)}\n" if family else ""
    return prefix + _SKELETON


def render_repair_template() -> str:
    """Return the small contract used when only code repair is required."""
    return (
        "REPAIR OUTPUT\n"
        "Return exactly the four required headers and the complete crossover "
        "function with signature crossover(parent_a, parent_b, random_seed). "
        "Return two separate lists, each of length n containing every integer "
        "from 0 through n-1 exactly once. Use Python built-ins only: "
        "no imports, annotations, defaults, global state, I/O or external access. "
        "Do not include analysis, planning or text outside the four headers and "
        "code block.\n\n" + _FORMAT
    )


@dataclass(frozen=True)
class PromptTemplate:
    """One named prompt renderer."""

    name: str
    render: PromptRenderer

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("prompt template name is required")
        if not callable(self.render):
            raise ValueError("prompt template renderer must be callable")


BUILTIN_TEMPLATES: Mapping[str, PromptTemplate] = MappingProxyType(
    {
        "cluster": PromptTemplate("cluster", _cluster),
        "compact": PromptTemplate("compact", _compact),
        "skeleton": PromptTemplate("skeleton", _skeleton),
    }
)


def prompt_templates() -> Mapping[str, PromptTemplate]:
    """Return the builtin templates extended by ``MOHH_PROMPT_MODULES``."""
    templates: dict[str, PromptTemplate] = dict(BUILTIN_TEMPLATES)
    for name in os.environ.get("MOHH_PROMPT_MODULES", "").split(":"):
        if not name.strip():
            continue
        extension = importlib.import_module(name.strip())
        templates.update(extension.register())
    return MappingProxyType(templates)


def resolve_template(name: str | None = None) -> PromptTemplate:
    """Resolve a template by name, defaulting to the cluster template."""
    key = name or DEFAULT_TEMPLATE
    templates = prompt_templates()
    try:
        return templates[key]
    except KeyError as error:
        available = ", ".join(sorted(templates))
        raise ValueError(
            f"unknown prompt template {key!r}; available: {available}"
        ) from error


def render_template(
    candidate: object | None,
    family: str | None = None,
    name: str | None = None,
) -> str:
    """Render the selected template for a candidate and optional family."""
    return resolve_template(name).render(candidate, family)
