"""Named prompt templates for LLM operator proposals.

The ``cluster`` template is the default: it mirrors the prompt used by the
cluster configuration that produced good operators (role, mQAP mathematics,
hard contract, crossover families, negative constraints, one minimal example
and a parseable output format). ``compact`` is the previous short CX prompt and
``skeleton`` fixes only the interface.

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

PromptRenderer = Callable[[object | None, str | None], str]

DEFAULT_TEMPLATE = "cluster"

_MQAP_MATH = (
    "The problem is the multi-objective Quadratic Assignment Problem (mQAP): "
    "a solution is a permutation p of n facilities over n locations; for each "
    "objective k with flow matrix W_k and distance matrix D the cost is "
    "f_k(p) = sum_i sum_j W_k[i, j] * D[p[i], p[j]], minimized for K objectives. "
    "A good operator must help the search converge to and spread along the "
    "Pareto front, so offspring should inherit useful structure from BOTH "
    "parents while staying diverse."
)

_CONTRACT = (
    "Write a module-level Python function:\n\n"
    "    def crossover(parent_a, parent_b, random_seed):\n"
    "        # parent_a, parent_b: permutations of 0..n-1, n = len(parent_a)\n"
    "        # return: a tuple of two NEW permutations of range(n)\n"
    "        #         (or one permutation, mirrored for the second)\n\n"
    "Hard requirements (any violation scores 0):\n"
    "- Each child is a permutation of range(n) for ANY n >= 2: every value\n"
    "  0..n-1 appears exactly once, length n, no None, -1, duplicate or\n"
    "  missing value.\n"
    "- NEVER modify parent_a or parent_b in place; build the result in a new list\n"
    "  or array.\n"
    "- The operator must actually recombine both parents: returning a parent\n"
    "  unchanged or ignoring one parent scores 0.\n"
    "- Use ONLY Python built-ins and the arguments you receive: no imports\n"
    "  (numpy is not available inside the operator), no file, network or\n"
    "  console access, and keep no global mutable state.\n"
    "- If you need randomness, derive it deterministically from random_seed\n"
    "  with a small built-in generator or an index formula; never import a\n"
    "  random module.\n"
    "- Must be safe and efficient for any n >= 2, ideally O(n) or O(n log n).\n"
    "- Before finishing, verify on paper that the output has every value once."
)

_DOMAIN = (
    "Domain knowledge: permutation crossovers trade off three kinds of\n"
    "structure, and mQAP rewards recombination that respects them:\n"
    "- Order/precedence: OX and OBX keep the relative order of a subset.\n"
    "- Position: PBX and PMX keep elements in absolute positions.\n"
    "- Adjacency/linkage: ERX keeps consecutive neighbours together; in mQAP\n"
    "  f_k is a sum of pairwise W_k[i,j]*D[p[i],p[j]] terms, so preserving good\n"
    "  neighbour pairs can lower cost directly.\n"
    "- Cycles: CX exchanges whole permutation cycles.\n"
    "No single family dominates across QAP instances, and operators that\n"
    "adaptively combine two ideas tend to generalize better."
)

_EXAMPLE = (
    "A minimal reference implementation (a simple order-based crossover) fixes\n"
    "the interface. Do NOT copy it; design something different and better for mQAP:\n\n"
    "```python\n"
    "def crossover(parent_a, parent_b, random_seed):\n"
    "    n = len(parent_a)\n"
    "    start = random_seed % n\n"
    "    length = 1 + random_seed % (n - 1)\n"
    "    end = min(n, start + length)\n"
    "    child = [None] * n\n"
    "    child[start:end] = parent_a[start:end]\n"
    "    used = set(parent_a[start:end])\n"
    "    fill = [v for v in parent_b if v not in used]\n"
    "    positions = list(range(end, n)) + list(range(0, start))\n"
    "    for pos, value in zip(positions, fill):\n"
    "        child[pos] = value\n"
    "    return child, child[::-1]\n"
    "```"
)

_FORMAT = (
    "Answer in exactly this format:\n\n"
    "# Design idea: <2-3 short sentences on the mechanism and why it helps mQAP>\n"
    "# Description: <one line, no line breaks>\n"
    "# Code:\n"
    "```python\n"
    "<complete code defining a single module-level function\n"
    " def crossover(parent_a, parent_b, random_seed) that returns a tuple>\n"
    "```"
)

_FEEDBACK = (
    "After every attempt you receive: your RANK among all crossovers evaluated\n"
    "so far (1 = best), the best value so far, and how much your operator\n"
    "recombines (0 = copies a parent, 1 = child unlike both parents); HV ties are\n"
    "broken in favour of operators that recombine more. If your change lowers the\n"
    "rank, revert it; if it improves the rank, build on it. Your goal is rank 1."
)

_ROLE = (
    "You are an expert in evolutionary computation and combinatorial\n"
    "optimization, specialized in designing variation (recombination) operators\n"
    "for permutation-encoded multi-objective problems. You write original,\n"
    "correct and efficient Python."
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


def _cluster(candidate: object | None, family: str | None) -> str:
    parts = [_ROLE, _MQAP_MATH, _CONTRACT, _DOMAIN, _EXAMPLE, _FORMAT, _FEEDBACK]
    if family:
        parts.insert(0, _PREFIX.format(family=family))
    source = getattr(candidate, "source", None)
    if isinstance(source, str) and source.strip():
        parts.append(f"Current operator source:\n{source}")
    else:
        parts.append("Generate a new implementation from scratch.")
    return "\n\n".join(parts)


def _compact(candidate: object | None, family: str | None) -> str:
    prefix = f"{_PREFIX.format(family=family)}\n" if family else ""
    source = getattr(candidate, "source", None)
    if not isinstance(source, str) or not source.strip():
        return prefix + (
            f"{_COMPACT_INSTRUCTION} Generate a new implementation from scratch; "
            "no incumbent source is provided."
        )
    return prefix + f"{_COMPACT_INSTRUCTION} Current operator source:\n{source}"


def _skeleton(candidate: object | None, family: str | None) -> str:
    prefix = f"{_PREFIX.format(family=family)}\n" if family else ""
    return prefix + _SKELETON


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
