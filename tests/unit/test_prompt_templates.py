"""Prompt template catalog: default, alternatives and extension."""

import pytest

from mohh.search.llamea.prompt_templates import (
    DEFAULT_TEMPLATE,
    prompt_templates,
    render_template,
    resolve_template,
)


class _Candidate:
    source = (
        "def crossover(parent_a, parent_b, random_seed):\n"
        "    return parent_a, parent_b\n"
    )


def test_family_uses_identifier_tokens_and_description():
    from mohh.search.llamea.diversity import operator_family

    source = "possible_values = []  # position"
    assert operator_family(source) == "unknown"
    assert operator_family(source, "alternate cycles") == "cycle"
    assert operator_family("pos_map = {}") == "position"


def test_cluster_template_is_the_default() -> None:
    assert DEFAULT_TEMPLATE == "cluster"
    assert resolve_template().name == "cluster"


def test_cluster_template_contains_the_cluster_contract() -> None:
    prompt = render_template(None)
    assert "multi-objective Quadratic Assignment Problem" in prompt
    assert "def crossover(parent_a, parent_b, random_seed)" in prompt
    assert "# Mechanism:" in prompt and "# Modification:" in prompt
    assert "# Complexity:" not in prompt and "# Inheritance:" not in prompt
    assert "# Code:" in prompt
    assert "No candidate source is included in this prompt block" in prompt


def test_cluster_template_includes_incumbent_source_when_refining() -> None:
    prompt = render_template(_Candidate())
    assert "Operator source:" in prompt
    assert "return parent_a, parent_b" in prompt


def test_compact_template_keeps_the_previous_prompt() -> None:
    prompt = render_template(None, name="compact")
    assert "Implement Cycle Crossover (CX)" in prompt


def test_skeleton_template_only_fixes_the_interface() -> None:
    prompt = render_template(None, name="skeleton")
    assert "def crossover(parent_a, parent_b, random_seed)" in prompt
    assert "# ... your mechanism ..." in prompt


def test_family_is_announced_when_given() -> None:
    prompt = render_template(None, family="cycle")
    assert "Target mechanism family: cycle" in prompt


def test_unknown_template_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown prompt template"):
        resolve_template("does-not-exist")


def test_builtin_templates_are_immutable() -> None:
    templates = prompt_templates()
    with pytest.raises(TypeError):
        templates["cluster"] = None  # type: ignore[index]


def test_cluster_template_matches_the_no_import_contract() -> None:
    prompt = render_template(None)
    assert "no imports" in prompt
    assert "np.random" not in prompt
    assert "child[::-1]" not in prompt
    assert "scores 0" not in prompt
    assert "Numerical labels and consecutive indices carry no quality" in prompt
    assert "both offspring meaningful recombinations" in prompt
    assert "position maps" in prompt
    assert "shared assignment may be useful or harmful" in prompt
