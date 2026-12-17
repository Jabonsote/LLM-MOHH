"""Regressions for grammar graph reachability."""

from mohh.characterization.grammar_graph import reaches


def test_reaches_direct_origin():
    assert reaches("a", "b", {"b": {"a"}}, set())


def test_reaches_recursive_origin():
    assert reaches("a", "b", {"b": {"c"}, "c": {"a"}}, set())


def test_reaches_unreachable_origin():
    assert not reaches("a", "b", {"b": {"c"}, "c": {"d"}}, set())


def test_reaches_stops_at_visited_targets():
    assert not reaches("a", "b", {"b": {"b"}}, {"b"})


def test_reaches_no_reference_edges():
    assert not reaches("a", "b", {}, set())
