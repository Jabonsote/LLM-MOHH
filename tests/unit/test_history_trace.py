"""Tests for the persistent search history trace."""

from mohh.search.llamea.history_trace import Trace, append_trace


def test_replace_last_shares_previous_blocks():
    trace = Trace(())
    for value in range(65):
        trace = append_trace(trace, value)

    replaced = trace.replace_last("replacement")

    assert tuple(replaced)[:-1] == tuple(range(64))
    assert replaced[-1] == "replacement"
    assert replaced.blocks[0] is trace.blocks[0]
