"""Contract tests for isolated LLM-authored permutation crossovers."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from mohh.infrastructure import (
    BubblewrapSandbox,
    SandboxPolicy,
    SandboxResult,
    SandboxUnavailable,
    probe_sandbox,
    sandboxed_permutation_crossover,
)
from mohh.infrastructure.sandboxed_permutation_protocol import (
    _expected_numpy,
    _expected_python,
)


class StubSandbox:
    def __init__(self, result: SandboxResult) -> None:
        self.result = result
        self.source = ""

    def execute(self, source: str, _policy: SandboxPolicy) -> SandboxResult:
        self.source = source
        return self.result


class StubSession:
    def __init__(self) -> None:
        self.requests = []
        self.closed = False

    def execute(self, payload: str) -> SandboxResult:
        self.requests.append(payload)
        return SandboxResult(b"__MOHH_OPERATOR_RESULT__[[[1, 0], [0, 1]]]\n", b"", 0)

    def close(self) -> None:
        self.closed = True


class SessionSandbox:
    def __init__(self) -> None:
        self.session = StubSession()
        self.opened = []

    def open_session(self, source, policy, function_name="crossover"):
        self.opened.append((source, policy, function_name))
        return self.session

    def execute(self, source, policy):
        raise AssertionError("persistent sandbox should not use one-shot execute")


def test_sandbox_preflight_uses_and_closes_the_operator_session_route():
    sandbox = SessionSandbox()

    result = probe_sandbox(sandbox, SandboxPolicy())

    assert result.available is True
    assert sandbox.opened[0][2] == "crossover"
    assert sandbox.session.closed is True
    assert len(sandbox.session.requests) == 1


def test_sandboxed_crossover_passes_copied_parents_and_parses_two_children():
    sandbox = StubSandbox(
        SandboxResult(b"__MOHH_OPERATOR_RESULT__[[[1, 0], [0, 1]]]\n", b"", 0)
    )
    crossover = sandboxed_permutation_crossover(
        "def crossover(x, y, random_seed):\n    return y, x\n",
        sandbox,
        SandboxPolicy(),
    )
    first = np.asarray([0, 1], dtype=np.int64)
    second = np.asarray([1, 0], dtype=np.int64)

    children = crossover(first, second, np.random.default_rng(7))

    assert all(
        np.array_equal(child, expected)
        for child, expected in zip(children, (second, first), strict=True)
    )
    assert "([0, 1], [1, 0], 4058335883)" in sandbox.source
    assert np.array_equal(first, [0, 1])
    assert np.array_equal(second, [1, 0])


def test_sandboxed_crossover_reuses_one_persistent_session():
    sandbox = SessionSandbox()
    crossover = sandboxed_permutation_crossover(
        "def crossover(x, y, random_seed):\n    return y, x\n",
        sandbox,
        SandboxPolicy(),
    )
    first = np.asarray([0, 1], dtype=np.int64)
    second = np.asarray([1, 0], dtype=np.int64)

    crossover(first, second, np.random.default_rng(1))
    crossover(first, second, np.random.default_rng(2))

    assert len(sandbox.opened) == 1
    assert len(sandbox.session.requests) == 2
    assert '"inputs"' in sandbox.session.requests[0]
    crossover.close()
    assert sandbox.session.closed is True


def test_sandboxed_crossover_serializes_shared_session_transactions():
    class ConcurrentSession(StubSession):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.max_active = 0

        def execute(self, payload):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            try:
                time.sleep(0.01)
                return super().execute(payload)
            finally:
                self.active -= 1

    class ConcurrentSandbox(SessionSandbox):
        def __init__(self):
            self.session = ConcurrentSession()
            self.opened = []

    sandbox = ConcurrentSandbox()
    crossover = sandboxed_permutation_crossover(
        "def crossover(x, y, random_seed):\n    return y, x\n",
        sandbox,
        SandboxPolicy(),
    )
    pair = (np.asarray([0, 1]), np.asarray([1, 0]))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda _: crossover(*pair, np.random.default_rng(1)), range(16))
        )
    assert len(results) == 16
    assert sandbox.session.max_active == 1


@pytest.mark.parametrize(
    ("stdout", "returncode", "message"),
    [
        (b"", 0, "exactly one"),
        (b"__MOHH_OPERATOR_RESULT__[[[0, 0], [1, 0]]]\n", 0, "valid permutations"),
        (b"__MOHH_OPERATOR_RESULT__[[[0, 1]]]\n", 0, "valid permutations"),
        (b"", 1, "failed inside"),
    ],
)
def test_sandboxed_crossover_rejects_invalid_results(stdout, returncode, message):
    sandbox = StubSandbox(SandboxResult(stdout, b"", returncode))
    crossover = sandboxed_permutation_crossover(
        "def crossover(x, y, random_seed):\n    return x, y\n",
        sandbox,
        SandboxPolicy(),
    )

    with pytest.raises((ValueError, RuntimeError), match=message):
        crossover(np.asarray([0, 1]), np.asarray([1, 0]), np.random.default_rng(7))


def test_sandboxed_crossover_requires_declared_entrypoint():
    with pytest.raises(ValueError, match="synchronous crossover"):
        sandboxed_permutation_crossover(
            "def other(x, y, random_seed):\n    return x, y\n",
            StubSandbox(SandboxResult(b"", b"", 0)),
            SandboxPolicy(),
        )


def test_sandboxed_crossover_rejects_top_level_execution():
    with pytest.raises(ValueError, match="top-level execution"):
        sandboxed_permutation_crossover(
            "def crossover(x, y, random_seed):\n    return x, y\n"
            "print('not allowed')\n",
            StubSandbox(SandboxResult(b"", b"", 0)),
            SandboxPolicy(),
        )


def test_sandboxed_crossover_rejects_invalid_parent_pairs_before_execution():
    sandbox = StubSandbox(SandboxResult(b"", b"", 0))
    crossover = sandboxed_permutation_crossover(
        "def crossover(x, y, random_seed):\n    return x, y\n", sandbox, SandboxPolicy()
    )

    with pytest.raises(ValueError, match="compatible permutations"):
        crossover(np.asarray([0, 0]), np.asarray([1, 0]), np.random.default_rng(7))
    assert sandbox.source == ""


def test_sandbox_permutation_domains_are_reused():
    assert _expected_numpy(4) is _expected_numpy(4)
    assert _expected_python(4) is _expected_python(4)


def test_sandboxed_crossover_executes_a_batch_with_one_process_launch():
    outputs = b"__MOHH_OPERATOR_RESULT__[[[0, 1], [1, 0]], [[1, 0], [0, 1]]]\n"
    sandbox = StubSandbox(SandboxResult(outputs, b"", 0))
    crossover = sandboxed_permutation_crossover(
        "def crossover(x, y, random_seed):\n    return x, y\n", sandbox, SandboxPolicy()
    )
    parent_pairs = (
        (np.asarray([0, 1]), np.asarray([1, 0])),
        (np.asarray([1, 0]), np.asarray([0, 1])),
    )

    children = crossover.cross_batch(parent_pairs, np.random.default_rng(8))

    assert len(children) == 2
    assert sandbox.source.count("_results =") == 1
    assert (
        "_results = [crossover(a, b, seed) for a, b, seed in _inputs]" in sandbox.source
    )


def test_sandboxed_crossover_runs_through_bubblewrap_when_available():
    try:
        sandbox = BubblewrapSandbox()
    except SandboxUnavailable:
        pytest.skip("bubblewrap unavailable")
    crossover = sandboxed_permutation_crossover(
        "def crossover(x, y, random_seed):\n    return y, x\n", sandbox, SandboxPolicy()
    )
    try:
        children = crossover(
            np.asarray([0, 1, 2]), np.asarray([2, 1, 0]), np.random.default_rng(7)
        )
    except SandboxUnavailable:
        pytest.skip("bubblewrap namespaces unavailable")
    assert np.array_equal(children[0], [2, 1, 0])
    assert np.array_equal(children[1], [0, 1, 2])


def test_sandboxed_random_choice_replays_from_the_moea_rng_seed():
    try:
        sandbox = BubblewrapSandbox()
    except SandboxUnavailable:
        pytest.skip("bubblewrap unavailable")
    crossover = sandboxed_permutation_crossover(
        "def crossover(a, b, random_seed):\n"
        "    if random_seed % 2 == 0:\n"
        "        return a[:], b[:]\n"
        "    return b[:], a[:]\n",
        sandbox,
        SandboxPolicy(),
    )
    first_parent = np.asarray([0, 1, 2])
    second_parent = np.asarray([2, 1, 0])

    try:
        first = crossover(first_parent, second_parent, np.random.default_rng(19))
        replay = crossover(first_parent, second_parent, np.random.default_rng(19))
    except SandboxUnavailable:
        pytest.skip("bubblewrap namespaces unavailable")

    assert all(
        np.array_equal(left, right) for left, right in zip(first, replay, strict=True)
    )
