from types import SimpleNamespace

from pymoo.algorithms.moo.rvea import RVEA
from pymoo.core.duplicate import NoDuplicateElimination

from mohh.moea.rvea import _RVEAWithDuplicateFallback


def test_rvea_retries_infill_without_duplicate_elimination(monkeypatch):
    original_elimination = object()
    mating = SimpleNamespace(eliminate_duplicates=original_elimination)
    observed = {}

    def do(*args, **kwargs):
        observed["elimination"] = mating.eliminate_duplicates
        observed["args"] = args
        observed["kwargs"] = kwargs
        return ["duplicate-allowed-offspring"]

    mating.do = do
    algorithm = object.__new__(_RVEAWithDuplicateFallback)
    algorithm.mating = mating
    algorithm.termination = SimpleNamespace(force_termination=True)
    algorithm.problem = object()
    algorithm.pop = object()
    algorithm.n_offsprings = 2
    algorithm.random_state = object()
    monkeypatch.setattr(RVEA, "_infill", lambda _self: None)

    offspring = algorithm._infill()

    assert offspring == ["duplicate-allowed-offspring"]
    assert isinstance(observed["elimination"], NoDuplicateElimination)
    assert observed["kwargs"]["algorithm"] is algorithm
    assert algorithm.termination.force_termination is False
    assert mating.eliminate_duplicates is original_elimination
