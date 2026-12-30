"""Tests for the optional random MOEA block strategy."""

from mohh.configuration.models import ComponentConfig
from mohh.configuration.moea_strategy import MoeaStrategyConfig
from mohh.moea import default_moea_registry
from mohh.search.ge.random_block_runner import RandomBlockMoeaRunner


def test_block_order_is_reproducible_per_candidate():
    components = tuple(
        ComponentConfig(name, {"population_size": 105, "generations": 300})
        for name in ("moead", "nsga3", "agemoea2")
    )
    strategy = MoeaStrategyConfig("random_moea_blocks_robust", components)
    runner = RandomBlockMoeaRunner(
        strategy, registry=default_moea_registry(), experiment_seed=42
    )

    first = runner._order("candidate-a", 42)
    same_candidate = runner._order("candidate-a", 999)
    other_candidate = runner._order("candidate-b", 42)

    assert first == same_candidate
    assert sorted(first) == ["agemoea2", "moead", "nsga3"]
    assert other_candidate != first
