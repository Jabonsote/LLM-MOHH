"""Vertical tests for the injected-evaluator GE loop."""

from mohh.grammar import parse_bnf
from mohh.search.ge import GESearchConfig, run_ge


def test_ge_runs_generations_with_reproducible_evaluation_count():
    grammar = parse_bnf("<start> ::= cx | pmx | ox")

    def evaluate(population):
        return tuple(float(index) for index, _ in enumerate(population))

    config = GESearchConfig(population_size=6, genome_length=4, generations=3)
    first = run_ge(grammar, config, seed=42, evaluate=evaluate)
    second = run_ge(grammar, config, seed=42, evaluate=evaluate)
    assert first == second
    assert first.generations == 3
    assert first.evaluations == 12
    assert all(item.fitness is not None for item in first.population)


def test_ge_evaluator_must_return_a_complete_cohort():
    grammar = parse_bnf("<start> ::= cx")
    config = GESearchConfig(population_size=2, genome_length=2)

    def incomplete(population):
        return (0.0,)

    try:
        run_ge(grammar, config, seed=1, evaluate=incomplete)
    except ValueError as error:
        assert "one fitness" in str(error)
    else:
        raise AssertionError("incomplete evaluator result must be rejected")
