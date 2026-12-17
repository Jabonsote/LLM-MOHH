"""Canonical GE budget and population invariants."""

from mohh.grammar import parse_bnf
from mohh.search.ge import GESearchConfig, run_ge


class _CachingEvaluator:
    def __init__(self) -> None:
        self.values: dict[str, float] = {}

    def __call__(self, population):
        for item in population:
            self.values.setdefault(item.candidate_id, float(len(self.values)))
        return tuple(self.values[item.candidate_id] for item in population)

    @property
    def objective_evaluations(self) -> int:
        return len(self.values)


def test_canonical_ge_has_fifty_survivors_and_1550_new_candidates():
    grammar = parse_bnf("<start> ::= cx | pmx | ox | ns")
    config = GESearchConfig(
        population_size=50,
        offspring_size=50,
        generations=30,
        genome_length=16,
        elite_size=0,
        survival_strategy="mu_plus_lambda",
        reject_duplicate_phenotypes=False,
    )
    evaluator = _CachingEvaluator()
    cohorts = []
    snapshots = []

    result = run_ge(
        grammar,
        config,
        seed=42,
        evaluate=evaluator,
        on_cohort=lambda generation, cohort: cohorts.append((generation, len(cohort))),
        on_generation=snapshots.append,
    )

    assert cohorts == [(0, 50), *[(generation, 100) for generation in range(1, 31)]]
    assert result.objective_evaluations == 1550
    assert result.evaluations == 3050
    assert len(result.population) == 50
    assert all(len(snapshot.population) == 50 for snapshot in snapshots)
