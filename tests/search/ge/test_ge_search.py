"""Vertical tests for the injected-evaluator GE loop."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.evaluation import EvaluationContext
from mohh.grammar import map_genome, parse_bnf
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.mutation import NoMutation
from mohh.problems.mqap import MQAP
from mohh.search.ge import (
    GESearchConfig,
    HistoricalPermutationEvaluator,
    initialize,
    resume_ge,
    run_ge,
)
from mohh.search.ge import offspring_generation as offspring_generation_module
from mohh.search.ge.core import Individual
from mohh.search.ge.core import replace as replace_population
from mohh.search.ge.variation import make_children


def _search_config(**values):
    values.setdefault("population_size", 6)
    values.setdefault("genome_length", 16)
    values.setdefault("generations", 2)
    values.setdefault("offspring_size", 2)
    values.setdefault("reject_duplicate_phenotypes", False)
    return GESearchConfig(**values)


def test_ge_runs_generations_with_reproducible_evaluation_count():
    grammar = parse_bnf("<start> ::= cx | pmx | ox | ns")

    def evaluate(population):
        return tuple(float(index) for index, _ in enumerate(population))

    config = _search_config(population_size=6, genome_length=4, generations=3)
    first = run_ge(grammar, config, seed=42, evaluate=evaluate)
    second = run_ge(grammar, config, seed=42, evaluate=evaluate)
    assert first == second
    assert first.generations == 3
    assert first.evaluations == 30
    assert len(first.variation_events) == 3
    assert first.variation_events == second.variation_events
    assert all(item.fitness is not None for item in first.population)
    assert first.best.fitness <= first.middle.fitness <= first.worst.fitness
    representatives = first.elite_representatives(
        config.population_size - config.offspring_size
    )
    assert representatives == (
        first.population[0],
        first.population[1],
        first.population[3],
    )
    assert first.middle == first.population[3]


def test_ge_notifies_generation_aware_evaluators_before_each_batch():
    grammar = parse_bnf("<start> ::= cx | pmx")
    generations = []

    class GenerationAware:
        def set_generation(self, generation):
            generations.append(generation)

        def __call__(self, population):
            return tuple(float(index) for index, _ in enumerate(population))

    run_ge(
        grammar,
        _search_config(population_size=2, genome_length=2, generations=3),
        seed=9,
        evaluate=GenerationAware(),
    )

    assert generations == [0, 1, 2, 3]


def test_ge_morales_operator_distribution_profile_is_opt_in_and_reproducible():
    grammar = parse_bnf(
        "<start> ::= <a><b><c>\n<a> ::= a | A\n<b> ::= b | B\n<c> ::= c | C\n"
    )
    genomes = ((0, 0, 0, 0, 0, 0), (0, 1, 1, 1, 1, 1))
    parents = tuple(
        Individual(genome, map_genome(grammar, genome), candidate_id=f"p{index}")
        for index, genome in enumerate(genomes)
    )
    config = _search_config(
        population_size=2,
        genome_length=6,
        variation_profile="morales-operator-distributions-v1",
    )

    first = make_children(
        grammar,
        parents,
        mutation_probability=0.0,
        crossover_probability=1.0,
        codon_values=config.codon_values,
        rng=np.random.default_rng(12),
        variation_profile=config.variation_profile,
    )
    repeated = make_children(
        grammar,
        parents,
        mutation_probability=0.0,
        crossover_probability=1.0,
        codon_values=config.codon_values,
        rng=np.random.default_rng(12),
        variation_profile=config.variation_profile,
    )

    assert first == repeated
    assert len(first) == 2
    assert all(not item.mapping.invalid for item in first)
    assert tuple(item.genome for item in first) != genomes


def test_ge_morales_profile_flows_through_odd_offspring_generation():
    grammar = parse_bnf(
        "<start> ::= <a><b><c>\n<a> ::= a | A\n<b> ::= b | B\n<c> ::= c | C\n"
    )
    genomes = ((0, 0, 0, 0, 0, 0), (0, 1, 1, 1, 1, 1))
    population = tuple(
        Individual(
            genome,
            map_genome(grammar, genome),
            float(index),
            candidate_id=f"parent:{index}",
        )
        for index, genome in enumerate(genomes)
    )
    config = _search_config(
        population_size=2,
        genome_length=6,
        offspring_size=1,
        tournament_size=1,
        mutation_probability=0.5,
        crossover_probability=0.0,
        variation_profile="morales-operator-distributions-v1",
    )

    _, first = offspring_generation_module.generate_offspring(
        grammar, population, config, 0, np.random.default_rng(17)
    )
    _, repeated = offspring_generation_module.generate_offspring(
        grammar, population, config, 0, np.random.default_rng(17)
    )

    assert first == repeated
    assert len(first) == 1
    assert first[0].candidate_id == "generation:1:offspring:0"
    assert not first[0].mapping.invalid


def test_ge_morales_profile_resumes_with_the_same_trajectory():
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(
        population_size=4,
        genome_length=4,
        generations=3,
        crossover_probability=0.0,
        mutation_probability=0.3,
        variation_profile="morales-operator-distributions-v1",
    )

    def evaluate(population: tuple[Individual, ...]) -> tuple[float, ...]:
        return tuple(float(index) for index, _ in enumerate(population))

    snapshots = []
    continuous = run_ge(
        grammar,
        config,
        seed=19,
        evaluate=evaluate,
        on_generation=snapshots.append,
    )

    resumed = resume_ge(
        grammar,
        config,
        snapshots[1],
        seed=19,
        evaluate=evaluate,
    )

    assert resumed == continuous


def test_ge_generation_observer_receives_checkpointable_snapshots():
    grammar = parse_bnf("<start> ::= cx | pmx")
    snapshots = []
    evaluator_calls = []

    def evaluate(population):
        evaluator_calls.append(tuple(item.candidate_id for item in population))
        return tuple(float(i) for i, _ in enumerate(population))

    def observe(snapshot):
        if snapshot.generation == 0:
            assert len(evaluator_calls) == 1
            assert all(
                candidate_id.startswith("initial:")
                for candidate_id in evaluator_calls[0]
            )
            assert snapshot.variation_events == ()
        snapshots.append(snapshot)

    run_ge(
        grammar,
        _search_config(population_size=2, genome_length=2, generations=2),
        seed=4,
        evaluate=evaluate,
        on_generation=observe,
    )
    assert [item.generation for item in snapshots] == [0, 1, 2]
    assert snapshots[0].evaluations == 2
    assert snapshots[0].variation_events == ()
    assert all(item.fitness is not None for item in snapshots[0].population)
    assert snapshots[-1].evaluations == 10
    assert snapshots[-1].rng_state
    assert len(snapshots[-1].variation_events) == 2


def test_ge_configures_non_byte_codon_domain():
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(
        population_size=2, genome_length=2, generations=1, codon_values=16
    )
    result = run_ge(
        grammar,
        config,
        seed=4,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
    )
    assert all(0 <= value < 16 for item in result.population for value in item.genome)


def test_ge_initialization_discards_invalid_mappings_and_retries():
    grammar = parse_bnf("<start> ::= <start> | cx")

    class PresetRng:
        def __init__(self):
            self.genomes = iter(((0, 0), (1, 0)))

        def integers(self, low, high, size):
            values = next(self.genomes)
            assert (low, high, size) == (0, 256, 2)
            return np.asarray(values)

    population = initialize(
        grammar,
        size=1,
        genome_length=2,
        rng=PresetRng(),
    )
    assert len(population) == 1
    assert population[0].mapping.invalid is False
    assert population[0].mapping.phenotype == ("cx",)


def test_ge_initialization_rejects_duplicate_phenotypes_with_rejection_budget():
    grammar = parse_bnf("<start> ::= cx | pmx")

    class PresetRng:
        def __init__(self):
            self.genomes = iter(((0, 0), (0, 1), (1, 0)))

        def integers(self, low, high, size):
            return np.asarray(next(self.genomes))

    population = initialize(
        grammar,
        size=2,
        genome_length=2,
        rng=PresetRng(),
        rejection_attempt_factor=1,
    )
    assert tuple(item.mapping.phenotype for item in population) == (
        ("cx",),
        ("pmx",),
    )


def test_ge_initialization_reports_exhausted_rejection_budget():
    grammar = parse_bnf("<start> ::= <start>")
    with pytest.raises(RuntimeError, match="0 of 1 valid"):
        initialize(
            grammar,
            size=1,
            genome_length=2,
            rng=np.random.default_rng(3),
            rejection_attempt_factor=2,
        )


def test_ge_offspring_discards_invalid_mappings_and_retries(monkeypatch):
    grammar = parse_bnf("<start> ::= <start> | cx")
    valid_mapping = map_genome(grammar, (1, 0))
    parents = (
        Individual((1, 0), valid_mapping, 0.0, candidate_id="parent-0"),
        Individual(
            (1, 1),
            map_genome(grammar, (1, 1)),
            1.0,
            candidate_id="parent-1",
        ),
    )
    invalid_mapping = map_genome(grammar, (0, 0))
    calls = 0

    def produce(*args, **kwargs):
        nonlocal calls
        calls += 1
        genome, mapping = (
            ((0, 0), invalid_mapping) if calls == 1 else ((1, 0), valid_mapping)
        )
        return (Individual(genome, mapping, candidate_id=f"attempt-{calls}"),)

    monkeypatch.setattr(offspring_generation_module, "make_children", produce)
    config = _search_config(
        population_size=2,
        genome_length=2,
        generations=1,
        offspring_size=1,
        rejection_attempt_factor=2,
    )
    _, children = offspring_generation_module.generate_offspring(
        grammar, parents, config, 0, np.random.default_rng(5)
    )
    assert calls == 2
    assert len(children) == 1
    assert children[0].mapping.invalid is False
    assert children[0].candidate_id == "generation:1:offspring:0"


def test_ge_offspring_exhaustion_reports_rejection_causes(monkeypatch):
    grammar = parse_bnf("<start> ::= <start> | cx")
    parents = tuple(
        Individual(
            genome,
            map_genome(grammar, genome),
            float(index),
            candidate_id=f"parent-{index}",
        )
        for index, genome in enumerate(((1, 0), (1, 1)))
    )
    invalid = Individual((0, 0), map_genome(grammar, (0, 0)))
    monkeypatch.setattr(
        offspring_generation_module,
        "make_children",
        lambda *args, **kwargs: (invalid,),
    )
    config = _search_config(
        population_size=2,
        genome_length=2,
        generations=1,
        offspring_size=1,
        rejection_attempt_factor=2,
    )

    with pytest.raises(offspring_generation_module.OffspringGenerationError) as error:
        offspring_generation_module.generate_offspring(
            grammar, parents, config, 3, np.random.default_rng(5)
        )

    assert error.value.generation == 3
    assert error.value.expected == 1
    assert error.value.produced == 0
    assert error.value.attempts == 2
    assert error.value.invalid_mappings == 2
    assert error.value.invalid_candidates == 0
    assert error.value.parent_duplicates == 0


def test_ge_offspring_rejects_phenotypes_in_parent_population(monkeypatch):
    grammar = parse_bnf("<start> ::= cx | pmx")
    parents = tuple(
        Individual(
            genome,
            map_genome(grammar, genome),
            float(index),
            candidate_id=f"parent-{index}",
        )
        for index, genome in enumerate(((0, 0), (0, 1)))
    )
    duplicate = Individual((0, 0), map_genome(grammar, (0, 0)))
    novel = Individual((1, 0), map_genome(grammar, (1, 0)))
    attempts = iter((duplicate, novel))
    monkeypatch.setattr(
        offspring_generation_module,
        "make_children",
        lambda *args, **kwargs: (next(attempts),),
    )
    config = GESearchConfig(
        population_size=2,
        genome_length=2,
        generations=1,
        offspring_size=1,
        rejection_attempt_factor=2,
    )

    _, children = offspring_generation_module.generate_offspring(
        grammar, parents, config, 0, np.random.default_rng(2)
    )

    assert children[0].mapping.phenotype == ("pmx",)


def test_ge_rejects_duplicate_siblings_when_duplicate_policy_is_enabled(monkeypatch):
    grammar = parse_bnf("<start> ::= cx | pmx | ox | ns")
    parents = tuple(
        Individual(
            genome,
            map_genome(grammar, genome),
            float(index),
            candidate_id=f"parent-{index}",
        )
        for index, genome in enumerate(((0, 0), (1, 0)))
    )
    sibling = Individual((2, 0), map_genome(grammar, (2, 0)))
    novel = Individual((3, 0), map_genome(grammar, (3, 0)))
    attempts = iter(((sibling, sibling), (novel, novel)))
    monkeypatch.setattr(
        offspring_generation_module,
        "make_children",
        lambda *args, **kwargs: next(attempts),
    )
    config = GESearchConfig(
        population_size=2,
        genome_length=2,
        generations=1,
        offspring_size=2,
        reject_duplicate_phenotypes=True,
        variation_profile="modern",
    )

    _, children = offspring_generation_module.generate_offspring(
        grammar, parents, config, 0, np.random.default_rng(2)
    )

    assert len(children) == 2
    assert children[0].mapping.phenotype != children[1].mapping.phenotype
    assert children[0].candidate_id != children[1].candidate_id


def test_ge_generates_configured_odd_offspring_count_with_unique_ids():
    grammar = parse_bnf("<start> ::= cx | pmx")
    snapshots = []
    config = _search_config(
        population_size=8,
        genome_length=4,
        generations=1,
        tournament_size=3,
        offspring_size=5,
        mutation_probability=0.0,
    )
    result = run_ge(
        grammar,
        config,
        seed=42,
        evaluate=lambda candidates: tuple(float(i) for i in range(len(candidates))),
        on_generation=snapshots.append,
    )

    event = result.variation_events[0]
    assert len(event.child_genomes) == 5
    assert len(event.parent_genomes) == 6
    assert len({item.candidate_id for item in result.population}) == 8
    assert result.generations == 1
    assert result.evaluations == 21
    assert len(snapshots[0].population) == 8


def test_ge_preserves_large_codon_domain_in_individuals():
    grammar = parse_bnf("<start> ::= cx | pmx")
    result = run_ge(
        grammar,
        _search_config(
            population_size=2, genome_length=2, generations=1, codon_values=512
        ),
        seed=4,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
    )
    assert all(item.codon_values == 512 for item in result.population)
    assert all(0 <= value < 512 for item in result.population for value in item.genome)


def test_ge_rejects_invalid_codon_domain():
    with pytest.raises(ValueError, match="codon values"):
        _search_config(codon_values=0)


@pytest.mark.parametrize("field", ("size", "genome_length"))
def test_ge_initializer_rejects_boolean_dimensions_before_rng_use(field):
    grammar = parse_bnf("<start> ::= cx")
    rng = np.random.default_rng(7)
    before = rng.bit_generator.state
    arguments = {"size": 2, "genome_length": 2, "rng": rng}
    arguments[field] = True
    with pytest.raises(ValueError, match="positive"):
        initialize(grammar, **arguments)
    assert rng.bit_generator.state == before


def test_ge_tournament_rejects_boolean_size():
    from mohh.search.ge.core import Individual

    grammar = parse_bnf("<start> ::= cx")
    population = initialize(
        grammar,
        size=2,
        genome_length=2,
        rng=np.random.default_rng(3),
        reject_duplicate_phenotypes=False,
    )
    evaluated = tuple(Individual(item.genome, item.mapping, 1.0) for item in population)
    with pytest.raises(ValueError, match="tournament population or size"):
        from mohh.search.ge.core import tournament

        tournament(evaluated, size=True, rng=np.random.default_rng(1))


def test_ge_resume_rejects_a_different_codon_domain():
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(
        population_size=4, genome_length=3, generations=2, codon_values=16
    )
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=19,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )
    with pytest.raises(ValueError, match="codon values"):
        resume_ge(
            grammar,
            _search_config(
                population_size=4, genome_length=3, generations=2, codon_values=32
            ),
            snapshots[0],
            seed=19,
            evaluate=lambda population: tuple(
                float(i) for i, _ in enumerate(population)
            ),
        )


def test_ge_generation_snapshot_validates_and_freezes_state():
    grammar = parse_bnf("<start> ::= cx")
    snapshots = []
    run_ge(
        grammar,
        _search_config(population_size=2, genome_length=2, generations=1),
        seed=3,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )
    with pytest.raises(TypeError):
        snapshots[0].rng_state["new"] = 1


def test_ge_snapshot_rejects_population_size_mismatch():
    grammar = parse_bnf("<start> ::= cx")
    config = _search_config(population_size=4, genome_length=2, generations=1)
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=3,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )
    with pytest.raises(ValueError, match="population size"):
        replace(
            snapshots[0],
            population=snapshots[0].population[:-1],
        )


def test_ge_snapshot_rejects_incomplete_variation_history():
    grammar = parse_bnf("<start> ::= cx")
    snapshots = []
    run_ge(
        grammar,
        _search_config(population_size=2, genome_length=2, generations=1),
        seed=3,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )
    with pytest.raises(ValueError, match="variation history"):
        type(snapshots[-1])(
            snapshots[-1].generation,
            snapshots[-1].population,
            snapshots[-1].evaluations,
            snapshots[-1].rng_state,
            (),
        )


def test_ge_resume_matches_continuous_run():
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(population_size=4, genome_length=3, generations=4)

    def evaluate(population):
        return tuple(float(i) for i, _ in enumerate(population))

    continuous = run_ge(grammar, config, seed=9, evaluate=evaluate)
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=9,
        evaluate=evaluate,
        on_generation=snapshots.append,
    )
    resumed = resume_ge(
        grammar,
        config,
        snapshots[1],
        seed=9,
        evaluate=evaluate,
    )
    assert resumed == continuous


@pytest.mark.parametrize("failure", ["rng", "restore", "fitness"])
def test_ge_resume_failure_preserves_evaluator_state(failure):
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(population_size=4, genome_length=3, generations=3)
    evaluator = _StatefulEvaluator()
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=31,
        evaluate=evaluator,
        on_generation=snapshots.append,
    )
    snapshot = snapshots[0]
    evaluator.restore_state({"fitness": {"live-state": 7.0}})
    original_state = evaluator.snapshot_state()
    original_restore_calls = evaluator.restore_calls

    if failure == "rng":
        snapshot = replace(snapshot, rng_state={"invalid": True})
        message = "RNG state"
    elif failure == "restore":
        snapshot = replace(
            snapshot,
            evaluation_state={
                "fitness": {item.candidate_id: 999.0 for item in snapshot.population},
                "raise_after_mutation": True,
            },
        )
        message = "simulated evaluator restore failure"
    else:
        snapshot = replace(
            snapshot,
            evaluation_state={
                "fitness": {item.candidate_id: 999.0 for item in snapshot.population}
            },
        )
        message = "fitness does not match"

    with pytest.raises(ValueError, match=message):
        resume_ge(
            grammar,
            config,
            snapshot,
            seed=31,
            evaluate=evaluator,
        )

    assert evaluator.snapshot_state() == original_state
    expected_restores = 0 if failure == "rng" else 2
    assert evaluator.restore_calls == original_restore_calls + expected_restores


class _StatefulEvaluator:
    def __init__(self):
        self._fitness = {}
        self.restore_calls = 0

    def __call__(self, population):
        values = tuple(float(index) for index, _ in enumerate(population))
        self._fitness = {
            item.candidate_id: value
            for item, value in zip(population, values, strict=True)
        }
        return values

    def refresh(self, population):
        return tuple(self._fitness[item.candidate_id] for item in population)

    @property
    def ranking_snapshot(self):
        return SimpleNamespace(fitness=self._fitness)

    def snapshot_state(self):
        return {"fitness": dict(self._fitness)}

    def restore_state(self, state):
        self.restore_calls += 1
        self._fitness = dict(state["fitness"])
        if state.get("raise_after_mutation"):
            raise ValueError("simulated evaluator restore failure")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"tournament_size": 1}, "search configuration"),
        ({"mutation_probability": 0.25}, "search configuration"),
        ({"rejection_attempt_factor": 31}, "search configuration"),
        (
            {"variation_profile": "modern"},
            "search configuration",
        ),
    ],
)
def test_ge_resume_rejects_changed_evolution_dynamics(change, message):
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(population_size=4, genome_length=3, generations=3)
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=14,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )
    altered = _search_config(**{**config.__dict__, **change})

    with pytest.raises(ValueError, match=message):
        resume_ge(
            grammar,
            altered,
            snapshots[0],
            seed=14,
            evaluate=lambda population: tuple(
                float(i) for i, _ in enumerate(population)
            ),
        )


def test_ge_resume_allows_extending_only_generation_budget():
    grammar = parse_bnf("<start> ::= cx | pmx")
    initial = _search_config(population_size=4, genome_length=3, generations=3)
    extended = _search_config(population_size=4, genome_length=3, generations=4)

    def evaluate(population):
        return tuple(float(i) for i, _ in enumerate(population))

    snapshots = []
    run_ge(grammar, initial, seed=15, evaluate=evaluate, on_generation=snapshots.append)

    resumed = resume_ge(grammar, extended, snapshots[1], seed=15, evaluate=evaluate)
    continuous = run_ge(grammar, extended, seed=15, evaluate=evaluate)
    assert resumed == continuous


def test_ge_resume_rejects_snapshot_mapped_with_another_grammar():
    original_grammar = parse_bnf("<start> ::= cx")
    changed_grammar = parse_bnf("<start> ::= pmx")
    config = _search_config(population_size=2, genome_length=2, generations=2)
    snapshots = []
    run_ge(
        original_grammar,
        config,
        seed=11,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )

    with pytest.raises(ValueError, match="configured grammar"):
        resume_ge(
            changed_grammar,
            config,
            snapshots[0],
            seed=11,
            evaluate=lambda population: tuple(
                float(i) for i, _ in enumerate(population)
            ),
        )


def test_ge_resume_rejects_grammar_change_outside_current_derivations():
    original = parse_bnf("<start> ::= cx")
    changed = parse_bnf("<start> ::= cx\n<unused> ::= extra")
    config = _search_config(population_size=2, genome_length=2, generations=2)
    snapshots = []
    run_ge(
        original,
        config,
        seed=13,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )

    with pytest.raises(ValueError, match="grammar fingerprint"):
        resume_ge(
            changed,
            config,
            snapshots[0],
            seed=13,
            evaluate=lambda population: tuple(
                float(i) for i, _ in enumerate(population)
            ),
        )


@pytest.mark.parametrize("fingerprint", ["short", "g" * 64])
def test_ge_snapshot_rejects_invalid_grammar_fingerprint(fingerprint):
    grammar = parse_bnf("<start> ::= cx")
    config = _search_config(population_size=2, genome_length=2, generations=1)
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=16,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )

    with pytest.raises(ValueError, match="grammar fingerprint"):
        replace(snapshots[0], grammar_fingerprint=fingerprint)


def test_ge_resume_rejects_individual_with_different_codon_domain():
    grammar = parse_bnf("<start> ::= cx")
    config = _search_config(population_size=2, genome_length=2, generations=2)
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=12,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )
    snapshot = snapshots[0]
    genome = (0, 0)
    altered = tuple(
        Individual(genome, map_genome(grammar, genome), 1.0, 16)
        for _ in snapshot.population
    )
    inconsistent = type(snapshot)(
        snapshot.generation,
        altered,
        snapshot.evaluations,
        snapshot.rng_state,
        snapshot.variation_events,
        snapshot.seed,
        snapshot.codon_values,
        snapshot.search_config,
        snapshot.grammar_fingerprint,
    )

    with pytest.raises(ValueError, match="individual codon values"):
        resume_ge(
            grammar,
            config,
            inconsistent,
            seed=12,
            evaluate=lambda population: tuple(
                float(i) for i, _ in enumerate(population)
            ),
        )


@pytest.mark.parametrize(
    ("config_change", "message"),
    [
        ({"population_size": 2}, "population size"),
        ({"genome_length": 4}, "genome length"),
    ],
)
def test_ge_resume_rejects_snapshot_from_another_configuration(config_change, message):
    grammar = parse_bnf("<start> ::= cx | pmx")
    original = _search_config(population_size=4, genome_length=3, generations=3)
    snapshots = []
    run_ge(
        grammar,
        original,
        seed=7,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )
    changed = _search_config(**{**original.__dict__, **config_change})

    with pytest.raises(ValueError, match=message):
        resume_ge(
            grammar,
            changed,
            snapshots[0],
            seed=7,
            evaluate=lambda population: tuple(
                float(i) for i, _ in enumerate(population)
            ),
        )


def test_ge_resume_rejects_unevaluated_snapshot_population():
    grammar = parse_bnf("<start> ::= cx")
    config = _search_config(population_size=2, genome_length=2, generations=2)
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=8,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
        on_generation=snapshots.append,
    )
    invalid = snapshots[0]
    invalid_population = tuple(
        type(item)(item.genome, item.mapping, None) for item in invalid.population
    )
    with pytest.raises(ValueError, match="evaluated"):
        type(invalid)(
            invalid.generation,
            invalid_population,
            invalid.evaluations,
            invalid.rng_state,
            invalid.variation_events,
        )


def test_ge_evaluator_must_return_a_complete_cohort():
    grammar = parse_bnf("<start> ::= cx")
    config = _search_config(population_size=2, genome_length=2)

    def incomplete(population):
        return (0.0,)

    try:
        run_ge(grammar, config, seed=1, evaluate=incomplete)
    except ValueError as error:
        assert "one fitness" in str(error)
    else:
        raise AssertionError("incomplete evaluator result must be rejected")


@pytest.mark.parametrize("seed", [-1, 1.0, True])
def test_ge_rejects_ambiguous_seed(seed):
    grammar = parse_bnf("<start> ::= cx")
    with pytest.raises(ValueError, match="non-negative integer"):
        run_ge(
            grammar,
            _search_config(population_size=2, genome_length=2),
            seed=seed,
            evaluate=lambda population: tuple(
                float(i) for i, _ in enumerate(population)
            ),
        )


def test_ge_result_rejects_invalid_direct_construction():
    grammar = parse_bnf("<start> ::= cx")
    individual = initialize(
        grammar, size=1, genome_length=2, rng=np.random.default_rng(2)
    )[0]
    from mohh.search.ge.models import GESearchResult

    with pytest.raises(ValueError, match="must be evaluated"):
        GESearchResult((individual,), 0, 0, 1)


def test_ge_result_distinguishes_unknown_and_invalid_objective_counts():
    result = run_ge(
        parse_bnf("<start> ::= cx"),
        _search_config(population_size=2, genome_length=2, generations=1),
        seed=2,
        evaluate=lambda population: (1.0,) * len(population),
    )
    assert result.objective_evaluations is None
    with pytest.raises(ValueError, match="non-negative or unknown"):
        replace(result, objective_evaluations=-1)


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan")])
def test_ge_rejects_invalid_mutation_probability(probability):
    with pytest.raises(ValueError, match="mutation probability"):
        _search_config(mutation_probability=probability)


@pytest.mark.parametrize("factor", [0, -1, True, 1.5])
def test_ge_rejects_invalid_rejection_attempt_factor(factor):
    with pytest.raises(ValueError, match="rejection attempt factor"):
        _search_config(rejection_attempt_factor=factor)


@pytest.mark.parametrize("policy", [None, 0, 1, "reject"])
def test_ge_rejects_non_boolean_duplicate_policy(policy):
    with pytest.raises(ValueError, match="duplicate phenotype policy"):
        _search_config(reject_duplicate_phenotypes=policy)


def test_ge_default_config_is_canonical():
    config = GESearchConfig()

    assert config.population_size == 50
    assert config.generations == 30
    assert config.offspring_size == 50
    assert config.effective_elite_size() == 0
    assert config.effective_representative_size() == 50


def test_ge_explicit_elite_size_controls_representatives():
    config = GESearchConfig(
        population_size=50,
        genome_length=16,
        generations=1,
        offspring_size=50,
        elite_size=10,
    )

    assert config.effective_elite_size() == 10


@pytest.mark.parametrize("elite_size", [True, 60])
def test_ge_rejects_invalid_explicit_elite_size(elite_size):
    with pytest.raises(ValueError, match="elite size"):
        GESearchConfig(
            population_size=50,
            genome_length=16,
            generations=1,
            offspring_size=50,
            elite_size=elite_size,
        )


@pytest.mark.parametrize("field", ["population_size", "genome_length", "generations"])
def test_ge_rejects_boolean_budgets(field):
    values = GESearchConfig().__dict__.copy()
    values[field] = True
    with pytest.raises(ValueError):
        _search_config(**values)


def test_ge_rejects_boolean_mutation_probability():
    with pytest.raises(ValueError, match="mutation probability"):
        _search_config(mutation_probability=True)


def test_ge_rejects_non_finite_fitness():
    grammar = parse_bnf("<start> ::= cx")
    config = _search_config(population_size=2, genome_length=2)
    with pytest.raises(ValueError, match="finite"):
        run_ge(
            grammar,
            config,
            seed=1,
            evaluate=lambda population: (float("nan"),) * len(population),
        )


def test_ge_vertical_flow_reaches_moea_and_shared_ranking():
    grammar = parse_bnf("<start> ::= <op> <op>\n<op> ::= cx | pmx | ox")
    distance = np.array([[0, 1], [1, 0]], dtype=np.int64)
    flows = np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]], dtype=np.int64)
    instances = {"smoke": MQAP(distance, flows)}
    moea_config = MoeadConfig(partitions=1, neighbors=2, generations=1)

    def run_moea(operator, problem, seed):
        return MoeadAdapter(PermutationCrossover(operator), NoMutation()).run(
            PymooProblem(problem), moea_config, seed
        )

    context = EvaluationContext("ge-smoke", ("smoke",), "moead", 3, "g1")

    evaluate = HistoricalPermutationEvaluator(instances, context, run_moea)

    result = run_ge(
        grammar,
        _search_config(
            population_size=2,
            genome_length=2,
            generations=2,
            variation_profile="modern",
        ),
        seed=3,
        evaluate=evaluate,
    )
    assert result.evaluations == 10
    assert evaluate.evaluation_count == 12
    assert result.candidate_evaluations == 10
    assert evaluate.objective_evaluations == 12
    assert result.objective_evaluations == 12
    assert all(item.fitness is not None for item in result.population)
    assert len({item.candidate_id for item in result.population}) == 2


def test_shared_ge_evaluator_rejects_invalid_mappings_before_execution():
    grammar = parse_bnf("<start> ::= cx")
    config = _search_config(population_size=2, genome_length=2)
    invalid = run_ge(
        grammar,
        config,
        seed=3,
        evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
    ).population[0]
    invalid = type(invalid)(
        invalid.genome,
        type(invalid.mapping)(
            None,
            invalid.mapping.genome,
            invalid.mapping.used_codons,
            invalid.mapping.codon_cursor,
            invalid.mapping.unique_codon_positions_used,
            invalid.mapping.expansions,
            invalid.mapping.nodes,
            invalid.mapping.wraps,
            invalid.mapping.depth,
            True,
            "DEPTH_LIMIT",
        ),
    )
    from mohh.search.ge.evaluation import evaluate_population

    with pytest.raises(ValueError, match="invalid mappings"):
        evaluate_population((invalid,), {}, None, None)


def test_resume_rejects_a_different_snapshot_seed():
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(population_size=4, genome_length=3, generations=3)
    snapshots = []
    run_ge(
        grammar,
        config,
        seed=19,
        evaluate=lambda population: tuple(
            float(index) for index, _ in enumerate(population)
        ),
        on_generation=snapshots.append,
    )
    with pytest.raises(ValueError, match="snapshot seed"):
        resume_ge(
            grammar,
            config,
            snapshots[0],
            seed=20,
            evaluate=lambda population: tuple(
                float(index) for index, _ in enumerate(population)
            ),
        )


def test_replacement_without_elitism_keeps_global_best_candidates():
    grammar = parse_bnf("<start> ::= cx")
    parents = tuple(
        _evaluated_individual(grammar, f"parent-{index}", index, float(index))
        for index in range(4)
    )
    children = tuple(
        _evaluated_individual(grammar, f"child-{index}", index + 10, 100.0 + index)
        for index in range(2)
    )

    result = replace_population(parents, children)

    assert {item.candidate_id for item in result} == {
        "parent-0",
        "parent-1",
        "parent-2",
        "parent-3",
    }
    assert tuple(item.candidate_id for item in result) == (
        "parent-0",
        "parent-1",
        "parent-2",
        "parent-3",
    )


def test_replacement_truncates_elite_plus_children_to_population_size():
    grammar = parse_bnf("<start> ::= cx")
    parents = tuple(
        _evaluated_individual(grammar, f"parent-{index}", index, float(index))
        for index in range(50)
    )
    children = tuple(
        _evaluated_individual(grammar, f"child-{index}", index + 50, 100.0 + index)
        for index in range(50)
    )

    result = replace_population(parents, children, elite_size=15)

    assert len(result) == 50
    assert tuple(item.candidate_id for item in result[:15]) == tuple(
        f"parent-{index}" for index in range(15)
    )
    assert all(item.candidate_id.startswith("child-") for item in result[15:])


def test_replacement_without_elitism_selects_best_global_cohort():
    grammar = parse_bnf("<start> ::= cx")
    parents = tuple(
        _evaluated_individual(grammar, f"parent-{index}", index, 10.0 + index)
        for index in range(4)
    )
    children = tuple(
        _evaluated_individual(grammar, f"child-{index}", index + 10, float(index))
        for index in range(2)
    )

    result = replace_population(parents, children, elite_size=0)

    assert tuple(item.candidate_id for item in result) == (
        "child-0",
        "child-1",
        "parent-0",
        "parent-1",
    )


def test_ge_default_population_stays_fixed_at_generation_boundaries():
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(
        population_size=50,
        genome_length=4,
        generations=2,
        offspring_size=50,
        elite_size=0,
        reject_duplicate_phenotypes=False,
    )
    cohorts = []
    snapshots = []

    def evaluate(population):
        cohorts.append(len(population))
        return tuple(float(index) for index in range(len(population)))

    result = run_ge(
        grammar,
        config,
        seed=42,
        evaluate=evaluate,
        on_generation=snapshots.append,
    )

    assert cohorts == [50, 100, 100]
    assert [len(snapshot.population) for snapshot in snapshots] == [50, 50, 50]
    assert len(result.population) == config.population_size
    assert result.evaluations == 250


@pytest.mark.parametrize(("generations", "offspring_size"), [(1, 2), (2, 3)])
def test_ge_budget_counts_initial_and_generation_cohorts(generations, offspring_size):
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(
        population_size=6,
        genome_length=4,
        generations=generations,
        offspring_size=offspring_size,
    )
    evaluator_calls = []
    snapshots = []

    def evaluate(population):
        evaluator_calls.append(tuple(item.candidate_id for item in population))
        return tuple(float(index) for index in range(len(population)))

    result = run_ge(
        grammar,
        config,
        seed=32,
        evaluate=evaluate,
        on_generation=snapshots.append,
    )

    expected_evaluations = config.population_size + generations * (
        config.population_size + offspring_size
    )
    assert result.generations == generations
    assert result.evaluations == expected_evaluations
    assert len(result.variation_events) == generations
    assert len(snapshots) == generations + 1
    assert [len(cohort) for cohort in evaluator_calls] == [
        config.population_size,
        *[config.population_size + offspring_size] * generations,
    ]
    assert [snapshot.evaluations for snapshot in snapshots] == [
        config.population_size,
        *[
            config.population_size + index * (config.population_size + offspring_size)
            for index in range(1, generations + 1)
        ],
    ]


def test_ge_does_not_recalculate_fitness_after_replacement():
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(
        population_size=4,
        genome_length=4,
        generations=1,
        offspring_size=2,
        mutation_probability=0.0,
    )
    evaluated_cohorts = []

    def evaluate(population):
        evaluated_cohorts.append(tuple(item.candidate_id for item in population))
        return tuple(
            float(index) if item.candidate_id.startswith("initial:") else 100.0
            for index, item in enumerate(population)
        )

    result = run_ge(grammar, config, seed=5, evaluate=evaluate)

    assert len(evaluated_cohorts) == 2
    assert len(evaluated_cohorts[0]) == 4
    assert len(evaluated_cohorts[1]) == 6
    assert result.evaluations == 10
    assert {item.candidate_id for item in result.population} == {
        "initial:0",
        "initial:1",
        "initial:2",
        "initial:3",
    }
    assert tuple(item.fitness for item in result.population) == (0.0, 1.0, 2.0, 3.0)


def test_ge_evaluation_failure_does_not_publish_partial_generation():
    grammar = parse_bnf("<start> ::= cx | pmx")
    config = _search_config(
        population_size=4, genome_length=4, generations=2, offspring_size=2
    )
    snapshots = []
    call_count = 0

    def fail_on_second_generation(population):
        nonlocal call_count
        call_count += 1
        if call_count == 3:
            raise RuntimeError("controlled evaluation failure")
        return tuple(float(index) for index in range(len(population)))

    with pytest.raises(RuntimeError, match="controlled evaluation failure"):
        run_ge(
            grammar,
            config,
            seed=17,
            evaluate=fail_on_second_generation,
            on_generation=snapshots.append,
        )

    assert [snapshot.generation for snapshot in snapshots] == [0, 1]
    assert snapshots[-1].evaluations == 10
    assert len(snapshots[-1].population) == config.population_size
    assert len(snapshots[-1].variation_events) == 1


def _evaluated_individual(grammar, candidate_id, codon, fitness):
    genome = (codon, codon)
    return Individual(
        genome,
        map_genome(grammar, genome),
        fitness,
        candidate_id=candidate_id,
    )
