"""Resolve trusted GE configuration into validated runtime components."""

import os
from dataclasses import asdict, replace
from pathlib import Path

from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.cli.io import load_json
from mohh.configuration.ge import GEExperimentConfig
from mohh.configuration.models import ComponentConfig
from mohh.grammar import Grammar, parse_bnf
from mohh.grammar.validation import validate_grammar
from mohh.moea import default_moea_registry
from mohh.moea.mutation import NoMutation
from mohh.operators.primitives import default_primitive_registry
from mohh.operators.registry import default_operator_registry
from mohh.problems import default_problem_registry
from mohh.problems.contracts import Problem


def load_ge_configuration(
    path: Path,
) -> tuple[GEExperimentConfig, Grammar, bytes, dict[str, Problem]]:
    """Load only registered problems, primitives and MOEAs from JSON."""
    config = GEExperimentConfig.from_mapping(load_json(path))
    # Cluster replicas: MOHH_SEED overrides the config seed so each node
    # runs an independent replica (same design, different trajectory).
    override = os.environ.get("MOHH_SEED", "").strip()
    if override:
        try:
            seed = int(override)
        except ValueError as error:
            raise ValueError("MOHH_SEED must be an integer") from error
        config = replace(config, seed=seed)
    source = _grammar_bytes(path, config.grammar)
    grammar = parse_bnf(source.decode("utf-8"))
    validate_grammar(grammar)
    _validate_primitives(grammar)
    instances = _build_instances(config)
    config = resolve_moea_configuration(config, instances)
    return config, grammar, source, instances


def _grammar_bytes(config_path: Path, relative: str) -> bytes:
    root = config_path.parent.resolve()
    source_path = (root / relative).resolve()
    if not source_path.is_relative_to(root):
        raise ValueError("grammar path resolves outside the configuration directory")
    return source_path.read_bytes()


def _validate_primitives(grammar: Grammar) -> None:
    registry = default_primitive_registry()
    for choices in grammar.productions.values():
        for alternative in choices:
            for token in alternative:
                if token.startswith("<"):
                    continue
                if token in registry.names():
                    continue
                if _is_expression_token(token):
                    continue
                registry.resolve(token)


def _is_expression_token(token: str) -> bool:
    """Accept Morales expression terminals resolved by the safe interpreter."""
    return bool(token) and all(
        character.isalnum() or character in "_()," for character in token
    )


def _build_instances(config: GEExperimentConfig) -> dict[str, Problem]:
    registry = default_problem_registry()
    return {
        item.instance_id: registry.build(
            item.problem.name, **dict(item.problem.parameters or {})
        )
        for item in config.selected_instances
    }


def resolve_moea_configuration(
    config: GEExperimentConfig, instances: dict[str, Problem]
) -> GEExperimentConfig:
    registry = default_moea_registry()
    effective = registry.resolve_config(config.moea.name, config.moea.parameters or {})
    capabilities = registry.capabilities(config.moea.name)
    for problem in instances.values():
        capabilities.validate(problem)
        validate_problem = getattr(effective, "validate_problem", None)
        if callable(validate_problem):
            validate_problem(problem)
    registry.build(
        config.moea.name,
        effective,
        PermutationCrossover(default_operator_registry().pair("cx")),
        NoMutation(),
        PermutationRandomSampling(),
    )
    return replace(config, moea=ComponentConfig(config.moea.name, asdict(effective)))
