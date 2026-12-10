"""Load focused functions from the pinned official Morales source checkout."""

import ast
import random
import subprocess
from collections import deque
from pathlib import Path

import numpy as np
from pymoo.indicators.hv import HV

REFERENCE_REPOSITORY = "https://github.com/AdrianMP1/MOHH-Specialized-Operators"
REFERENCE_COMMIT = "e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1"
SOURCE_FILES = (
    "src/mohh/core/problem/instance.py",
    "src/mohh/core/representation/mapper.py",
    "src/mohh/core/utilities/algorithm/MO.py",
    "src/mohh/evaluation/experiment.py",
    "src/mohh/evaluation/params.py",
    "src/mohh/generation/algorithm/hyperheuristic.py",
    "src/mohh/generation/operators/crossover.py",
    "src/mohh/generation/operators/mutation.py",
    "src/mohh/generation/operators/selection.py",
    "src/mohh/generation/params.py",
)


def load_morales_final_functions(root: Path):
    """Compile original front, normalization, and HV functions from source."""
    _validate_checkout(root)
    source = root / "src/mohh"
    mo_tree = _parse(source / "core/utilities/algorithm/MO.py")
    evaluation_tree = _parse(source / "evaluation/experiment.py")
    parameters = _parse(source / "evaluation/params.py")
    maximizing = _dictionary(parameters, "problem_params")["OPTIMIZATION_KIND"]
    namespace = {"np": np, "HV": HV, "sign": 1 if maximizing else -1}

    for name in (
        "dominates_vectorized",
        "non_dominated_sorting_vectorized",
        "compute_hypervolume",
    ):
        _compile_definition(mo_tree, name, namespace)
    _compile_definition(evaluation_tree, "normalize_values", namespace)
    namespace["reference_point"] = _reference_point(evaluation_tree)
    comprobate = next(
        node
        for node in ast.walk(evaluation_tree)
        if isinstance(node, ast.FunctionDef) and node.name == "comprobate"
    )
    _compile_node(comprobate, namespace)
    return namespace


def load_morales_random_key_sampler(root: Path):
    """Load the original MOSampling.generate method from the pinned checkout."""
    _validate_checkout(root)
    tree = _parse(root / "src/mohh/core/problem/instance.py")
    sampler = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MOSampling"
    )
    method = next(
        node
        for node in sampler.body
        if isinstance(node, ast.FunctionDef) and node.name == "generate"
    )
    namespace = {"np": np}
    _compile_node(method, namespace)
    return namespace["generate"]


def load_morales_random_key_decoder(root: Path):
    """Load the original random-key decoder from the pinned checkout."""
    _validate_checkout(root)
    tree = _parse(root / "src/mohh/core/problem/instance.py")
    instance = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Instance"
    )
    method = next(
        node
        for node in instance.body
        if isinstance(node, ast.FunctionDef) and node.name == "_decode_random_keys"
    )
    namespace = {"np": np}
    _compile_node(method, namespace)
    return namespace["_decode_random_keys"]


def load_morales_ge_variation_functions(root: Path):
    """Compile original GE crossover/mutation methods from the pinned source."""
    _validate_checkout(root)
    source = root / "src/mohh"
    crossover_tree = _parse(source / "generation/operators/crossover.py")
    mutation_tree = _parse(source / "generation/operators/mutation.py")
    parameters = _parse(source / "generation/params.py")
    namespace = {"np": np, "random": random}
    _compile_class_method(
        crossover_tree, "KPointCrossover", "run", "k_point_crossover_run", namespace
    )
    _compile_class_method(
        mutation_tree, "BitFlipMutation", "run", "bit_flip_mutation_run", namespace
    )
    namespace["codon_size"] = _dictionary(parameters, "hh_params")["CODON_SIZE"]
    return namespace


def load_morales_mapper(root: Path):
    """Compile the original genotype-to-phenotype mapper from the pinned source."""
    _validate_checkout(root)
    tree = _parse(root / "src/mohh/core/representation/mapper.py")
    namespace = {"np": np, "deque": deque}
    _compile_definition(tree, "map_ind_from_genome", namespace)
    return namespace["map_ind_from_genome"]


def load_morales_tournament_run(root: Path):
    """Compile original Tournament.run with injectable random.sample."""
    _validate_checkout(root)
    tree = _parse(root / "src/mohh/generation/operators/selection.py")
    namespace = {"random": random}
    _compile_class_method(tree, "Tournament", "run", "tournament_run", namespace)
    return namespace


def load_morales_replacement_step(root: Path):
    """Compile original HyperHeuristic.replace_step for elitism comparison."""
    _validate_checkout(root)
    tree = _parse(root / "src/mohh/generation/algorithm/hyperheuristic.py")
    namespace: dict[str, object] = {}
    _compile_class_method(
        tree, "HyperHeuristic", "replace_step", "replace_step", namespace
    )
    return namespace["replace_step"]


def _compile_class_method(tree, class_name, method_name, alias, namespace):
    definition = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
        for node in node.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    _compile_node(definition, namespace)
    namespace[alias] = namespace.pop(method_name)


def _validate_checkout(root: Path) -> None:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != REFERENCE_COMMIT:
        raise ValueError(
            f"expected {REFERENCE_REPOSITORY}@{REFERENCE_COMMIT}, got {revision}"
        )
    for relative_path in SOURCE_FILES:
        pinned_source = subprocess.run(
            ["git", "show", f"{REFERENCE_COMMIT}:{relative_path}"],
            cwd=root,
            check=True,
            capture_output=True,
        ).stdout
        if (root / relative_path).read_bytes() != pinned_source:
            raise ValueError(f"pinned Morales source changed: {relative_path}")


def _parse(path: Path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _dictionary(tree, name):
    assignment = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        )
    )
    return ast.literal_eval(assignment.value)


def _reference_point(tree):
    assignment = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "nadir_point"
            for target in node.targets
        )
    )
    value = assignment.value.args[0]
    return np.asarray(ast.literal_eval(value), dtype=np.float64)


def _compile_definition(tree, name, namespace):
    definition = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    _compile_node(definition, namespace)


def _compile_node(node, namespace):
    module = ast.Module(body=[node], type_ignores=[])
    code = compile(ast.fix_missing_locations(module), "pinned-morales-source", "exec")
    exec(code, namespace)
