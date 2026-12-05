"""Load focused functions from the pinned Morales source checkout."""

import ast
import subprocess
from pathlib import Path

import numpy as np
from pymoo.indicators.hv import HV

REFERENCE_COMMIT = "e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1"
SOURCE_FILES = (
    "src/mohh/core/utilities/algorithm/MO.py",
    "src/mohh/evaluation/experiment.py",
    "src/mohh/evaluation/params.py",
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


def _validate_checkout(root: Path) -> None:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != REFERENCE_COMMIT:
        raise ValueError(f"expected Morales {REFERENCE_COMMIT}, got {revision}")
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
