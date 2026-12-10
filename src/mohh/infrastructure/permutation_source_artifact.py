"""Inert, content-addressed source artifact for LLaMEA permutation operators."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from hashlib import sha256
from typing import Mapping

import rfc8785

from mohh.infrastructure.code_validation import (
    extract_source,
    normalize_entrypoint,
    validate_source,
)
from mohh.infrastructure.sandboxed_permutation_protocol import validate_entrypoint

_SCHEMA = "llamea-permutation-source-1"
_DIGEST_LENGTH = 64


@dataclass(frozen=True, slots=True)
class PermutationSourceArtifact:
    """Validated source and identities only; this value never executes code."""

    source: str
    source_sha256: str
    function_name: str = "crossover"
    schema: str = _SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.source, str):
            raise ValueError("permutation source must be text")
        if self.schema != _SCHEMA:
            raise ValueError("unsupported permutation source artifact schema")
        if not _is_function_name(self.function_name):
            raise ValueError("permutation source function name is invalid")
        if not _is_sha256(self.source_sha256):
            raise ValueError("permutation source hash must be a SHA-256 digest")
        if sha256(self.source.encode("utf-8")).hexdigest() != self.source_sha256:
            raise ValueError("permutation source hash does not match source")
        _validate_function_contract(self.source, self.function_name)

    @classmethod
    def create(
        cls, source: str, function_name: str = "crossover"
    ) -> PermutationSourceArtifact:
        """Create an artifact from source text without importing or executing it."""
        normalized_source = normalize_entrypoint(extract_source(source), function_name)
        return cls(
            source=normalized_source,
            source_sha256=sha256(normalized_source.encode("utf-8")).hexdigest(),
            function_name=function_name,
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> PermutationSourceArtifact:
        """Decode and validate the strict JSON-compatible artifact payload."""
        expected = {"schema", "source", "source_sha256", "function_name"}
        if set(payload) != expected:
            raise ValueError("permutation source artifact has an invalid structure")
        values = {key: payload[key] for key in expected}
        if any(type(value) is not str for value in values.values()):
            raise ValueError("permutation source artifact fields must be strings")
        return cls(
            source=values["source"],  # type: ignore[arg-type]
            source_sha256=values["source_sha256"],  # type: ignore[arg-type]
            function_name=values["function_name"],  # type: ignore[arg-type]
            schema=values["schema"],  # type: ignore[arg-type]
        )

    def to_payload(self) -> dict[str, str]:
        """Return the complete JSON-serializable checkpoint representation."""
        return {
            "schema": self.schema,
            "source": self.source,
            "source_sha256": self.source_sha256,
            "function_name": self.function_name,
        }

    @property
    def artifact_sha256(self) -> str:
        """Hash the canonical artifact payload, including its contract metadata."""
        return sha256(rfc8785.dumps(self.to_payload())).hexdigest()


def _validate_function_contract(source: str, function_name: str) -> None:
    validated = validate_source(source)
    if validated.source != source:
        raise ValueError("permutation source must use its canonical extracted text")
    validate_entrypoint(source, function_name)
    tree = ast.parse(source, mode="exec")
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.decorator_list or node.returns is not None:
            raise ValueError(
                "permutation source declarations cannot be decorated or annotated"
            )
        arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        if any(argument.annotation is not None for argument in arguments):
            raise ValueError("permutation source declarations cannot use annotations")
        if node.args.defaults or any(
            default is not None for default in node.args.kw_defaults
        ):
            raise ValueError("permutation source declarations cannot use defaults")


def _is_function_name(value: str) -> bool:
    return isinstance(value, str) and value.isidentifier() and not value.startswith("_")


def _is_sha256(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == _DIGEST_LENGTH
        and all(character in "0123456789abcdef" for character in value)
    )
