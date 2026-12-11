"""Immutable, injectable registry for MOEA adapters."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping, cast

from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.moea.contracts import Moea
from mohh.moea.pymoo_adapter import (
    AlgorithmFactory,
    MoeaCapabilities,
    PymooMoeaAdapter,
    PymooRunConfig,
)

MoeaBuilder = Callable[[PymooRunConfig, Crossover, Mutation, Sampling | None], Moea]


@dataclass(frozen=True)
class MoeaRegistration:
    """One named adapter and its declared capabilities."""

    name: str
    capabilities: MoeaCapabilities
    builder: MoeaBuilder
    config_type: type[PymooRunConfig] = PymooRunConfig


class MoeaRegistry:
    """Persistent registry; registration returns a new registry instance."""

    def __init__(self, registrations: Mapping[str, MoeaRegistration] | None = None):
        self._registrations = MappingProxyType(dict(registrations or {}))

    def register(self, registration: MoeaRegistration) -> "MoeaRegistry":
        """Return a new registry including ``registration``; duplicates are rejected."""
        if not isinstance(registration, MoeaRegistration):
            raise TypeError("MOEA registration must be a MoeaRegistration")
        if not isinstance(registration.name, str) or not registration.name.strip():
            raise ValueError("MOEA name is required")
        if not callable(registration.builder):
            raise TypeError("MOEA builder must be callable")
        if registration.capabilities.name != registration.name:
            raise ValueError("registration name must match capability name")
        if registration.name in self._registrations:
            raise ValueError(f"MOEA already registered: {registration.name}")
        if not isinstance(registration.config_type, type) or not issubclass(
            registration.config_type, PymooRunConfig
        ):
            raise TypeError("MOEA config_type must extend PymooRunConfig")
        entries = dict(self._registrations)
        entries[registration.name] = registration
        return MoeaRegistry(entries)

    def extend(self, registrations: Mapping[str, MoeaRegistration]) -> "MoeaRegistry":
        """Return a registry with extra entries; existing names are rejected."""
        result: MoeaRegistry = self
        for name in registrations:
            result = result.register(registrations[name])
        return result

    def names(self) -> tuple[str, ...]:
        """Return the registered MOEA names in registration order."""
        return tuple(self._registrations)

    def register_pymoo(
        self,
        name: str,
        capabilities: MoeaCapabilities,
        factory: AlgorithmFactory,
        config_type: type[PymooRunConfig] = PymooRunConfig,
    ) -> "MoeaRegistry":
        """Register any compatible pymoo algorithm without core changes."""
        if not callable(factory):
            raise TypeError("pymoo algorithm factory must be callable")

        def builder(
            config: PymooRunConfig,
            crossover: Crossover,
            mutation: Mutation,
            sampling: Sampling | None,
        ) -> Moea:
            """Instantiate the pymoo adapter; a sampling strategy is mandatory."""
            if sampling is None:
                raise ValueError(f"pymoo MOEA {name!r} requires a sampling strategy")
            return PymooMoeaAdapter(
                capabilities, config, factory, crossover, mutation, sampling
            )

        return self.register(MoeaRegistration(name, capabilities, builder, config_type))

    def capabilities(self, name: str) -> MoeaCapabilities:
        """Return the declared capabilities of a registered MOEA."""
        return self._registration(name).capabilities

    def build(
        self,
        name: str,
        config: PymooRunConfig,
        crossover: Crossover,
        mutation: Mutation,
        sampling: Sampling | None = None,
    ) -> Moea:
        """Instantiate a registered MOEA with the given operators.

        Raises ``TypeError`` when ``config`` is not of the registration's
        config type and ``ValueError`` when checkpoints are requested from an
        adapter that does not support them.
        """
        registration = self._registration(name)
        if not isinstance(config, registration.config_type):
            raise TypeError(
                f"MOEA {name!r} requires {registration.config_type.__name__}"
            )
        if config.evaluation_budgets and not (
            registration.capabilities.supports_checkpoints
        ):
            raise ValueError(f"MOEA {name!r} does not support evaluation checkpoints")
        return registration.builder(config, crossover, mutation, sampling)

    def build_from_parameters(
        self,
        name: str,
        parameters: Mapping[str, object],
        crossover: Crossover,
        mutation: Mutation,
        sampling: Sampling | None = None,
    ) -> Moea:
        """Build a registered MOEA from raw keyword parameters.

        Parameters are validated through the registration's config type, so
        unknown or invalid keys surface as ``ValueError`` before construction.
        """
        config = self.resolve_config(name, parameters)
        return self.build(name, config, crossover, mutation, sampling)

    def resolve_config(
        self, name: str, parameters: Mapping[str, object]
    ) -> PymooRunConfig:
        """Validate parameters once and return the effective typed configuration."""
        registration = self._registration(name)
        config_factory = cast(Callable[..., PymooRunConfig], registration.config_type)
        try:
            return config_factory(**dict(parameters))
        except TypeError as error:
            raise ValueError(
                f"invalid parameters for MOEA {name!r}: {error}"
            ) from error

    def _registration(self, name: str) -> MoeaRegistration:
        try:
            return self._registrations[name]
        except KeyError as error:
            available = ", ".join(self.names()) or "none"
            raise ValueError(
                f"unknown MOEA {name!r}; available: {available}"
            ) from error
