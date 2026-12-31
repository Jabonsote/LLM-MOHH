"""Fixed inner-MOEA profiles for operator searches (GE and LLaMEA).

One independent selected-MOEA execution per train instance per candidate
operator. The selected algorithm stays fixed for the complete search and
shares the 300-generation budget; MOEA/D keeps its additional canonical
neighborhood and energy-direction settings.

Both search methods select one inner MOEA for the whole run. The algorithm is
configurable, but the search budget stays fixed so operator rankings remain
comparable. Final evaluation is a separate protocol.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from mohh.configuration.models import ComponentConfig

#: Global, immutable inner-MOEA parameters for every operator search.
SEARCH_MOEA_PARAMETERS: MappingProxyType[str, object] = MappingProxyType(
    {
        "population_size": 105,
        "generations": 300,
        "direction_method": "energy",
        "neighbors": 10,
        "prob_neighbor_mating": 0.9,
        "mutation_enabled": False,
        "mutation_probability": 0.0,
        "parallel_processes": 1,
    }
)

#: Default GE inner MOEA: pymoo's batch-update ParallelMOEAD with vectorized
#: MQAP evaluation. ``moead`` remains an explicit sequential baseline.
SEARCH_MOEA_NAME = "parallel_moead"
SEARCH_MOEA_NAMES = frozenset(
    ("moead", "parallel_moead", "nsga3", "agemoea2")
)
SEARCH_GENERATIONS = 300


def normalize_search_moea(moea: ComponentConfig) -> ComponentConfig:
    """Fill the fixed search defaults without changing explicit MOEA options."""
    defaults: dict[str, object] = {
        "population_size": 105,
        "generations": SEARCH_GENERATIONS,
    }
    if moea.name in {"moead", "parallel_moead"}:
        defaults.update(
            direction_method="energy",
            neighbors=10,
            prob_neighbor_mating=0.9,
            mutation_enabled=False,
            mutation_probability=0.0,
        )
    return ComponentConfig(moea.name, {**defaults, **dict(moea.parameters or {})})


def canonical_search_moea() -> ComponentConfig:
    """Return the one canonical inner-MOEA component for GE/LLaMEA searches."""
    return ComponentConfig(SEARCH_MOEA_NAME, dict(SEARCH_MOEA_PARAMETERS))


def is_canonical_search_moea(moea: ComponentConfig) -> bool:
    """True when ``moea`` resolves to the canonical search profile.

    Comparison happens on the *effective* parameters after registry
    defaults (e.g. ``eliminate_duplicates=None``, ``ranking_indicator``),
    because raw JSON parameters legitimately omit defaulted fields. The
    canonical fields themselves must match exactly.
    """
    if moea.name not in SEARCH_MOEA_NAMES:
        return False
    parameters = dict(moea.parameters or {})
    # Fast path: raw parameters already match (tests, direct construction).
    if parameters == dict(SEARCH_MOEA_PARAMETERS):
        return True
    from dataclasses import asdict

    from mohh.moea.composition import default_moea_registry

    try:
        effective = asdict(
            default_moea_registry().resolve_config(moea.name, parameters)
        )
    except Exception:  # noqa: BLE001 - unresolvable config is not canonical
        return False
    canonical = SEARCH_MOEA_PARAMETERS
    # Process count is an execution setting, not part of the scientific
    # MOEA/D profile; it may be tuned without changing the profile contract.
    keys = (key for key in canonical if key != "parallel_processes")
    return all(effective.get(key) == canonical[key] for key in keys)


def validate_search_moea(moea: ComponentConfig) -> None:
    """Validate a production search MOEA and the shared search budget."""
    if moea.name not in SEARCH_MOEA_NAMES:
        available = ", ".join(sorted(SEARCH_MOEA_NAMES))
        raise ValueError(f"search MOEA must be one of: {available}")
    parameters = dict(normalize_search_moea(moea).parameters or {})
    if parameters["generations"] != SEARCH_GENERATIONS:
        raise ValueError(f"search MOEA generations must be {SEARCH_GENERATIONS}")
    if (
        parameters.get("mutation_enabled", False) is not False
        or parameters.get("mutation_probability", 0.0) != 0.0
    ):
        raise ValueError("search MOEA mutation must be disabled")
    if moea.name in {"moead", "parallel_moead"}:
        if not is_canonical_search_moea(ComponentConfig(moea.name, parameters)):
            raise ValueError(
                "MOEA/D search requires the canonical energy/neighborhood profile"
            )
        return
    from mohh.moea.composition import default_moea_registry

    try:
        default_moea_registry().resolve_config(moea.name, parameters)
    except ValueError as error:
        raise ValueError(f"invalid search MOEA configuration: {error}") from error


#: Explicit marker for smoke/test configurations: the canonical profile is
#: waived only when a JSON config declares ``"profile": "smoke"``. This is
#: how the fast CLI smoke fixtures keep tiny MOEAs without opening a silent
#: hole in production: unmarked configs must match the canonical profile.
SMOKE_PROFILE = "smoke"


def is_smoke_profile(value: object) -> bool:
    """True when a JSON mapping explicitly declares the smoke profile."""
    return isinstance(value, Mapping) and value.get("profile") == SMOKE_PROFILE
