"""Canonical inner-MOEA profile for operator searches (GE and LLaMEA).

One independent MOEA/D execution per train instance per candidate operator,
always with the same parameters -- the global search profile, immutable by
design (the same idea as the old ``mo_params`` dict of the working cluster
project):

    MO_MODEL = MOEAD, population 105, generations 300, crossover-only
    (mutation disabled), Riesz-energy reference directions.

Both search methods (GE and LLaMEA) resolve their inner MOEA through
:func:`canonical_search_moea`, so a search config can never silently drift
to a different inner algorithm or budget. Final evaluation is a separate
protocol (500 generations) and does not use this profile.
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
    }
)

#: Standard inner MOEA name. LLaMEA's cluster profile may opt into the
#: equivalent pymoo batch implementation without changing GE or final runs.
SEARCH_MOEA_NAME = "moead"
SEARCH_MOEA_NAMES = frozenset(("moead", "parallel_moead"))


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
    return all(effective.get(key) == value for key, value in canonical.items())


#: Explicit marker for smoke/test configurations: the canonical profile is
#: waived only when a JSON config declares ``"profile": "smoke"``. This is
#: how the fast CLI smoke fixtures keep tiny MOEAs without opening a silent
#: hole in production: unmarked configs must match the canonical profile.
SMOKE_PROFILE = "smoke"


def is_smoke_profile(value: object) -> bool:
    """True when a JSON mapping explicitly declares the smoke profile."""
    return isinstance(value, Mapping) and value.get("profile") == SMOKE_PROFILE
