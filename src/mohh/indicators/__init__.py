"""Scientific indicators separated from search and ranking policies."""

from mohh.indicators.hypervolume import morales_hypervolume
from mohh.indicators.igd import inverted_generational_distance
from mohh.indicators.registry import IndicatorRegistry

__all__ = [
    "IndicatorRegistry",
    "inverted_generational_distance",
    "morales_hypervolume",
]
