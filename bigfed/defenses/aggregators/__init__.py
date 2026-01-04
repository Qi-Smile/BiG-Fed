"""Aggregator factory function."""

from .fedavg import FedAvgAggregator
from .krum import KrumAggregator
from .median import MedianAggregator
from .trimmed_mean import TrimmedMeanAggregator
from .fltrust import FLTrustAggregator
from .geometric_median import GeometricMedianAggregator


def get_aggregator(name: str, **params):
    """
    Factory function to create aggregator by name.

    Args:
        name: Aggregator name
        **params: Aggregator-specific parameters

    Returns:
        Aggregator instance

    Raises:
        ValueError: If aggregator name is unknown
    """
    aggregators = {
        'fedavg': FedAvgAggregator,
        'krum': KrumAggregator,
        'median': MedianAggregator,
        'trimmed_mean': TrimmedMeanAggregator,
        'fltrust': FLTrustAggregator,
        'geometric_median': GeometricMedianAggregator,
    }

    if name not in aggregators:
        raise ValueError(
            f"Unknown aggregator: {name}. "
            f"Available: {list(aggregators.keys())}"
        )

    return aggregators[name](**params)


__all__ = [
    'get_aggregator',
    'FedAvgAggregator',
    'KrumAggregator',
    'MedianAggregator',
    'TrimmedMeanAggregator',
    'FLTrustAggregator',
    'GeometricMedianAggregator',
]
