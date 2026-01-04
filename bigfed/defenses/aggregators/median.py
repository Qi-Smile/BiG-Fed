"""Coordinate-wise Median aggregator."""

import torch
from typing import List, Dict
from ..base import BaseAggregator


class MedianAggregator(BaseAggregator):
    """
    Coordinate-wise Median aggregator.

    For each parameter coordinate, takes the median value across all clients.
    Robust to coordinate-wise Byzantine attacks.

    Reference:
        Yin et al., "Byzantine-Robust Distributed Learning:
        Towards Optimal Statistical Rates", ICML 2018
    """

    def __init__(self, **params):
        super().__init__(**params)

    def aggregate(
        self,
        model_dicts: List[Dict[str, torch.Tensor]],
        **context
    ) -> Dict[str, torch.Tensor]:
        """Aggregate using coordinate-wise median."""
        if not model_dicts:
            raise ValueError("Cannot aggregate empty list of models")

        result = {}
        for key in model_dicts[0].keys():
            # Stack all parameters along new dimension (dim=0)
            stacked = torch.stack([d[key].float() for d in model_dicts], dim=0)

            # Take median along the first dimension
            result[key] = torch.median(stacked, dim=0).values

        return result
