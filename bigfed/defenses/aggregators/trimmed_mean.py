"""Trimmed Mean aggregator."""

import torch
from typing import List, Dict
from ..base import BaseAggregator


class TrimmedMeanAggregator(BaseAggregator):
    """
    Trimmed Mean aggregator.

    For each coordinate, sorts values and removes top/bottom trim_num values,
    then computes mean of remaining values.

    Parameters:
        trim_num: Absolute number to trim from each end (default: 1)
                  Should be set to m_c (Byzantine client count)

    Reference:
        Yin et al., "Byzantine-Robust Distributed Learning:
        Towards Optimal Statistical Rates", ICML 2018
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.trim_num = params.get('trim_num', 1)

    def aggregate(
        self,
        model_dicts: List[Dict[str, torch.Tensor]],
        **context
    ) -> Dict[str, torch.Tensor]:
        """Aggregate using trimmed mean."""
        if not model_dicts:
            raise ValueError("Cannot aggregate empty list of models")

        n = len(model_dicts)
        # Ensure we trim a valid amount (at least 1 value remains)
        trim = min(self.trim_num, (n - 1) // 2)

        result = {}
        for key in model_dicts[0].keys():
            # Stack all parameters
            stacked = torch.stack([d[key].float() for d in model_dicts], dim=0)

            # Sort along first dimension
            sorted_params, _ = torch.sort(stacked, dim=0)

            # Trim top and bottom trim_num values
            if trim > 0:
                trimmed = sorted_params[trim : n - trim]
            else:
                trimmed = sorted_params

            # Mean of trimmed values
            result[key] = torch.mean(trimmed, dim=0)

        return result
