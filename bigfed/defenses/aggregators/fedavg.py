"""FedAvg aggregator - weighted averaging of model parameters."""

import torch
from typing import List, Dict
from ..base import BaseAggregator


class FedAvgAggregator(BaseAggregator):
    """
    Federated Averaging (FedAvg) aggregator.

    Simply averages the parameters of all client models.
    Supports optional weighted averaging.

    Reference:
        McMahan et al., "Communication-Efficient Learning of Deep Networks
        from Decentralized Data", AISTATS 2017
    """

    def __init__(self, **params):
        super().__init__(**params)

    def aggregate(
        self,
        model_dicts: List[Dict[str, torch.Tensor]],
        **context
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client models by weighted averaging.

        Args:
            model_dicts: List of client model state_dicts
            **context: Optional 'weights' for weighted averaging

        Returns:
            Aggregated model state_dict
        """
        if not model_dicts:
            raise ValueError("Cannot aggregate empty list of models")

        # Get weights if provided
        weights = context.get('weights', None)

        if weights is None:
            # Uniform weights
            weights = [1.0 / len(model_dicts)] * len(model_dicts)
        else:
            # Normalize weights
            total = sum(weights)
            weights = [w / total for w in weights]

        # Weighted average
        result = {}
        for key in model_dicts[0].keys():
            result[key] = sum(
                w * d[key].float() for w, d in zip(weights, model_dicts)
            )

        return result
