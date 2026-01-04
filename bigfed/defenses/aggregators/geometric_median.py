"""Geometric Median aggregator (BiG-Fed defense)."""

import torch
from typing import List, Dict
from ..base import BaseAggregator


class GeometricMedianAggregator(BaseAggregator):
    """
    Geometric Median aggregator.

    Finds the point that minimizes the sum of distances to all points.
    Uses Weiszfeld's algorithm for iterative computation.

    Parameters:
        max_iter: Maximum iterations (default: 100)
        eps: Convergence threshold (default: 1e-5)

    Reference:
        BiG-Fed paper (your work)
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.max_iter = params.get('max_iter', 100)
        self.eps = params.get('eps', 1e-5)

    def aggregate(
        self,
        model_dicts: List[Dict[str, torch.Tensor]],
        **context
    ) -> Dict[str, torch.Tensor]:
        """Aggregate using geometric median (Weiszfeld algorithm)."""
        if not model_dicts:
            raise ValueError("Cannot aggregate empty list of models")

        # Flatten all models to vectors
        vectors = torch.stack([self._flatten_model(d) for d in model_dicts])

        # Initialize with coordinate-wise mean
        median = torch.mean(vectors, dim=0)

        # Weiszfeld's algorithm
        for iteration in range(self.max_iter):
            prev_median = median.clone()

            # Compute distances from median to all points
            distances = torch.norm(vectors - median, dim=1)

            # Compute weights (inverse distances)
            # Add eps to avoid division by zero
            weights = 1.0 / (distances + self.eps)

            # Normalize weights
            weights = weights / torch.sum(weights)

            # Weighted average
            median = torch.sum(weights.unsqueeze(1) * vectors, dim=0)

            # Check convergence
            if torch.norm(median - prev_median) < self.eps:
                break

        # Unflatten back to state_dict
        return self._unflatten_model(median, model_dicts[0])
