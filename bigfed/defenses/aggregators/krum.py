"""Krum and Multi-Krum aggregators."""

import torch
from typing import List, Dict
from ..base import BaseAggregator


class KrumAggregator(BaseAggregator):
    """
    Krum aggregator for Byzantine-robust aggregation.

    Computes pairwise distances between all models and selects
    the model(s) with smallest sum of distances to nearest neighbors.

    Parameters:
        f: Number of Byzantine workers (default: 0)
        multi_krum: Use Multi-Krum (select multiple models) (default: False)
        m: Number of models to select for Multi-Krum (default: 1)

    Reference:
        Blanchard et al., "Machine Learning with Adversaries:
        Byzantine Tolerant Gradient Descent", NeurIPS 2017
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.f = params.get('f', 0)
        self.multi_krum = params.get('multi_krum', False)
        self.m = params.get('m', 1)

    def aggregate(
        self,
        model_dicts: List[Dict[str, torch.Tensor]],
        **context
    ) -> Dict[str, torch.Tensor]:
        """Aggregate using Krum or Multi-Krum."""
        n = len(model_dicts)

        if n <= 2 * self.f + 2:
            raise ValueError(f"Krum requires n > 2f + 2, got n={n}, f={self.f}")

        # Flatten all models to vectors
        vectors = [self._flatten_model(d) for d in model_dicts]

        # Compute pairwise squared distances
        distances = torch.zeros(n, n)
        for i in range(n):
            for j in range(i + 1, n):
                dist = torch.norm(vectors[i] - vectors[j]) ** 2
                distances[i, j] = dist
                distances[j, i] = dist

        # For each model, compute score (sum of distances to n-f-2 closest models)
        scores = []
        for i in range(n):
            # Sort distances for model i
            sorted_dists, _ = torch.sort(distances[i])
            # Sum of distances to n-f-2 closest (excluding distance to self = 0)
            score = torch.sum(sorted_dists[1:n - self.f - 1])
            scores.append(score.item())

        # Select model(s) with smallest score
        if self.multi_krum and self.m > 1:
            # Multi-Krum: select m models with smallest scores
            sorted_indices = sorted(range(n), key=lambda i: scores[i])
            selected_indices = sorted_indices[:self.m]

            # Average selected models
            selected_dicts = [model_dicts[i] for i in selected_indices]
            result = {}
            for key in selected_dicts[0].keys():
                result[key] = torch.mean(
                    torch.stack([d[key].float() for d in selected_dicts]),
                    dim=0
                )
            return result
        else:
            # Standard Krum: select single model with smallest score
            selected_index = min(range(n), key=lambda i: scores[i])
            return model_dicts[selected_index]
