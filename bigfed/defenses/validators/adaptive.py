"""Adaptive Validation with time-decaying threshold (BiG-Fed defense)."""

import torch
import numpy as np
from typing import Dict, Tuple
from ..base import BaseValidator


class AdaptiveValidator(BaseValidator):
    """
    Adaptive Validation with time-decaying threshold.

    Uses relative deviation between received and local models,
    with an exponentially decaying threshold over training rounds.

    Parameters:
        gamma_0: Initial threshold (default: 0.3)
        kappa: Decay rate (default: 0.5)
        gamma_min: Minimum threshold floor (default: 0.05)
        xi: Stability constant to avoid division by zero (default: 1e-8)

    Formula:
        d_t = ||w_recv - w_local|| / (||w_local|| + ξ)
        γ_t = γ_0 * exp(-κ * t / T) + γ_min
        Accept if d_t ≤ γ_t

    Reference:
        BiG-Fed paper - Equation 8
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.gamma_0 = params.get('gamma_0', 0.3)
        self.kappa = params.get('kappa', 0.5)
        self.gamma_min = params.get('gamma_min', 0.05)
        self.xi = params.get('xi', 1e-8)

    def validate(
        self,
        received_dict: Dict[str, torch.Tensor],
        local_dict: Dict[str, torch.Tensor],
        round_num: int,
        total_rounds: int,
        **context
    ) -> Tuple[bool, Dict[str, torch.Tensor]]:
        """
        Validate received model using adaptive threshold.

        Args:
            received_dict: Model received from server
            local_dict: Client's local model after training
            round_num: Current round number (1-indexed)
            total_rounds: Total number of training rounds
            **context: Additional context (unused)

        Returns:
            (accept: bool, final_model: dict)
        """
        # Flatten both models to vectors
        recv_flat = self._flatten_model(received_dict)
        local_flat = self._flatten_model(local_dict)

        # Compute relative deviation
        deviation = torch.norm(recv_flat - local_flat) / (torch.norm(local_flat) + self.xi)

        # Compute time-decaying threshold
        gamma_t = self.gamma_0 * np.exp(-self.kappa * round_num / total_rounds) + self.gamma_min

        # Accept if deviation is within threshold
        accept = deviation.item() <= gamma_t

        if accept:
            return True, received_dict
        else:
            # Reject: keep local model
            return False, local_dict
