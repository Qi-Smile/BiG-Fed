"""Fed-MS Filter using Trimmed Mean."""

import torch
from typing import Dict, Tuple
from ..base import BaseValidator


class FedMSFilter(BaseValidator):
    """
    Fed-MS Filter - Multi-Server Model Filtering using Trimmed Mean.

    Client downloads models from all P servers and applies Trimmed Mean
    to filter out Byzantine server models.

    Parameters:
        trim_num: Number to trim from each end (default: 1)
                  Should be set to m_p (Byzantine server count)

    Workflow:
        1. Client uploads to 1 randomly assigned server
        2. All servers aggregate using FedAvg (no server-side defense)
        3. Client downloads models from ALL P servers
        4. Client applies Trimmed Mean to filter Byzantine servers

    Reference:
        Lian et al., "Can Decentralized Algorithms Outperform
        Centralized Algorithms? A Case Study for Decentralized
        Parallel Stochastic Gradient Descent", NeurIPS 2017
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.trim_num = params.get('trim_num', 1)

    def validate(
        self,
        received_dict: Dict[str, torch.Tensor],
        local_dict: Dict[str, torch.Tensor],
        round_num: int,
        total_rounds: int,
        **context
    ) -> Tuple[bool, Dict[str, torch.Tensor]]:
        """
        Validate using Fed-MS Trimmed Mean filtering.

        Args:
            received_dict: Model from assigned server (not used in Fed-MS)
            local_dict: Client's local model
            round_num: Current round number
            total_rounds: Total rounds
            **context: Must contain 'all_server_dicts' - models from all P servers

        Returns:
            (accept: bool, final_model: dict)
        """
        # Get models from all servers
        all_server_dicts = context.get('all_server_dicts', [received_dict])

        if len(all_server_dicts) == 1:
            # Only one server, no filtering possible
            return True, received_dict

        n = len(all_server_dicts)  # P servers
        # Ensure we trim a valid amount
        trim = min(self.trim_num, (n - 1) // 2)

        # Apply Trimmed Mean to filter Byzantine servers
        filtered_dict = {}
        for key in all_server_dicts[0].keys():
            # Stack all server models for this parameter
            stacked = torch.stack(
                [d[key].float() for d in all_server_dicts],
                dim=0
            )

            # Sort along server dimension
            sorted_params, _ = torch.sort(stacked, dim=0)

            # Trim top and bottom trim_num servers
            if trim > 0:
                trimmed = sorted_params[trim : n - trim]
            else:
                trimmed = sorted_params

            # Mean of remaining server models
            filtered_dict[key] = torch.mean(trimmed, dim=0)

        return True, filtered_dict
