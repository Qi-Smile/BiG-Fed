"""NoValidation validator - always accepts server model."""

import torch
from typing import Dict, Tuple
from ..base import BaseValidator


class NoValidation(BaseValidator):
    """
    No validation - always accept the model from server.

    This is the baseline validator for honest clients who
    blindly trust their assigned server.
    """

    def __init__(self, **params):
        super().__init__(**params)

    def validate(
        self,
        received_dict: Dict[str, torch.Tensor],
        local_dict: Dict[str, torch.Tensor],
        round_num: int,
        total_rounds: int,
        **context
    ) -> Tuple[bool, Dict[str, torch.Tensor]]:
        """
        Always accept the received model.

        Returns:
            (True, received_dict)
        """
        return True, received_dict
