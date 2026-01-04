"""Base classes for defense mechanisms."""

from abc import ABC, abstractmethod
from typing import List, Tuple, Dict
import torch


class BaseAggregator(ABC):
    """
    Abstract base class for server-side aggregation methods.

    Aggregators combine multiple client models into a single global model.
    Works directly with model state_dicts for efficiency.
    """

    def __init__(self, **params):
        """
        Initialize aggregator with parameters.

        Args:
            **params: Aggregator-specific parameters
        """
        self.params = params

    @abstractmethod
    def aggregate(
        self,
        model_dicts: List[Dict[str, torch.Tensor]],
        **context
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client models into a single global model.

        Args:
            model_dicts: List of client model state_dicts
            **context: Additional context information (e.g., client weights)

        Returns:
            Aggregated model state_dict
        """
        pass

    @staticmethod
    def _flatten_model(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Flatten model state_dict into a single 1D vector.

        Args:
            state_dict: Model state_dict

        Returns:
            Flattened 1D tensor containing all parameters
        """
        return torch.cat([param.flatten() for param in state_dict.values()])

    @staticmethod
    def _unflatten_model(
        flattened: torch.Tensor,
        template_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Unflatten 1D vector back into model state_dict.

        Args:
            flattened: Flattened 1D tensor
            template_dict: Template state_dict with correct shapes

        Returns:
            Reconstructed state_dict
        """
        result = {}
        offset = 0
        for key, param in template_dict.items():
            numel = param.numel()
            result[key] = flattened[offset:offset + numel].reshape(param.shape)
            offset += numel
        return result


class BaseValidator(ABC):
    """
    Abstract base class for client-side model validation.

    Validators decide whether to accept a model received from the server.
    Works directly with model state_dicts for efficiency.
    """

    def __init__(self, **params):
        """
        Initialize validator with parameters.

        Args:
            **params: Validator-specific parameters
        """
        self.params = params

    @abstractmethod
    def validate(
        self,
        received_dict: Dict[str, torch.Tensor],
        local_dict: Dict[str, torch.Tensor],
        round_num: int,
        total_rounds: int,
        **context
    ) -> Tuple[bool, Dict[str, torch.Tensor]]:
        """
        Validate received model from server.

        Args:
            received_dict: Model state_dict received from server
            local_dict: Client's local trained model state_dict
            round_num: Current training round
            total_rounds: Total number of training rounds
            **context: Additional context information

        Returns:
            Tuple of (accept: bool, final_dict: Dict[str, torch.Tensor])
                - accept: Whether to accept the received model
                - final_dict: Model state_dict to use (received or local)
        """
        pass

    @staticmethod
    def _flatten_model(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Flatten model state_dict into a single 1D vector.

        Args:
            state_dict: Model state_dict

        Returns:
            Flattened 1D tensor containing all parameters
        """
        return torch.cat([param.flatten() for param in state_dict.values()])

    @staticmethod
    def _unflatten_model(
        flattened: torch.Tensor,
        template_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Unflatten 1D vector back into model state_dict.

        Args:
            flattened: Flattened 1D tensor
            template_dict: Template state_dict with correct shapes

        Returns:
            Reconstructed state_dict
        """
        result = {}
        offset = 0
        for key, param in template_dict.items():
            numel = param.numel()
            result[key] = flattened[offset:offset + numel].reshape(param.shape)
            offset += numel
        return result
