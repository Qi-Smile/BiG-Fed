"""Federated learning parameter server implementation."""

import copy
from typing import List, Optional
import torch.nn as nn


class Server:
    """
    Federated learning parameter server.

    Each server aggregates models from assigned clients and broadcasts
    the aggregated model back to clients.
    """

    def __init__(
        self,
        server_id: int,
        model_template: nn.Module,
        config: dict,
        is_byzantine: bool = False
    ):
        """
        Initialize server.

        Args:
            server_id: Unique server identifier
            model_template: Template model (will be deep copied)
            config: Configuration dictionary
            is_byzantine: Whether this is a Byzantine (malicious) server
        """
        self.server_id = server_id
        self.is_byzantine = is_byzantine

        # Global model maintained by this server
        self.model = copy.deepcopy(model_template)

        # Received client model state_dicts (reset each round)
        self.client_model_dicts = []

        # Aggregator and attack
        self.aggregator = None
        self.attack = None

    def set_aggregator(self, aggregator):
        """
        Set aggregation method.

        Args:
            aggregator: Aggregator object with aggregate() method
        """
        self.aggregator = aggregator

    def set_attack(self, attack):
        """
        Set attack method for Byzantine server.

        Args:
            attack: Attack object with attack() method
        """
        self.attack = attack

    def receive_from_clients(self, client_dicts: List[dict]) -> None:
        """
        Receive models from assigned clients.

        Args:
            client_dicts: List of model state_dicts uploaded by clients
        """
        # Deep copy each dict to avoid reference issues
        self.client_model_dicts = [dict(d) for d in client_dicts]

    def aggregate(self, **context) -> dict:
        """
        Aggregate received client models.

        Args:
            **context: Additional context for aggregation (e.g., for FLTrust)

        Returns:
            Aggregated model state_dict
        """
        if not self.client_model_dicts:
            raise ValueError(f"Server {self.server_id}: No client models to aggregate")

        if self.aggregator is None:
            raise ValueError(f"Server {self.server_id}: Aggregator not set")

        # Perform aggregation
        aggregated_dict = self.aggregator.aggregate(self.client_model_dicts, **context)
        self.model.load_state_dict(aggregated_dict)

        return aggregated_dict

    def broadcast(self) -> dict:
        """
        Broadcast model to clients.

        If server is Byzantine and has an attack, the model may be modified.

        Returns:
            Model state_dict to broadcast (possibly attacked)
        """
        broadcast_dict = self.model.state_dict()

        # Apply attack if Byzantine
        if self.is_byzantine and self.attack is not None:
            broadcast_dict = self.attack.attack(
                broadcast_dict,
                client_model_dicts=self.client_model_dicts,
                server_id=self.server_id
            )

        return broadcast_dict

    def get_model(self) -> nn.Module:
        """
        Get current global model.

        Returns:
            Current global model
        """
        return self.model

    def clear_client_models(self) -> None:
        """
        Clear received client model state_dicts (called at the end of each round).
        """
        self.client_model_dicts = []
