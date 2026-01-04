"""FLTrust aggregator."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import List, Dict
from ..base import BaseAggregator


class FLTrustAggregator(BaseAggregator):
    """
    FLTrust aggregator.

    Server maintains a small clean root dataset.
    Each round, server trains on root dataset to get trusted update.
    Client updates are compared with trusted update via cosine similarity.
    Trust scores (ReLU of cosine similarity) are used as aggregation weights.

    Parameters:
        root_epochs: Epochs to train on root dataset (default: 5)
        learning_rate: Learning rate for root training (default: 0.01)

    Reference:
        Cao et al., "FLTrust: Byzantine-robust Federated Learning
        via Trust Bootstrapping", NDSS 2021
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.root_epochs = params.get('root_epochs', 5)
        self.learning_rate = params.get('learning_rate', 0.01)

    def aggregate(
        self,
        model_dicts: List[Dict[str, torch.Tensor]],
        **context
    ) -> Dict[str, torch.Tensor]:
        """Aggregate using FLTrust."""
        # Get root dataset and global model from context
        root_dataset = context.get('root_dataset')
        global_model_dict = context.get('global_model_dict')
        model_template = context.get('model_template')  # Need model architecture

        if root_dataset is None or global_model_dict is None:
            # Fallback to FedAvg if context not provided
            return self._fedavg_fallback(model_dicts)

        # Train on root dataset to get trusted update
        if model_template is not None:
            server_update_dict = self._train_on_root(
                global_model_dict,
                root_dataset,
                model_template
            )
        else:
            # Without model template, use average client update as trusted direction
            server_update_dict = self._compute_average_update(
                model_dicts,
                global_model_dict
            )

        # Compute client updates (delta from global model)
        client_updates = []
        for model_dict in model_dicts:
            update = {k: model_dict[k] - global_model_dict[k]
                     for k in model_dict.keys()}
            client_updates.append(update)

        # Flatten updates for cosine similarity computation
        server_update_flat = self._flatten_model(server_update_dict)
        client_updates_flat = [self._flatten_model(u) for u in client_updates]

        # Compute trust scores (ReLU of cosine similarity)
        trust_scores = []
        for client_update_flat in client_updates_flat:
            cos_sim = torch.nn.functional.cosine_similarity(
                server_update_flat.unsqueeze(0),
                client_update_flat.unsqueeze(0)
            ).item()
            trust_scores.append(max(0, cos_sim))  # ReLU

        # Normalize trust scores
        total_trust = sum(trust_scores)
        if total_trust < 1e-10:
            # All updates are untrusted, use root update as fallback
            result = {k: global_model_dict[k] + server_update_dict[k] for k in global_model_dict}
            return result

        # Normalize trust scores to weights
        weights = [ts / total_trust for ts in trust_scores]

        # Compute norm scaling factors
        # Normalize each client update to have same norm as root update
        root_norm = torch.norm(server_update_flat)
        norm_scales = []
        for client_update_flat in client_updates_flat:
            client_norm = torch.norm(client_update_flat)
            norm_scale = root_norm / (client_norm + 1e-10)
            norm_scales.append(norm_scale.item())

        # Weighted aggregation of normalized client updates
        agg_update = {}
        for key in client_updates[0].keys():
            weighted_sum = sum(
                weights[i] * norm_scales[i] * client_updates[i][key]
                for i in range(len(client_updates))
            )
            agg_update[key] = weighted_sum

        # Apply aggregated update to global model
        result = {k: global_model_dict[k] + agg_update[k] for k in global_model_dict}
        return result

    def _train_on_root(
        self,
        global_model_dict: Dict[str, torch.Tensor],
        root_dataset: DataLoader,
        model_template: nn.Module
    ) -> Dict[str, torch.Tensor]:
        """Train on root dataset and return update."""
        import copy

        # Create a copy of the model
        model = copy.deepcopy(model_template)
        model.load_state_dict(global_model_dict)
        model.train()

        # Setup optimizer
        optimizer = optim.SGD(model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()

        # Train for root_epochs
        device = next(iter(global_model_dict.values())).device
        model = model.to(device)

        for epoch in range(self.root_epochs):
            for data, target in root_dataset:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

        # Compute update (trained - global)
        trained_dict = model.state_dict()
        update_dict = {k: trained_dict[k] - global_model_dict[k]
                      for k in trained_dict.keys()}

        return update_dict

    def _compute_average_update(
        self,
        model_dicts: List[Dict[str, torch.Tensor]],
        global_model_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Compute average client update as fallback trusted direction."""
        updates = []
        for model_dict in model_dicts:
            update = {k: model_dict[k] - global_model_dict[k]
                     for k in model_dict.keys()}
            updates.append(update)

        # Average update
        avg_update = {}
        for key in updates[0].keys():
            avg_update[key] = torch.mean(
                torch.stack([u[key].float() for u in updates]),
                dim=0
            )

        return avg_update

    def _fedavg_fallback(
        self,
        model_dicts: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """Fallback to FedAvg if required context not provided."""
        result = {}
        n = len(model_dicts)
        for key in model_dicts[0].keys():
            result[key] = sum(d[key].float() for d in model_dicts) / n
        return result
