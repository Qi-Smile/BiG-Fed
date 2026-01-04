"""Federated learning training coordinator."""

import time
from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.datasets import load_dataset, SubsetDataset
from ..data.partition import partition_data
from ..models import get_model
from ..defenses.aggregators import get_aggregator
from ..defenses.validators import get_validator
from .client import Client
from .server import Server


class Coordinator:
    """
    Training coordinator for multi-server federated learning.

    Manages the entire FL training process including:
    - Client and server initialization
    - Data partitioning
    - Byzantine configuration
    - Training orchestration
    """

    def __init__(self, config: dict, device: torch.device, experiment_logger):
        """
        Initialize coordinator.

        Args:
            config: Configuration dictionary
            device: PyTorch device (CPU/CUDA)
            experiment_logger: ExperimentLogger instance for tracking
        """
        self.config = config
        self.device = device
        self.exp_logger = experiment_logger

        # To be initialized in setup()
        self.clients = []
        self.servers = []
        self.global_model = None

        # Byzantine indices
        self.byzantine_client_ids = []
        self.byzantine_server_ids = []

    def setup(self) -> None:
        """
        Initialize all components:
        - Load data and partition to clients
        - Create model
        - Create clients and servers
        - Mark Byzantine clients/servers
        - Set up aggregators and validators
        """
        self.exp_logger.info("=" * 60)
        self.exp_logger.info("Setting up federated learning environment")
        self.exp_logger.info("=" * 60)

        # Load datasets
        self.exp_logger.info(f"Loading dataset: {self.config.data.dataset}")
        train_dataset, test_dataset = load_dataset(
            self.config.data.dataset,
            self.config.data.data_dir
        )

        # Partition data to clients
        self.exp_logger.info(f"Partitioning data using {self.config.data.partition.method} method")
        client_indices = partition_data(
            train_dataset,
            self.config.data.num_clients,
            self.config.data.partition.method,
            self.config.data.partition.alpha,
            self.config.experiment.seed
        )

        # Create global model
        self.exp_logger.info(f"Creating model: {self.config.model.name}")
        self.global_model = get_model(
            self.config.model.name,
            self.config.model.num_classes
        ).to(self.device)

        # Create clients
        self.exp_logger.info(f"Creating {self.config.data.num_clients} clients")
        for client_id in range(self.config.data.num_clients):
            # Create dataloaders for this client
            train_loader = DataLoader(
                SubsetDataset(train_dataset, client_indices[client_id]),
                batch_size=self.config.fl.batch_size,
                shuffle=True
            )
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.config.fl.batch_size,
                shuffle=False
            )

            client = Client(
                client_id=client_id,
                train_loader=train_loader,
                test_loader=test_loader,
                model_template=self.global_model,
                config=self.config,
                device=self.device,
                is_byzantine=False  # Will be set later
            )
            self.clients.append(client)

        # Create servers
        self.exp_logger.info(f"Creating {self.config.fl.num_servers} servers")
        for server_id in range(self.config.fl.num_servers):
            server = Server(
                server_id=server_id,
                model_template=self.global_model,
                config=self.config,
                is_byzantine=False  # Will be set later
            )
            self.servers.append(server)

        # Mark Byzantine clients
        num_byzantine_clients = self.config.byzantine.client.num_byzantine
        if num_byzantine_clients > 0:
            self.exp_logger.info(f"Marking {num_byzantine_clients} Byzantine clients")
            self.byzantine_client_ids = np.random.choice(
                self.config.data.num_clients,
                num_byzantine_clients,
                replace=False
            ).tolist()
            for client_id in self.byzantine_client_ids:
                self.clients[client_id].is_byzantine = True
                self.exp_logger.info(f"  Client {client_id} is Byzantine")

        # Mark Byzantine servers
        num_byzantine_servers = self.config.byzantine.server.num_byzantine
        if num_byzantine_servers > 0:
            self.exp_logger.info(f"Marking {num_byzantine_servers} Byzantine servers")
            self.byzantine_server_ids = np.random.choice(
                self.config.fl.num_servers,
                num_byzantine_servers,
                replace=False
            ).tolist()
            for server_id in self.byzantine_server_ids:
                self.servers[server_id].is_byzantine = True
                self.exp_logger.info(f"  Server {server_id} is Byzantine")

        # Set aggregators for all servers
        self.exp_logger.info(f"Setting aggregator: {self.config.defense.aggregator.name}")
        aggregator_params = self.config.defense.aggregator.params

        # Compute defense-specific parameters
        m_c = self.config.byzantine.client.num_byzantine  # Byzantine client count
        P = self.config.fl.num_servers  # Number of servers

        for server in self.servers:
            # Compute parameters based on aggregator type
            if self.config.defense.aggregator.name == 'krum':
                # Krum: f = ceil(m_c / P)
                krum_f = int(np.ceil(m_c / P))
                params = {'f': krum_f, **aggregator_params}
            elif self.config.defense.aggregator.name == 'trimmed_mean':
                # Trimmed Mean: trim_num = m_c
                params = {'trim_num': m_c, **aggregator_params}
            else:
                params = aggregator_params

            aggregator = get_aggregator(
                self.config.defense.aggregator.name,
                **params
            )
            server.set_aggregator(aggregator)

        # Set validators for honest clients
        self.exp_logger.info(f"Setting validator: {self.config.defense.validator.name}")
        validator_params = self.config.defense.validator.params

        # Fed-MS requires FedAvg on server side
        if self.config.defense.validator.name == 'fedms':
            if self.config.defense.aggregator.name != 'fedavg':
                self.exp_logger.warning(
                    f"Fed-MS validator requires FedAvg aggregator on server side. "
                    f"Current aggregator: {self.config.defense.aggregator.name}. "
                    f"Results may not match Fed-MS paper expectations."
                )

        # Compute Fed-MS parameter
        m_p = self.config.byzantine.server.num_byzantine  # Byzantine server count

        for client in self.clients:
            if not client.is_byzantine:
                # Compute parameters based on validator type
                if self.config.defense.validator.name == 'fedms':
                    # Fed-MS: trim_num = m_p
                    params = {'trim_num': m_p, **validator_params}
                else:
                    params = validator_params

                validator = get_validator(
                    self.config.defense.validator.name,
                    **params
                )
                client.set_validator(validator)

        self.exp_logger.info("Setup completed successfully")
        self.exp_logger.info("=" * 60)

        # Log configuration with Byzantine IDs
        self.exp_logger.log_config(self.byzantine_client_ids, self.byzantine_server_ids)

        # Create root dataset for FLTrust if needed
        if self.config.defense.aggregator.name == 'fltrust':
            self.root_dataset = self._create_root_dataset()
            self.exp_logger.info(f"FLTrust: Created root dataset with "
                               f"{len(self.root_dataset.dataset)} samples")

    def _create_root_dataset(self):
        """Create root dataset for FLTrust (random sample from training set)."""
        root_size = self.config.defense.aggregator.params.get('root_size', 500)

        # Load full training dataset
        train_dataset, _ = load_dataset(
            self.config.data.dataset,
            self.config.data.data_dir
        )

        # Random sample
        indices = np.random.choice(len(train_dataset), root_size, replace=False)
        root_dataset = SubsetDataset(train_dataset, indices)

        return DataLoader(
            root_dataset,
            batch_size=self.config.fl.batch_size,
            shuffle=True
        )

    def assign_clients_to_servers(self) -> Dict[int, List[int]]:
        """
        Randomly and uniformly assign K clients to P servers.

        Each round, clients are randomly shuffled and uniformly partitioned
        into P groups, ensuring each server receives exactly K/P clients.

        This reduces variance compared to independent random selection.

        Returns:
            Dictionary mapping server_id to list of client_ids
            Each server gets exactly K/P clients (assuming K is divisible by P)
        """
        num_clients = self.config.data.num_clients  # K
        num_servers = self.config.fl.num_servers     # P
        clients_per_server = num_clients // num_servers  # K/P

        # Randomly shuffle all client IDs
        all_client_ids = list(range(num_clients))
        np.random.shuffle(all_client_ids)

        # Uniformly partition into P groups
        assignments = {}
        for server_id in range(num_servers):
            start_idx = server_id * clients_per_server
            end_idx = start_idx + clients_per_server
            assignments[server_id] = all_client_ids[start_idx:end_idx]

        # Handle remainder if K is not divisible by P
        remainder = num_clients % num_servers
        if remainder > 0:
            # Distribute remaining clients to first 'remainder' servers
            base_idx = num_servers * clients_per_server
            for i in range(remainder):
                assignments[i].append(all_client_ids[base_idx + i])

        return assignments

    def run_round(self, round_num: int) -> dict:
        """
        Execute one round of federated learning.

        Args:
            round_num: Current round number

        Returns:
            Dictionary of round metrics
        """
        round_start_time = time.time()

        # Step 1: Randomly assign clients to servers
        assignments = self.assign_clients_to_servers()

        # Log round start and server assignments
        self.exp_logger.log_round_start(round_num, assignments)

        # Step 2: Clients perform local training
        self.exp_logger.info(f"Round {round_num}: Clients performing local training")
        for server_id, client_ids in assignments.items():
            # Get global model from this server
            global_model = self.servers[server_id].get_model()

            # Clients train locally
            for client_id in client_ids:
                client = self.clients[client_id]
                client.local_train(global_model)

        # Step 3: Clients upload models to their assigned servers
        self.exp_logger.info(f"Round {round_num}: Clients uploading models to servers")
        for server_id, client_ids in assignments.items():
            if len(client_ids) == 0:
                # Skip servers with no clients this round
                continue

            server = self.servers[server_id]

            # Collect state_dicts from assigned clients
            client_dicts = []
            for client_id in client_ids:
                client = self.clients[client_id]
                uploaded_dict = client.upload()
                client_dicts.append(uploaded_dict)

            # Server receives state_dicts
            server.receive_from_clients(client_dicts)

        # Step 4: Servers aggregate models
        self.exp_logger.info(f"Round {round_num}: Servers aggregating models")
        for server_id, client_ids in assignments.items():
            if len(client_ids) == 0:
                # Skip servers with no clients this round
                continue

            server = self.servers[server_id]

            # Prepare context for aggregation (e.g., FLTrust)
            if self.config.defense.aggregator.name == 'fltrust':
                context = {
                    'root_dataset': getattr(self, 'root_dataset', None),
                    'global_model_dict': server.model.state_dict(),
                    'model_template': self.global_model
                }
                server.aggregate(**context)
            else:
                server.aggregate()

        # Step 5: Servers broadcast to their assigned clients
        self.exp_logger.info(f"Round {round_num}: Servers broadcasting models to clients")

        # For Fed-MS, collect all server models
        if self.config.defense.validator.name == 'fedms':
            all_server_dicts = [s.broadcast() for s in self.servers]
        else:
            all_server_dicts = None

        for server_id, client_ids in assignments.items():
            if len(client_ids) == 0:
                # Skip servers with no clients this round
                continue

            server = self.servers[server_id]
            broadcast_dict = server.broadcast()

            # Clients receive and validate
            for client_id in client_ids:
                client = self.clients[client_id]
                client.receive(broadcast_dict)

                # Pass context with all server models if using Fed-MS
                context = {}
                if all_server_dicts:
                    context['all_server_dicts'] = all_server_dicts

                client.validate(round_num, self.config.fl.num_rounds, **context)

        # Step 6: Clear server state
        for server in self.servers:
            server.clear_client_models()

        # Step 7: Evaluate
        round_time = time.time() - round_start_time
        metrics = self.evaluate_global()
        metrics['round_time'] = round_time

        # Log round end
        self.exp_logger.log_round_end(round_num, metrics)

        return metrics

    def evaluate_global(self) -> dict:
        """
        Evaluate all honest clients on their test sets.

        Returns:
            Dictionary of evaluation metrics
        """
        total_loss = 0.0
        total_acc = 0.0
        num_honest = 0

        for client in self.clients:
            if not client.is_byzantine:
                loss, acc = client.evaluate()
                total_loss += loss
                total_acc += acc
                num_honest += 1

        avg_loss = total_loss / num_honest if num_honest > 0 else 0.0
        avg_acc = total_acc / num_honest if num_honest > 0 else 0.0

        return {
            'avg_test_loss': avg_loss,
            'avg_test_acc': avg_acc,
            'num_honest_clients': num_honest
        }

    def run(self) -> dict:
        """
        Run complete federated learning training.

        Returns:
            Dictionary of final metrics
        """
        # Log experiment start
        self.exp_logger.log_experiment_start()

        all_metrics = []

        for round_num in range(1, self.config.fl.num_rounds + 1):
            # Run one round
            metrics = self.run_round(round_num)
            metrics['round'] = round_num
            all_metrics.append(metrics)

        # Final evaluation
        final_metrics = self.evaluate_global()

        # Finalize and save all results
        self.exp_logger.finalize(final_metrics)

        return {
            'all_metrics': all_metrics,
            'final_metrics': final_metrics
        }
