"""Experiment logger for federated learning with comprehensive metrics tracking."""

import os
import csv
import json
import yaml
import logging
import sys
import platform
import time
from datetime import datetime
from typing import Dict, List, Any
import torch


class ExperimentLogger:
    """
    Comprehensive experiment logger for federated learning.

    Manages:
    - Automatic directory structure creation
    - Configuration saving (with runtime info)
    - Multi-level metrics tracking (round/client/server)
    - Formatted logging output
    - Results saving in multiple formats
    """

    def __init__(self, config: Dict, base_dir: str = "results"):
        """
        Initialize experiment logger.

        Args:
            config: Complete experiment configuration
            base_dir: Base directory for all results
        """
        self.config = config
        self.base_dir = base_dir
        self.start_time = time.time()
        self.start_timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # Create experiment directory
        self.exp_dir = self._create_exp_directory()

        # Setup Python logger
        self.logger = self._setup_logger()

        # Metrics storage
        self.round_metrics = []
        self.client_metrics = []
        self.server_assignments = []

        # Byzantine IDs (to be set later)
        self.byzantine_client_ids = []
        self.byzantine_server_ids = []

    def _create_exp_directory(self) -> str:
        """
        Create experiment directory with standard structure.

        Directory naming: {base_dir}/{dataset}_{aggregator}_{attack}/{timestamp}_{exp_name}/

        Returns:
            Path to experiment directory
        """
        # Build directory name components
        dataset = self.config.data.dataset
        aggregator = self.config.defense.aggregator.name
        client_attack = self.config.byzantine.client.attack_type
        server_attack = self.config.byzantine.server.attack_type
        exp_name = self.config.experiment.name

        # Construct path
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        attack_str = f"{client_attack}_{server_attack}" if client_attack != "none" or server_attack != "none" else "none"
        group_dir = f"{dataset}_{aggregator}_{attack_str}"
        exp_dir_name = f"{timestamp}_{exp_name}"

        exp_dir = os.path.join(self.base_dir, group_dir, exp_dir_name)

        # Create subdirectories
        os.makedirs(os.path.join(exp_dir, 'logs'), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, 'metrics'), exist_ok=True)

        return exp_dir

    def _setup_logger(self) -> logging.Logger:
        """
        Setup Python logger with console and file handlers.

        Returns:
            Configured logger instance
        """
        logger = logging.getLogger('bigfed')
        logger.setLevel(logging.INFO)
        logger.handlers = []

        # Formatter
        formatter = logging.Formatter(
            fmt='%(asctime)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler
        log_file = os.path.join(self.exp_dir, 'logs', 'train.log')
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        return logger

    def log_config(self, byzantine_client_ids: List[int], byzantine_server_ids: List[int]):
        """
        Save complete configuration with runtime information.

        Args:
            byzantine_client_ids: List of Byzantine client IDs
            byzantine_server_ids: List of Byzantine server IDs
        """
        self.byzantine_client_ids = byzantine_client_ids
        self.byzantine_server_ids = byzantine_server_ids

        # Build complete config with runtime info
        full_config = dict(self.config)

        # Add runtime information
        full_config['runtime'] = {
            'timestamp': self.start_timestamp,
            'hostname': platform.node(),
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'pytorch_version': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        }

        # Add actual Byzantine IDs
        full_config['byzantine_ids'] = {
            'clients': byzantine_client_ids,
            'servers': byzantine_server_ids
        }

        # Save to file
        config_path = os.path.join(self.exp_dir, 'config.yaml')
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(full_config, f, default_flow_style=False, allow_unicode=True)

        self.logger.info(f"Configuration saved to: {config_path}")

    def log_experiment_start(self):
        """Log experiment start information."""
        self.logger.info("=" * 80)
        self.logger.info(f"Experiment: {self.config.experiment.name}")
        self.logger.info("=" * 80)
        self.logger.info("")
        self.logger.info("=== Configuration ===")
        self.logger.info(f"Dataset: {self.config.data.dataset} | Model: {self.config.model.name}")
        self.logger.info(f"Clients: {self.config.data.num_clients} | Servers: {self.config.fl.num_servers}")

        if len(self.byzantine_client_ids) > 0:
            self.logger.info(f"Byzantine Clients: {len(self.byzantine_client_ids)} {self.byzantine_client_ids}")
        else:
            self.logger.info("Byzantine Clients: 0")

        if len(self.byzantine_server_ids) > 0:
            self.logger.info(f"Byzantine Servers: {len(self.byzantine_server_ids)} {self.byzantine_server_ids}")
        else:
            self.logger.info("Byzantine Servers: 0")

        self.logger.info(f"Client Attack: {self.config.byzantine.client.attack_type} | "
                        f"Server Attack: {self.config.byzantine.server.attack_type}")
        self.logger.info(f"Defense: {self.config.defense.aggregator.name} + "
                        f"{self.config.defense.validator.name}")
        self.logger.info(f"Non-IID: {self.config.data.partition.method}"
                        f"(α={self.config.data.partition.alpha})")
        self.logger.info(f"Rounds: {self.config.fl.num_rounds} | "
                        f"Local Epochs: {self.config.fl.local_epochs} | "
                        f"LR: {self.config.fl.learning_rate}")
        self.logger.info(f"Device: {self.config.experiment.device}")
        self.logger.info("")
        self.logger.info("=== Training Start ===")
        self.logger.info("")

    def log_round_start(self, round_num: int, assignments: Dict[int, List[int]]):
        """
        Log round start and server assignments.

        Args:
            round_num: Current round number
            assignments: Dict mapping server_id to list of client_ids
        """
        self.logger.info(f"--- Round {round_num}/{self.config.fl.num_rounds} ---")

        # Log server assignment summary
        assignment_summary = ", ".join([
            f"S{sid}<-{len(cids)}" for sid, cids in sorted(assignments.items())
        ])
        self.logger.info(f"Server Assignment: {assignment_summary}")

        # Log detailed assignment for each server
        for server_id in sorted(assignments.keys()):
            client_ids = assignments[server_id]
            if len(client_ids) == 0:
                continue

            is_byzantine_server = server_id in self.byzantine_server_ids
            server_type = "BYZANTINE" if is_byzantine_server else "honest"

            num_byzantine_clients = sum(1 for cid in client_ids if cid in self.byzantine_client_ids)
            num_honest_clients = len(client_ids) - num_byzantine_clients

            self.logger.info(f"  S{server_id}({server_type}): "
                           f"{num_byzantine_clients} byzantine, {num_honest_clients} honest")

        # Store assignment for later saving
        for server_id, client_ids in assignments.items():
            num_byzantine_clients = sum(1 for cid in client_ids if cid in self.byzantine_client_ids)
            num_honest_clients = len(client_ids) - num_byzantine_clients

            self.server_assignments.append({
                'round': round_num,
                'server_id': server_id,
                'is_byzantine': server_id in self.byzantine_server_ids,
                'num_clients': len(client_ids),
                'num_byzantine_clients': num_byzantine_clients,
                'num_honest_clients': num_honest_clients,
                'client_ids': str(client_ids)
            })

    def log_round_end(self, round_num: int, metrics: Dict[str, Any]):
        """
        Log round end metrics.

        Args:
            round_num: Current round number
            metrics: Dictionary of round metrics
        """
        self.logger.info(f"Evaluation: Avg Acc={metrics['avg_test_acc']:.2f}%, "
                        f"Loss={metrics['avg_test_loss']:.4f}")

        # Calculate elapsed time and ETA
        elapsed = time.time() - self.start_time
        avg_time_per_round = elapsed / round_num
        eta = avg_time_per_round * (self.config.fl.num_rounds - round_num)

        self.logger.info(f"Round Time: {metrics['round_time']:.2f}s | "
                        f"Elapsed: {self._format_time(elapsed)} | "
                        f"ETA: {self._format_time(eta)}")
        self.logger.info("")

        # Store round metrics
        round_data = {
            'round': round_num,
            'avg_accuracy': metrics['avg_test_acc'],
            'avg_loss': metrics['avg_test_loss'],
            'round_time': metrics['round_time'],
            'elapsed_time': elapsed
        }
        self.round_metrics.append(round_data)

    def log_client_metrics(self, round_num: int, client_id: int, server_id: int,
                          accepted: bool, accuracy: float, loss: float):
        """
        Log metrics for a single client in a round.

        Args:
            round_num: Current round number
            client_id: Client ID
            server_id: Server ID client connected to
            accepted: Whether client accepted the model
            accuracy: Test accuracy
            loss: Test loss
        """
        client_data = {
            'round': round_num,
            'client_id': client_id,
            'is_byzantine': client_id in self.byzantine_client_ids,
            'connected_server': server_id,
            'is_server_byzantine': server_id in self.byzantine_server_ids,
            'accuracy': accuracy,
            'loss': loss,
            'accepted': accepted
        }
        self.client_metrics.append(client_data)

    def _format_time(self, seconds: float) -> str:
        """Format seconds to readable time string."""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            mins = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{mins}m {secs}s"
        else:
            hours = int(seconds // 3600)
            mins = int((seconds % 3600) // 60)
            return f"{hours}h {mins}m"

    def finalize(self, final_metrics: Dict[str, Any]):
        """
        Save all metrics and finalize experiment.

        Args:
            final_metrics: Final experiment results
        """
        # Save round metrics CSV
        self._save_round_metrics()

        # Save client metrics CSV
        self._save_client_metrics()

        # Save server assignments CSV
        self._save_server_assignments()

        # Save final results JSON
        self._save_final_results(final_metrics)

        # Log completion
        total_time = time.time() - self.start_time
        self.logger.info("=" * 80)
        self.logger.info("=== Training Complete ===")
        self.logger.info("=" * 80)
        self.logger.info("")
        self.logger.info("Final Results:")
        self.logger.info(f"  Average Accuracy: {final_metrics['avg_test_acc']:.2f}%")
        self.logger.info(f"  Average Loss: {final_metrics['avg_test_loss']:.4f}")
        self.logger.info(f"  Total Time: {self._format_time(total_time)}")
        self.logger.info("")
        self.logger.info(f"Results saved to: {self.exp_dir}")
        self.logger.info("=" * 80)

    def _save_round_metrics(self):
        """Save round-level metrics to CSV."""
        if not self.round_metrics:
            return

        csv_path = os.path.join(self.exp_dir, 'metrics', 'round_metrics.csv')
        fieldnames = list(self.round_metrics[0].keys())

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.round_metrics)

    def _save_client_metrics(self):
        """Save client-level metrics to CSV."""
        if not self.client_metrics:
            return

        csv_path = os.path.join(self.exp_dir, 'metrics', 'client_metrics.csv')
        fieldnames = list(self.client_metrics[0].keys())

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.client_metrics)

    def _save_server_assignments(self):
        """Save server assignment records to CSV."""
        if not self.server_assignments:
            return

        csv_path = os.path.join(self.exp_dir, 'metrics', 'server_assignments.csv')
        fieldnames = list(self.server_assignments[0].keys())

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.server_assignments)

    def _save_final_results(self, final_metrics: Dict[str, Any]):
        """Save final experiment results to JSON."""
        total_time = time.time() - self.start_time
        end_timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        results = {
            'experiment_info': {
                'name': self.config.experiment.name,
                'timestamp_start': self.start_timestamp,
                'timestamp_end': end_timestamp,
                'total_time_seconds': total_time,
                'total_rounds': self.config.fl.num_rounds,
                'device': self.config.experiment.device
            },
            'config_summary': {
                'dataset': self.config.data.dataset,
                'model': self.config.model.name,
                'num_clients': self.config.data.num_clients,
                'num_servers': self.config.fl.num_servers,
                'num_byzantine_clients': self.config.byzantine.client.num_byzantine,
                'num_byzantine_servers': self.config.byzantine.server.num_byzantine,
                'client_attack': self.config.byzantine.client.attack_type,
                'server_attack': self.config.byzantine.server.attack_type,
                'defense_aggregator': self.config.defense.aggregator.name,
                'defense_validator': self.config.defense.validator.name,
                'non_iid_alpha': self.config.data.partition.alpha,
                'local_epochs': self.config.fl.local_epochs,
                'learning_rate': self.config.fl.learning_rate
            },
            'final_results': final_metrics,
            'round_history': self.round_metrics
        }

        json_path = os.path.join(self.exp_dir, 'final_results.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)

    def info(self, msg: str):
        """Log info message."""
        self.logger.info(msg)

    def warning(self, msg: str):
        """Log warning message."""
        self.logger.warning(msg)

    def error(self, msg: str):
        """Log error message."""
        self.logger.error(msg)

    def get_exp_dir(self) -> str:
        """Get experiment directory path."""
        return self.exp_dir
