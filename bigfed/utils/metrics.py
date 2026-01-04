"""Metrics tracking and saving utilities."""

import json
import csv
import os
from typing import List, Dict
from datetime import datetime


class MetricsTracker:
    """
    Track and save experiment metrics.

    Supports saving metrics to JSON and CSV formats.
    """

    def __init__(self, save_dir: str, experiment_name: str = 'bigfed_exp'):
        """
        Initialize metrics tracker.

        Args:
            save_dir: Directory to save metrics
            experiment_name: Name of experiment
        """
        self.save_dir = save_dir
        self.experiment_name = experiment_name
        self.metrics_history = []

        # Create save directory
        os.makedirs(save_dir, exist_ok=True)

        # Generate timestamp for filenames
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    def log_round(self, round_metrics: dict) -> None:
        """
        Log metrics for a single round.

        Args:
            round_metrics: Dictionary containing round metrics
        """
        self.metrics_history.append(round_metrics)

    def log_multiple_rounds(self, metrics_list: List[dict]) -> None:
        """
        Log metrics for multiple rounds.

        Args:
            metrics_list: List of round metrics dictionaries
        """
        self.metrics_history.extend(metrics_list)

    def get_summary(self) -> dict:
        """
        Get summary statistics of the experiment.

        Returns:
            Dictionary containing summary statistics
        """
        if not self.metrics_history:
            return {}

        # Extract key metrics
        test_accs = [m['avg_test_acc'] for m in self.metrics_history]
        test_losses = [m['avg_test_loss'] for m in self.metrics_history]
        round_times = [m['round_time'] for m in self.metrics_history]

        summary = {
            'num_rounds': len(self.metrics_history),
            'final_test_acc': test_accs[-1],
            'final_test_loss': test_losses[-1],
            'best_test_acc': max(test_accs),
            'best_test_acc_round': test_accs.index(max(test_accs)) + 1,
            'avg_round_time': sum(round_times) / len(round_times),
            'total_time': sum(round_times)
        }

        return summary

    def save_json(self) -> str:
        """
        Save metrics to JSON file.

        Returns:
            Path to saved JSON file
        """
        filename = f"{self.experiment_name}_{self.timestamp}_metrics.json"
        filepath = os.path.join(self.save_dir, filename)

        data = {
            'experiment_name': self.experiment_name,
            'timestamp': self.timestamp,
            'summary': self.get_summary(),
            'metrics_history': self.metrics_history
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)

        return filepath

    def save_csv(self) -> str:
        """
        Save metrics history to CSV file.

        Returns:
            Path to saved CSV file
        """
        filename = f"{self.experiment_name}_{self.timestamp}_metrics.csv"
        filepath = os.path.join(self.save_dir, filename)

        if not self.metrics_history:
            return filepath

        # Get all field names from first entry
        fieldnames = list(self.metrics_history[0].keys())

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.metrics_history)

        return filepath

    def save(self) -> Dict[str, str]:
        """
        Save metrics to both JSON and CSV formats.

        Returns:
            Dictionary with paths to saved files
        """
        json_path = self.save_json()
        csv_path = self.save_csv()

        return {
            'json': json_path,
            'csv': csv_path
        }

    def print_summary(self) -> None:
        """
        Print summary statistics to console.
        """
        summary = self.get_summary()

        if not summary:
            print("No metrics to summarize.")
            return

        print("\n" + "=" * 60)
        print("EXPERIMENT SUMMARY")
        print("=" * 60)
        print(f"Experiment Name:     {self.experiment_name}")
        print(f"Total Rounds:        {summary['num_rounds']}")
        print(f"Final Test Accuracy: {summary['final_test_acc']:.2f}%")
        print(f"Final Test Loss:     {summary['final_test_loss']:.4f}")
        print(f"Best Test Accuracy:  {summary['best_test_acc']:.2f}% (Round {summary['best_test_acc_round']})")
        print(f"Avg Round Time:      {summary['avg_round_time']:.2f}s")
        print(f"Total Training Time: {summary['total_time']:.2f}s")
        print("=" * 60 + "\n")
