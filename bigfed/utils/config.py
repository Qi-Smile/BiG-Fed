"""Configuration management utilities."""

import argparse
import os
import yaml
from typing import Any, Dict, List


class ConfigDict(dict):
    """Dictionary that supports dot notation access."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = ConfigDict(value)

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"ConfigDict has no attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        del self[key]


def load_yaml_config(config_path: str) -> ConfigDict:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file

    Returns:
        ConfigDict: Configuration dictionary with dot notation support
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    return ConfigDict(config)


def set_nested_value(config: Dict, keys: List[str], value: Any) -> None:
    """
    Set nested dictionary value using a list of keys.

    Args:
        config: Configuration dictionary
        keys: List of nested keys (e.g., ['fl', 'num_rounds'])
        value: Value to set
    """
    for key in keys[:-1]:
        if key not in config:
            config[key] = {}
        config = config[key]

    # Auto-convert value type
    final_key = keys[-1]
    if final_key in config:
        # Try to maintain original type
        original_type = type(config[final_key])
        try:
            value = original_type(value)
        except (ValueError, TypeError):
            pass  # Keep the value as-is if conversion fails

    config[final_key] = value


def override_config_from_args(config: ConfigDict, args: List[str]) -> ConfigDict:
    """
    Override configuration values from command-line arguments.

    Supports syntax like: --fl.num_rounds=100 --data.partition.alpha=0.1

    Args:
        config: Base configuration dictionary
        args: List of command-line arguments

    Returns:
        ConfigDict: Updated configuration
    """
    for arg in args:
        if arg.startswith('--') and '=' in arg:
            key_value = arg[2:].split('=', 1)
            keys = key_value[0].split('.')
            value_str = key_value[1]

            # Try to parse value as YAML (handles int, float, bool, string)
            try:
                value = yaml.safe_load(value_str)
            except yaml.YAMLError:
                value = value_str  # Keep as string if parsing fails

            set_nested_value(config, keys, value)

    return config


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='BiG-Fed: Multi-Server Federated Learning Framework'
    )

    parser.add_argument(
        '--config',
        type=str,
        default='bigfed/configs/default.yaml',
        help='Path to configuration file (default: bigfed/configs/default.yaml)'
    )

    # Parse known args to allow config overrides (--key=value)
    args, unknown = parser.parse_known_args()

    # Store unknown args for config override
    args.override_args = unknown

    return args


def load_config(config_path: str = None, override_args: List[str] = None) -> ConfigDict:
    """
    Load configuration from file and apply command-line overrides.

    Args:
        config_path: Path to YAML configuration file
        override_args: List of override arguments (e.g., ['--fl.num_rounds=100'])

    Returns:
        ConfigDict: Final configuration
    """
    if config_path is None:
        config_path = 'bigfed/configs/default.yaml'

    # Load base configuration
    config = load_yaml_config(config_path)

    # Apply command-line overrides
    if override_args:
        config = override_config_from_args(config, override_args)

    return config


def validate_config(config: ConfigDict) -> None:
    """
    Validate configuration values.

    Args:
        config: Configuration dictionary

    Raises:
        ValueError: If configuration is invalid
    """
    # Validate dataset
    if config.data.dataset not in ['mnist', 'cifar10']:
        raise ValueError(f"Invalid dataset: {config.data.dataset}. Must be 'mnist' or 'cifar10'")

    # Validate model
    if config.model.name not in ['cnn', 'resnet18']:
        raise ValueError(f"Invalid model: {config.model.name}. Must be 'cnn' or 'resnet18'")

    # Validate partition method
    if config.data.partition.method not in ['dirichlet', 'iid']:
        raise ValueError(f"Invalid partition method: {config.data.partition.method}")

    # Validate Byzantine counts
    if config.byzantine.client.num_byzantine > config.data.num_clients:
        raise ValueError("Number of Byzantine clients cannot exceed total number of clients")

    if config.byzantine.server.num_byzantine > config.fl.num_servers:
        raise ValueError("Number of Byzantine servers cannot exceed total number of servers")

    # Validate aggregator
    valid_aggregators = ['fedavg', 'krum', 'median', 'trimmed_mean', 'geometric_median']
    if config.defense.aggregator.name not in valid_aggregators:
        raise ValueError(f"Invalid aggregator: {config.defense.aggregator.name}")

    # Validate positive values
    assert config.fl.num_rounds > 0, "Number of rounds must be positive"
    assert config.fl.local_epochs > 0, "Local epochs must be positive"
    assert config.fl.batch_size > 0, "Batch size must be positive"
    assert config.fl.learning_rate > 0, "Learning rate must be positive"


if __name__ == '__main__':
    # Test configuration loading
    config = load_config()
    print("Default configuration loaded successfully:")
    print(yaml.dump(dict(config), default_flow_style=False))
