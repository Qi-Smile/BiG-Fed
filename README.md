# BiG-Fed: Multi-Server Federated Learning Framework

A PyTorch-based federated learning framework for Byzantine robustness research with multi-server architecture support.

## Features

- **Multi-Server Architecture**: Simulates multiple parameter servers with random client assignment
- **Byzantine Support**: Configurable Byzantine clients and servers
- **Non-IID Data**: Dirichlet-based data partitioning for heterogeneous data distribution
- **Extensible Design**: Easy-to-extend attack and defense mechanisms
- **Multiple Datasets**: MNIST and CIFAR-10 support
- **Flexible Configuration**: YAML-based configuration with command-line override

## Installation

1. Clone this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

### Requirements

- Python >= 3.8
- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- NumPy >= 1.24.0
- PyYAML >= 6.0
- tqdm >= 4.65.0

## Quick Start

### Basic Usage

Run a federated learning experiment with default configuration:

```bash
python main.py
```

Or specify a custom configuration file:

```bash
python main.py --config bigfed/configs/default.yaml
```

### Override Configuration

You can override configuration parameters via command line:

```bash
python main.py --fl.num_rounds=100 --data.partition.alpha=0.1 --byzantine.client.num_byzantine=10
```

## Project Structure

```
bigfed/
├── configs/          # Configuration files
│   └── default.yaml
├── data/            # Data loading and partitioning
│   ├── datasets.py
│   └── partition.py
├── models/          # Model definitions
│   ├── cnn.py       # SimpleCNN for MNIST
│   └── resnet.py    # ResNet-18 for CIFAR-10
├── core/            # Core FL components
│   ├── client.py    # Client class
│   ├── server.py    # Server class
│   └── coordinator.py  # Training coordinator
├── attacks/         # Attack implementations
│   └── base.py      # Attack base classes
├── defenses/        # Defense mechanisms
│   ├── base.py      # Defense base classes
│   ├── aggregators.py  # Aggregation methods (FedAvg, etc.)
│   └── validators.py   # Client-side validation
└── utils/           # Utilities
    ├── config.py    # Configuration management
    ├── seed.py      # Random seed management
    ├── logger.py    # Logging utilities
    └── metrics.py   # Metrics tracking
```

## Configuration

The framework uses YAML configuration files. Key configuration sections:

### Experiment Settings
```yaml
experiment:
  name: "bigfed_exp"
  seed: 42
  device: "auto"  # cuda / cpu / auto
```

### Data Configuration
```yaml
data:
  dataset: "mnist"  # mnist / cifar10
  num_clients: 50
  partition:
    method: "dirichlet"  # dirichlet / iid
    alpha: 0.5          # Smaller = more heterogeneous
```

### Federated Learning
```yaml
fl:
  num_servers: 5
  num_rounds: 50
  local_epochs: 5
  batch_size: 64
  learning_rate: 0.01
```

### Byzantine Configuration
```yaml
byzantine:
  client:
    num_byzantine: 0
    attack_type: "none"
  server:
    num_byzantine: 0
    attack_type: "none"
```

## Extending the Framework

### Adding New Attacks

1. Create a new class inheriting from `ClientAttack` or `ServerAttack` in `bigfed/attacks/`:

```python
from bigfed.attacks.base import ClientAttack

class MyAttack(ClientAttack):
    def attack(self, local_model, **context):
        # Implement your attack logic
        return modified_model
```

2. Register in the attack factory (future implementation)

### Adding New Aggregators

1. Create a new class inheriting from `BaseAggregator` in `bigfed/defenses/aggregators.py`:

```python
from bigfed.defenses.base import BaseAggregator

class MyAggregator(BaseAggregator):
    def aggregate(self, models, **context):
        # Implement your aggregation logic
        return aggregated_model
```

2. Add to the `get_aggregator()` factory function

### Adding New Validators

1. Create a new class inheriting from `BaseValidator` in `bigfed/defenses/validators.py`:

```python
from bigfed.defenses.base import BaseValidator

class MyValidator(BaseValidator):
    def validate(self, received_model, local_model, round_num, total_rounds, **context):
        # Implement your validation logic
        return (accept, final_model)
```

2. Add to the `get_validator()` factory function

## Output

Results are saved to the directory specified in `logging.save_dir`:

- **Log file**: `{experiment_name}_{timestamp}.log`
- **Metrics (JSON)**: `{experiment_name}_{timestamp}_metrics.json`
- **Metrics (CSV)**: `{experiment_name}_{timestamp}_metrics.csv`

## Example Experiments

### MNIST Baseline (No Byzantine)
```bash
python main.py --data.dataset=mnist --model.name=cnn --fl.num_rounds=50
```

### CIFAR-10 with Byzantine Clients
```bash
python main.py \
  --data.dataset=cifar10 \
  --model.name=resnet18 \
  --fl.num_rounds=100 \
  --byzantine.client.num_byzantine=10 \
  --byzantine.client.attack_type=sign_flip
```

### Non-IID with High Heterogeneity
```bash
python main.py \
  --data.partition.alpha=0.1 \
  --fl.num_rounds=100
```

## Citation

If you use this framework in your research, please cite:

```
[Your paper citation here]
```

## License

[Your license here]

## Contact

[Your contact information here]
