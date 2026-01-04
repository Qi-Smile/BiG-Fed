"""Main entry point for BiG-Fed federated learning framework."""

import sys

from bigfed.utils.config import parse_args, load_config, validate_config
from bigfed.utils.seed import set_random_seed, get_device
from bigfed.utils.experiment_logger import ExperimentLogger
from bigfed.core.coordinator import Coordinator


def main():
    """
    Main function to run federated learning experiment.
    """
    # Parse command-line arguments
    args = parse_args()

    # Load configuration
    config = load_config(args.config, args.override_args)

    # Validate configuration
    try:
        validate_config(config)
    except (ValueError, AssertionError) as e:
        print(f"Configuration error: {e}")
        sys.exit(1)

    # Set random seed for reproducibility
    set_random_seed(config.experiment.seed)

    # Get device
    device = get_device(config.experiment.device)

    # Create experiment logger
    experiment_logger = ExperimentLogger(
        config=config,
        base_dir=config.logging.save_dir
    )

    # Print basic info
    print(f"Experiment: {config.experiment.name}")
    print(f"Results will be saved to: {experiment_logger.get_exp_dir()}")
    print("")

    # Create coordinator with experiment logger
    coordinator = Coordinator(config, device, experiment_logger)

    # Setup FL environment
    coordinator.setup()

    # Run training
    try:
        results = coordinator.run()

        experiment_logger.info("")
        experiment_logger.info("Experiment completed successfully!")

    except KeyboardInterrupt:
        experiment_logger.warning("")
        experiment_logger.warning("Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        experiment_logger.error(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
