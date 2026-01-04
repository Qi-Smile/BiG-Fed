"""Random seed management for reproducibility."""

import random
import numpy as np
import torch


def set_random_seed(seed: int) -> None:
    """
    Set random seed for Python, NumPy, and PyTorch to ensure reproducibility.

    Args:
        seed: Random seed value
    """
    # Python random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)

    # PyTorch CUDA (if available)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU

    # Ensure deterministic behavior in PyTorch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_name: str = 'auto') -> torch.device:
    """
    Get PyTorch device based on configuration.

    Args:
        device_name: Device name ('cuda', 'cpu', or 'auto')

    Returns:
        torch.device: PyTorch device object
    """
    if device_name == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif device_name == 'cuda':
        if not torch.cuda.is_available():
            print("Warning: CUDA not available, falling back to CPU")
            device = torch.device('cpu')
        else:
            device = torch.device('cuda')
    elif device_name == 'cpu':
        device = torch.device('cpu')
    else:
        raise ValueError(f"Invalid device name: {device_name}. Must be 'cuda', 'cpu', or 'auto'")

    return device
