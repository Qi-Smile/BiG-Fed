"""Model definitions for federated learning."""

from .cnn import SimpleCNN
from .resnet import ResNet18, resnet18_cifar
import torch.nn as nn


def get_model(model_name: str, num_classes: int = 10) -> nn.Module:
    """
    Factory function to create model by name.

    Args:
        model_name: Name of the model ('cnn' or 'resnet18')
        num_classes: Number of output classes

    Returns:
        PyTorch model

    Raises:
        ValueError: If model_name is not supported
    """
    if model_name == 'cnn':
        return SimpleCNN(num_classes=num_classes)
    elif model_name == 'resnet18':
        return resnet18_cifar(num_classes=num_classes, pretrained=False)
    else:
        raise ValueError(f"Unknown model: {model_name}. Supported: 'cnn', 'resnet18'")


__all__ = ['SimpleCNN', 'ResNet18', 'resnet18_cifar', 'get_model']
