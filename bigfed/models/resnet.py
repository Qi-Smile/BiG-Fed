"""ResNet-18 model for CIFAR-10."""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18(nn.Module):
    """
    ResNet-18 architecture adapted for CIFAR-10.

    Modified from torchvision's ResNet-18:
        - Changed first conv layer to accept 32x32 images (instead of 224x224)
        - Removed max pooling after first conv
        - Modified final FC layer for num_classes
    """

    def __init__(self, num_classes: int = 10, pretrained: bool = False):
        super(ResNet18, self).__init__()

        # Load pretrained ResNet-18 or create from scratch
        if pretrained:
            weights = ResNet18_Weights.IMAGENET1K_V1
            self.model = resnet18(weights=weights)
        else:
            self.model = resnet18(weights=None)

        # Modify first conv layer for CIFAR-10 (32x32 images, 3 channels)
        # Original: Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        # Modified: Smaller kernel and stride for 32x32 input
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)

        # Remove max pooling (not needed for small images)
        self.model.maxpool = nn.Identity()

        # Modify final FC layer for num_classes
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.model(x)


def resnet18_cifar(num_classes: int = 10, pretrained: bool = False):
    """
    Create ResNet-18 model for CIFAR-10.

    Args:
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights (not recommended for CIFAR-10)

    Returns:
        ResNet18 model
    """
    return ResNet18(num_classes=num_classes, pretrained=pretrained)
