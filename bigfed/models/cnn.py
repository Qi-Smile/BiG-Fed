"""Simple CNN model for MNIST."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    Simple CNN architecture for MNIST classification.

    Architecture:
        - Conv1: 1 -> 32 channels, 5x5 kernel
        - MaxPool: 2x2
        - Conv2: 32 -> 64 channels, 5x5 kernel
        - MaxPool: 2x2
        - FC1: 1024 -> 512
        - FC2: 512 -> num_classes
    """

    def __init__(self, num_classes: int = 10):
        super(SimpleCNN, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)

        # Fully connected layers
        # After 2 max pooling layers (2x2), 28x28 -> 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, num_classes)

        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # Conv1 + ReLU + MaxPool
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)

        # Conv2 + ReLU + MaxPool
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)

        # Flatten
        x = x.view(x.size(0), -1)

        # FC1 + ReLU + Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        # FC2 (output)
        x = self.fc2(x)

        return x
