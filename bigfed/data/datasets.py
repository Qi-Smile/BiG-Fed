"""Dataset loading utilities for MNIST and CIFAR-10."""

import os
from typing import Tuple
import torch
from torchvision import datasets, transforms
from torch.utils.data import Dataset


def get_transforms(dataset_name: str) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get data transforms for training and testing.

    Args:
        dataset_name: Name of dataset ('mnist' or 'cifar10')

    Returns:
        Tuple of (train_transform, test_transform)
    """
    if dataset_name == 'mnist':
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        test_transform = train_transform

    elif dataset_name == 'cifar10':
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return train_transform, test_transform


def load_dataset(dataset_name: str, data_dir: str = './data/raw') -> Tuple[Dataset, Dataset]:
    """
    Load training and test datasets.

    Args:
        dataset_name: Name of dataset ('mnist' or 'cifar10')
        data_dir: Directory to save/load data

    Returns:
        Tuple of (train_dataset, test_dataset)
    """
    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)

    # Get transforms
    train_transform, test_transform = get_transforms(dataset_name)

    # Load dataset
    if dataset_name == 'mnist':
        train_dataset = datasets.MNIST(
            root=data_dir,
            train=True,
            download=True,
            transform=train_transform
        )
        test_dataset = datasets.MNIST(
            root=data_dir,
            train=False,
            download=True,
            transform=test_transform
        )

    elif dataset_name == 'cifar10':
        train_dataset = datasets.CIFAR10(
            root=data_dir,
            train=True,
            download=True,
            transform=train_transform
        )
        test_dataset = datasets.CIFAR10(
            root=data_dir,
            train=False,
            download=True,
            transform=test_transform
        )

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return train_dataset, test_dataset


class SubsetDataset(Dataset):
    """
    Subset of a dataset at specified indices.

    Args:
        dataset: The whole dataset
        indices: Indices in the whole set selected for subset
    """

    def __init__(self, dataset: Dataset, indices: list):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]
