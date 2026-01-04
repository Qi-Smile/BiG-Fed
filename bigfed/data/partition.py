"""Data partitioning utilities for Non-IID federated learning."""

import numpy as np
from typing import List
from torch.utils.data import Dataset


def dirichlet_partition(
    dataset: Dataset,
    num_clients: int,
    alpha: float,
    seed: int = 42
) -> List[List[int]]:
    """
    Partition dataset using Dirichlet distribution for Non-IID setting.

    Args:
        dataset: PyTorch dataset to partition
        num_clients: Number of clients
        alpha: Dirichlet concentration parameter (smaller = more heterogeneous)
        seed: Random seed for reproducibility

    Returns:
        List of index lists, one for each client
    """
    np.random.seed(seed)

    # Extract labels from dataset
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        labels = np.array(dataset.labels)
    else:
        # Fallback: iterate through dataset
        labels = np.array([label for _, label in dataset])

    num_classes = len(np.unique(labels))
    num_samples = len(labels)

    # Initialize client indices
    client_indices = [[] for _ in range(num_clients)]

    # For each class, distribute samples to clients according to Dirichlet distribution
    for k in range(num_classes):
        # Get indices of samples belonging to class k
        idx_k = np.where(labels == k)[0]
        np.random.shuffle(idx_k)

        # Sample proportions from Dirichlet distribution
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))

        # Balance proportions to ensure minimum samples per client
        proportions = np.array([p * (len(idx_k) < num_clients) / p.sum()
                                if len(idx_k) < num_clients
                                else p
                                for p in proportions])

        # Split indices according to proportions
        splits = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        client_idx_k = np.split(idx_k, splits)

        # Assign to clients
        for i, indices in enumerate(client_idx_k):
            client_indices[i].extend(indices.tolist())

    # Shuffle indices within each client
    for i in range(num_clients):
        np.random.shuffle(client_indices[i])

    return client_indices


def iid_partition(
    dataset: Dataset,
    num_clients: int,
    seed: int = 42
) -> List[List[int]]:
    """
    Partition dataset in IID manner (uniform random distribution).

    Args:
        dataset: PyTorch dataset to partition
        num_clients: Number of clients
        seed: Random seed for reproducibility

    Returns:
        List of index lists, one for each client
    """
    np.random.seed(seed)

    num_samples = len(dataset)
    indices = np.random.permutation(num_samples)

    # Split evenly
    samples_per_client = num_samples // num_clients
    client_indices = []

    for i in range(num_clients):
        start = i * samples_per_client
        end = start + samples_per_client if i < num_clients - 1 else num_samples
        client_indices.append(indices[start:end].tolist())

    return client_indices


def partition_data(
    dataset: Dataset,
    num_clients: int,
    partition_method: str = 'dirichlet',
    alpha: float = 0.5,
    seed: int = 42
) -> List[List[int]]:
    """
    Partition dataset according to specified method.

    Args:
        dataset: PyTorch dataset to partition
        num_clients: Number of clients
        partition_method: Partitioning method ('dirichlet' or 'iid')
        alpha: Dirichlet concentration parameter (only used for 'dirichlet')
        seed: Random seed for reproducibility

    Returns:
        List of index lists, one for each client
    """
    if partition_method == 'dirichlet':
        return dirichlet_partition(dataset, num_clients, alpha, seed)
    elif partition_method == 'iid':
        return iid_partition(dataset, num_clients, seed)
    else:
        raise ValueError(f"Unknown partition method: {partition_method}")


def get_partition_stats(dataset: Dataset, client_indices: List[List[int]]) -> dict:
    """
    Compute statistics of data partition.

    Args:
        dataset: Original dataset
        client_indices: List of index lists for each client

    Returns:
        Dictionary containing partition statistics
    """
    # Extract labels
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        labels = np.array(dataset.labels)
    else:
        labels = np.array([label for _, label in dataset])

    num_classes = len(np.unique(labels))
    num_clients = len(client_indices)

    # Compute class distribution for each client
    class_distributions = []
    samples_per_client = []

    for indices in client_indices:
        samples_per_client.append(len(indices))
        client_labels = labels[indices]

        # Count samples per class
        class_counts = np.zeros(num_classes)
        for k in range(num_classes):
            class_counts[k] = np.sum(client_labels == k)

        class_distributions.append(class_counts)

    class_distributions = np.array(class_distributions)

    stats = {
        'num_clients': num_clients,
        'num_classes': num_classes,
        'total_samples': len(labels),
        'samples_per_client': samples_per_client,
        'min_samples': min(samples_per_client),
        'max_samples': max(samples_per_client),
        'avg_samples': np.mean(samples_per_client),
        'class_distributions': class_distributions,
    }

    return stats
