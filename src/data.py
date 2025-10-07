"""Data loading and preprocessing utilities for kidney cancer classification."""

import torch
import numpy as np
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, datasets
from typing import Tuple, Optional


def get_transforms(image_size: int = 331) -> transforms.Compose:
    """Get data transforms for NASNet input.

    NASNet-Large requires 331x331 pixel images. We use minimal transformations
    to preserve medical image quality.

    Args:
        image_size: Target image size (default: 331 for NASNet-Large)

    Returns:
        Composed transforms
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor()
    ])


def create_weighted_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
    """Create a weighted sampler to handle class imbalance.

    Args:
        dataset: ImageFolder dataset

    Returns:
        WeightedRandomSampler configured for the dataset
    """
    # Get class labels from dataset
    targets = [s[1] for s in dataset.samples]
    class_counts = np.bincount(targets)

    # Compute sample weights (inverse frequency)
    class_weights = 1. / torch.tensor(class_counts, dtype=torch.float)
    sample_weights = class_weights[targets]

    # Create sampler
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    return sampler


def get_class_weights(dataset: datasets.ImageFolder, device: str = 'cuda') -> torch.Tensor:
    """Compute class weights for loss function.

    Args:
        dataset: ImageFolder dataset
        device: Device to place tensor on

    Returns:
        Class weights tensor
    """
    targets = [s[1] for s in dataset.samples]
    class_counts = np.bincount(targets)
    total_samples = sum(class_counts)

    # Compute balanced weights
    weights = torch.tensor(
        [total_samples / (len(class_counts) * c) for c in class_counts],
        dtype=torch.float32
    ).to(device)

    return weights


def create_dataloaders(
    train_dir: str,
    val_dir: str,
    test_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 331,
    use_weighted_sampler: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:
    """Create train, validation, and test dataloaders.

    Args:
        train_dir: Path to training data directory
        val_dir: Path to validation data directory
        test_dir: Path to test data directory
        batch_size: Batch size for dataloaders
        num_workers: Number of workers for data loading
        image_size: Input image size
        use_weighted_sampler: Whether to use weighted sampling for training

    Returns:
        Tuple of (train_loader, val_loader, test_loader, dataset_info)
    """
    # Get transforms
    transform = get_transforms(image_size)

    # Create datasets
    train_dataset = datasets.ImageFolder(train_dir, transform=transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=transform)

    # Create sampler for training data
    sampler = None
    shuffle = True
    if use_weighted_sampler:
        sampler = create_weighted_sampler(train_dataset)
        shuffle = False  # Mutually exclusive with sampler

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # Get dataset information
    targets = [s[1] for s in train_dataset.samples]
    class_counts = np.bincount(targets)

    dataset_info = {
        'num_classes': len(train_dataset.classes),
        'class_names': train_dataset.classes,
        'class_counts': class_counts,
        'total_train': len(train_dataset),
        'total_val': len(val_dataset),
        'total_test': len(test_dataset)
    }

    return train_loader, val_loader, test_loader, dataset_info


def load_single_image(image_path: str, transform: Optional[transforms.Compose] = None) -> torch.Tensor:
    """Load and preprocess a single image for inference.

    Args:
        image_path: Path to image file
        transform: Optional transform (if None, uses default)

    Returns:
        Preprocessed image tensor with batch dimension
    """
    from PIL import Image

    if transform is None:
        transform = get_transforms()

    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension

    return image_tensor
