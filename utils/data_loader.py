"""
PyTorch Dataset and DataLoader utilities for EEG data.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class EEGDataset(Dataset):
    """PyTorch Dataset for EEG motor imagery data."""
    
    def __init__(self, X, y, transform=None):
        """
        Args:
            X: EEG data of shape (n_samples, n_channels, n_timepoints)
            y: Labels of shape (n_samples,)
            transform: Optional transform to apply to data
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.transform = transform
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        
        if self.transform:
            x = self.transform(x)
        
        return x, y

def get_data_loaders(batch_size=64, num_workers=4, pin_memory=True):
    """
    Create PyTorch DataLoaders for train, validation, and test sets.
    
    Args:
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # Load processed data
    X_train = np.load('data/processed/X_train.npy')
    y_train = np.load('data/processed/y_train.npy')
    X_val = np.load('data/processed/X_val.npy')
    y_val = np.load('data/processed/y_val.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_test = np.load('data/processed/y_test.npy')
    
    # Create datasets
    train_dataset = EEGDataset(X_train, y_train)
    val_dataset = EEGDataset(X_val, y_val)
    test_dataset = EEGDataset(X_test, y_test)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print(f"✅ DataLoaders created:")
    print(f"   Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"   Val:   {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"   Test:  {len(test_dataset)} samples, {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader

if __name__ == '__main__':
    # Test data loaders
    train_loader, val_loader, test_loader = get_data_loaders(batch_size=32)
    
    # Get a sample batch
    x_batch, y_batch = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"   X shape: {x_batch.shape}")
    print(f"   y shape: {y_batch.shape}")
    print(f"   y values: {y_batch[:10].numpy()}")
