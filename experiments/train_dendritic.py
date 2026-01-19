"""
Training script for dendritic EEGNet model.
Trains the enhanced model with dendritic optimization.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm
import time
import json
import wandb

from models.dendritic_eegnet import create_dendritic_model
from utils.data_loader import get_data_loaders
from config import (
    DENDRITIC_MODEL_CONFIG,
    DENDRITIC_TRAINING_CONFIG,
    SYSTEM_CONFIG,
    PATHS,
    set_seed
)

# Import the improved trainer from baseline (has class weighting)
import sys
sys.path.insert(0, os.path.dirname(__file__))
from train_baseline import ModelTrainer

def main():
    """Main training function for dendritic model."""
    # Set random seed
    set_seed(SYSTEM_CONFIG['random_seed'])
    
    # Initialize W&B
    use_wandb = True
    try:
        wandb.init(
            project='eeg-dendritic-bci',
            name='dendritic_eegnet',
            config={
                **DENDRITIC_MODEL_CONFIG,
                **DENDRITIC_TRAINING_CONFIG
            },
            tags=['dendritic', 'eegnet', 'optimized']
        )
    except Exception as e:
        print(f"⚠️  W&B initialization failed: {e}")
        print("Continuing without W&B logging...")
        use_wandb = False
    
    # Get device
    device = torch.device(SYSTEM_CONFIG['device'])
    print(f"Using device: {device}")
    
    # Create data loaders
    print("\n📊 Loading data...")
    train_loader, val_loader, test_loader = get_data_loaders(
        batch_size=DENDRITIC_TRAINING_CONFIG['batch_size'],
        num_workers=SYSTEM_CONFIG['num_workers'],
        pin_memory=SYSTEM_CONFIG['pin_memory']
    )
    
    # Create model
    print("\n🏗️  Creating dendritic model...")
    model = create_dendritic_model(DENDRITIC_MODEL_CONFIG)
    print(f"Model parameters: {model.count_parameters():,}")
    print(f"Model size: {model.get_model_size():.2f} MB")
    print(f"Dendritic segments: {model.num_segments}")
    
    # Create trainer
    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=DENDRITIC_TRAINING_CONFIG,
        device=device,
        use_wandb=use_wandb
    )
    
    # Update checkpoint path for dendritic model
    PATHS['checkpoints_baseline'] = PATHS['checkpoints_dendritic']
    
    # Train
    print("\n" + "="*70)
    print("DENDRITIC MODEL TRAINING")
    print("="*70)
    history = trainer.train(DENDRITIC_TRAINING_CONFIG['num_epochs'])
    
    # Save final results
    results = {
        'best_val_acc': trainer.best_val_acc,
        'model_params': model.count_parameters(),
        'model_size_mb': model.get_model_size(),
        'num_segments': model.num_segments,
        'history': history
    }
    
    os.makedirs(PATHS['results'], exist_ok=True)
    with open(os.path.join(PATHS['results'], 'dendritic_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    if use_wandb:
        wandb.finish()
    
    print("\n✅ Training complete! Results saved.")

if __name__ == '__main__':
    main()
