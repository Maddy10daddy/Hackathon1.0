"""
Training script for baseline EEGNet model.
Trains the traditional model without dendritic optimization.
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

from models.baseline_eegnet import create_baseline_model
from utils.data_loader import get_data_loaders
from config import (
    BASELINE_MODEL_CONFIG,
    BASELINE_TRAINING_CONFIG,
    SYSTEM_CONFIG,
    PATHS,
    set_seed
)

class ModelTrainer:
    """Trainer class for baseline model."""
    
    def __init__(self, model, train_loader, val_loader, config, device, use_wandb=True):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.use_wandb = use_wandb
        
        # Calculate class weights to handle imbalance
        # Load training data to compute class distribution
        import numpy as np
        y_train = np.load('data/processed/y_train.npy')
        unique_classes, class_counts = np.unique(y_train, return_counts=True)
        
        # Compute inverse frequency weights
        total_samples = len(y_train)
        class_weights = total_samples / (len(unique_classes) * class_counts)
        
        # Create tensor with weights for all possible classes (0, 1, 2, 3)
        weights = torch.ones(4)  # Default weight of 1 for all classes
        for cls, weight in zip(unique_classes, class_weights):
            weights[cls] = weight
        
        weights = weights.to(device)
        
        print(f"Class weights: {weights.cpu().numpy()}")
        
        # Loss with class weights
        self.criterion = nn.CrossEntropyLoss(weight=weights)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            patience=config['scheduler_patience'],
            factor=config['scheduler_factor']
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'epoch_times': []
        }
        
        # Early stopping
        self.best_val_acc = 0.0
        self.patience_counter = 0
        self.best_model_state = None
        
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['gradient_clip_value']
            )
            
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item() * data.size(0)
            pred = output.argmax(dim=1)
            total_correct += pred.eq(target).sum().item()
            total_samples += data.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': total_loss / total_samples,
                'acc': 100. * total_correct / total_samples
            })
        
        avg_loss = total_loss / total_samples
        avg_acc = 100. * total_correct / total_samples
        
        return avg_loss, avg_acc
    
    def validate(self):
        """Validate model."""
        self.model.eval()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item() * data.size(0)
                pred = output.argmax(dim=1)
                total_correct += pred.eq(target).sum().item()
                total_samples += data.size(0)
        
        avg_loss = total_loss / total_samples
        avg_acc = 100. * total_correct / total_samples
        
        return avg_loss, avg_acc
    
    def train(self, num_epochs):
        """Full training loop."""
        print("="*70)
        print("BASELINE MODEL TRAINING")
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Model parameters: {self.model.count_parameters():,}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Epochs: {num_epochs}")
        print("="*70)
        
        total_start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            epoch_start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate()
            
            epoch_time = time.time() - epoch_start_time
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['epoch_times'].append(epoch_time)
            
            # Learning rate scheduling
            self.scheduler.step(val_acc)
            
            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"  Time: {epoch_time:.2f}s, LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Log to W&B
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'train_acc': train_acc,
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                    'learning_rate': self.optimizer.param_groups[0]['lr'],
                    'epoch_time': epoch_time
                })
            
            # Check for best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = self.model.state_dict().copy()
                self.patience_counter = 0
                print(f"  ✓ New best validation accuracy: {val_acc:.2f}%")
                
                # Save checkpoint
                self.save_checkpoint(epoch, is_best=True)
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.config['early_stopping_patience']:
                print(f"\n⚠️  Early stopping triggered after {epoch} epochs")
                break
        
        total_time = time.time() - total_start_time
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        print("\n" + "="*70)
        print("TRAINING COMPLETE")
        print("="*70)
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        print(f"Total training time: {total_time/60:.2f} minutes")
        print("="*70)
        
        return self.history
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        os.makedirs(PATHS['checkpoints_baseline'], exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'config': self.config
        }
        
        if is_best:
            path = os.path.join(PATHS['checkpoints_baseline'], 'best_model.pth')
            torch.save(checkpoint, path)
            print(f"  💾 Saved best model to {path}")

def main():
    """Main training function."""
    # Set random seed
    set_seed(SYSTEM_CONFIG['random_seed'])
    
    # Initialize W&B
    use_wandb = True
    try:
        wandb.init(
            project='eeg-dendritic-bci',
            name='baseline_eegnet',
            config={
                **BASELINE_MODEL_CONFIG,
                **BASELINE_TRAINING_CONFIG
            },
            tags=['baseline', 'eegnet']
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
        batch_size=BASELINE_TRAINING_CONFIG['batch_size'],
        num_workers=SYSTEM_CONFIG['num_workers'],
        pin_memory=SYSTEM_CONFIG['pin_memory']
    )
    
    # Create model
    print("\n🏗️  Creating baseline model...")
    model = create_baseline_model(BASELINE_MODEL_CONFIG)
    print(f"Model parameters: {model.count_parameters():,}")
    print(f"Model size: {model.get_model_size():.2f} MB")
    
    # Create trainer
    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=BASELINE_TRAINING_CONFIG,
        device=device,
        use_wandb=use_wandb
    )
    
    # Train
    history = trainer.train(BASELINE_TRAINING_CONFIG['num_epochs'])
    
    # Save final results
    results = {
        'best_val_acc': trainer.best_val_acc,
        'model_params': model.count_parameters(),
        'model_size_mb': model.get_model_size(),
        'history': history
    }
    
    os.makedirs(PATHS['results'], exist_ok=True)
    with open(os.path.join(PATHS['results'], 'baseline_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    if use_wandb:
        wandb.finish()
    
    print("\n✅ Training complete! Results saved.")

if __name__ == '__main__':
    main()
