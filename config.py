"""
Configuration file for EEG BCI Dendritic Optimization project.
Controls all hyperparameters and settings for both baseline and dendritic models.
"""

import torch

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================
DATASET_CONFIG = {
    'name': 'PhysioNet Motor Imagery',
    'url': 'https://physionet.org/files/eegmmidb/1.0.0/',
    'num_subjects': 109,
    'num_classes': 4,  # Left hand, Right hand, Both feet, Rest
    'sampling_rate': 160,  # Hz
    'channels': 64,
    'trial_length': 3,  # seconds
    'subjects_to_use': list(range(1, 110)),  # Use all 109 subjects
    'train_split': 0.7,
    'val_split': 0.15,
    'test_split': 0.15,
}

# ============================================================================
# MODEL ARCHITECTURE - BASELINE EEGNet
# ============================================================================
BASELINE_MODEL_CONFIG = {
    'model_name': 'EEGNet_Baseline',
    'num_channels': 64,
    'num_classes': 4,
    'sampling_rate': 160,
    'dropout_rate': 0.5,
    'kernel_length': 64,
    'F1': 8,  # Number of temporal filters
    'D': 2,   # Depth multiplier (spatial filters per temporal filter)
    'F2': 16, # Number of pointwise filters
    'norm_rate': 0.25,  # Max norm constraint
}

# ============================================================================
# MODEL ARCHITECTURE - DENDRITIC EEGNet
# ============================================================================
DENDRITIC_MODEL_CONFIG = {
    'model_name': 'EEGNet_Dendritic',
    'num_channels': 64,
    'num_classes': 4,
    'sampling_rate': 160,
    'dropout_rate': 0.5,
    'kernel_length': 64,
    'F1': 8,
    'D': 2,
    'F2': 16,
    'norm_rate': 0.25,
    
    # Dendritic-specific parameters
    'use_dendrites': True,
    'num_segments': 10,  # Number of dendritic segments
    'segment_activation': 'relu',
    'dendritic_layer_type': 'additive',  # Options: 'additive', 'multiplicative'
}

# ============================================================================
# TRAINING CONFIGURATION - BASELINE
# ============================================================================
BASELINE_TRAINING_CONFIG = {
    'batch_size': 64,
    'num_epochs': 200,
    'learning_rate': 0.001,
    'optimizer': 'Adam',
    'weight_decay': 0.0001,
    'scheduler': 'ReduceLROnPlateau',
    'scheduler_patience': 10,
    'scheduler_factor': 0.5,
    'early_stopping_patience': 30,
    'gradient_clip_value': 1.0,
}

# ============================================================================
# TRAINING CONFIGURATION - DENDRITIC
# ============================================================================
DENDRITIC_TRAINING_CONFIG = {
    'batch_size': 64,
    'num_epochs': 200,
    'learning_rate': 0.001,
    'optimizer': 'Adam',
    'weight_decay': 0.0001,
    'scheduler': 'ReduceLROnPlateau',
    'scheduler_patience': 10,
    'scheduler_factor': 0.5,
    'early_stopping_patience': 30,
    'gradient_clip_value': 1.0,
}

# ============================================================================
# W&B SWEEP CONFIGURATION
# ============================================================================
SWEEP_CONFIG = {
    'method': 'bayes',  # Bayesian optimization
    'metric': {
        'name': 'val_accuracy',
        'goal': 'maximize'
    },
    'parameters': {
        'learning_rate': {
            'distribution': 'log_uniform_values',
            'min': 0.0001,
            'max': 0.01
        },
        'batch_size': {
            'values': [32, 64, 128]
        },
        'dropout_rate': {
            'distribution': 'uniform',
            'min': 0.3,
            'max': 0.7
        },
        'num_segments': {  # Dendritic-specific
            'values': [5, 10, 15, 20]
        },
        'weight_decay': {
            'distribution': 'log_uniform_values',
            'min': 0.00001,
            'max': 0.001
        }
    },
    'early_terminate': {
        'type': 'hyperband',
        'min_iter': 10
    }
}

# ============================================================================
# SYSTEM CONFIGURATION
# ============================================================================
SYSTEM_CONFIG = {
    'device': 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu',
    'num_workers': 4,
    'pin_memory': True,
    'random_seed': 42,
    'deterministic': True,
}

# ============================================================================
# PATHS
# ============================================================================
PATHS = {
    'data_raw': 'data/physionet',
    'data_processed': 'data/processed',
    'checkpoints_baseline': 'results/checkpoints/baseline',
    'checkpoints_dendritic': 'results/checkpoints/dendritic',
    'results': 'results',
    'plots': 'results/plots',
}

# ============================================================================
# EVALUATION METRICS
# ============================================================================
METRICS_TO_TRACK = [
    'accuracy',
    'f1_score',
    'precision',
    'recall',
    'confusion_matrix',
    'per_class_accuracy',
    'training_time',
    'inference_time',
    'model_parameters',
    'model_size_mb',
]

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================
VIZ_CONFIG = {
    'plot_style': 'seaborn-v0_8-darkgrid',
    'figure_dpi': 300,
    'save_format': 'png',
    'color_palette': 'Set2',
    'font_size': 12,
}

# ============================================================================
# REPRODUCIBILITY
# ============================================================================
def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
    print("Configuration loaded successfully!")
    print(f"Device: {SYSTEM_CONFIG['device']}")
    print(f"Dataset: {DATASET_CONFIG['name']}")
    print(f"Baseline Model: {BASELINE_MODEL_CONFIG['model_name']}")
    print(f"Dendritic Model: {DENDRITIC_MODEL_CONFIG['model_name']}")
