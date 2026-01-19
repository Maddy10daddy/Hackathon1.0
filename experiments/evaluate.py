"""
Model evaluation script.
Evaluates trained models and computes comprehensive metrics.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)
import time
import json

from utils.data_loader import get_data_loaders
from config import SYSTEM_CONFIG

def load_model(checkpoint_path, model_class, model_config, device):
    """Load a trained model from checkpoint."""
    # Filter out non-constructor parameters
    excluded_keys = {'model_name', 'use_dendrites', 'dendritic_layer_type'}
    filtered_config = {k: v for k, v in model_config.items() if k not in excluded_keys}
    
    model = model_class(**filtered_config)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Initialize the classifier layer with a dummy forward pass
    # (The models initialize classifier dynamically on first forward pass)
    dummy_input = torch.randn(1, filtered_config['num_channels'], 480)
    _ = model(dummy_input)
    
    # Now load the trained weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, checkpoint

def evaluate_model(model, test_loader, device):
    """
    Comprehensive model evaluation.
    
    Returns:
        metrics: Dictionary containing all evaluation metrics
    """
    model.eval()
    
    all_preds = []
    all_targets = []
    all_probs = []
    inference_times = []
    
    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    
    print("Evaluating model...")
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
            # Measure inference time
            start_time = time.time()
            output = model(data)
            inference_time = (time.time() - start_time) / len(data) * 1000  # ms per sample
            inference_times.append(inference_time)
            
            # Loss
            loss = criterion(output, target)
            total_loss += loss.item() * data.size(0)
            
            # Predictions
            probs = torch.softmax(output, dim=1)
            preds = output.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Convert to numpy
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    metrics = {
        # Performance metrics
        'accuracy': accuracy_score(all_targets, all_preds) * 100,
        'f1_score': f1_score(all_targets, all_preds, average='weighted') * 100,
        'precision': precision_score(all_targets, all_preds, average='weighted') * 100,
        'recall': recall_score(all_targets, all_preds, average='weighted') * 100,
        'test_loss': total_loss / len(all_targets),
        
        # Per-class metrics
        'per_class_accuracy': {},
        'confusion_matrix': confusion_matrix(all_targets, all_preds).tolist(),
        
        # Speed metrics
        'avg_inference_time_ms': np.mean(inference_times),
        'std_inference_time_ms': np.std(inference_times),
        
        # Model statistics
        'total_parameters': model.count_parameters(),
        'model_size_mb': model.get_model_size(),
        
        # Raw predictions for further analysis
        'predictions': all_preds.tolist(),
        'targets': all_targets.tolist(),
        'probabilities': all_probs.tolist()
    }
    
    # Per-class accuracy
    class_names = ['Left Hand', 'Right Hand', 'Both Feet', 'Rest']
    for i, class_name in enumerate(class_names):
        class_mask = all_targets == i
        if class_mask.sum() > 0:
            class_acc = (all_preds[class_mask] == all_targets[class_mask]).mean() * 100
            metrics['per_class_accuracy'][class_name] = class_acc
    
    # Classification report - only use classes that exist in the data
    unique_classes = np.unique(all_targets)
    present_class_names = [class_names[i] for i in unique_classes]
    
    metrics['classification_report'] = classification_report(
        all_targets, all_preds,
        labels=unique_classes,
        target_names=present_class_names,
        output_dict=True,
        zero_division=0
    )
    
    return metrics

def print_metrics(metrics, model_name):
    """Pretty print evaluation metrics."""
    print("\n" + "="*70)
    print(f"{model_name} - EVALUATION RESULTS")
    print("="*70)
    
    print(f"\n📊 Overall Performance:")
    print(f"   Accuracy:  {metrics['accuracy']:.2f}%")
    print(f"   F1-Score:  {metrics['f1_score']:.2f}%")
    print(f"   Precision: {metrics['precision']:.2f}%")
    print(f"   Recall:    {metrics['recall']:.2f}%")
    
    print(f"\n📊 Per-Class Accuracy:")
    for class_name, acc in metrics['per_class_accuracy'].items():
        print(f"   {class_name:12s}: {acc:.2f}%")
    
    print(f"\n⚡ Speed Metrics:")
    print(f"   Avg Inference Time: {metrics['avg_inference_time_ms']:.2f} ms/sample")
    print(f"   Std Inference Time: {metrics['std_inference_time_ms']:.2f} ms/sample")
    
    print(f"\n💾 Model Statistics:")
    print(f"   Parameters: {metrics['total_parameters']:,}")
    print(f"   Model Size: {metrics['model_size_mb']:.2f} MB")
    
    print("="*70)

def evaluate_and_save(model, test_loader, device, output_path, model_name):
    """Evaluate model and save results."""
    print(f"\n🔍 Evaluating {model_name}...")
    
    metrics = evaluate_model(model, test_loader, device)
    print_metrics(metrics, model_name)
    
    # Save results
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_path}")
    
    return metrics

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate trained EEG models')
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['baseline', 'dendritic'],
                       help='Model type to evaluate')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to save evaluation results')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device(SYSTEM_CONFIG['device'])
    _, _, test_loader = get_data_loaders()
    
    # Load model
    if args.model_type == 'baseline':
        from models.baseline_eegnet import EEGNet_Baseline
        from config import BASELINE_MODEL_CONFIG
        model, _ = load_model(
            args.checkpoint, EEGNet_Baseline,
            BASELINE_MODEL_CONFIG, device
        )
        model_name = "Baseline EEGNet"
    else:
        from models.dendritic_eegnet import EEGNet_Dendritic
        from config import DENDRITIC_MODEL_CONFIG
        model, _ = load_model(
            args.checkpoint, EEGNet_Dendritic,
            DENDRITIC_MODEL_CONFIG, device
        )
        model_name = "Dendritic EEGNet"
    
    # Evaluate
    evaluate_and_save(model, test_loader, device, args.output, model_name)
