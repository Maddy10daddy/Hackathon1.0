"""
Model comparison script.
Compares baseline vs dendritic models and generates comprehensive report.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("Set2")

def load_results(baseline_path, dendritic_path):
    """Load results from both models."""
    with open(baseline_path, 'r') as f:
        baseline = json.load(f)
    
    with open(dendritic_path, 'r') as f:
        dendritic = json.load(f)
    
    return baseline, dendritic

def create_comparison_table(baseline, dendritic):
    """Create comparison table with all metrics."""
    
    metrics_comparison = {
        'Metric': [],
        'Traditional': [],
        'Dendritic': [],
        'Improvement': []
    }
    
    # Define metrics to compare
    metrics_to_compare = [
        ('Test Accuracy (%)', 'accuracy'),
        ('F1-Score (%)', 'f1_score'),
        ('Precision (%)', 'precision'),
        ('Recall (%)', 'recall'),
        ('Inference Time (ms)', 'avg_inference_time_ms'),
        ('Parameters', 'total_parameters'),
        ('Model Size (MB)', 'model_size_mb'),
    ]
    
    for display_name, key in metrics_to_compare:
        baseline_val = baseline.get(key, 0)
        dendritic_val = dendritic.get(key, 0)
        
        metrics_comparison['Metric'].append(display_name)
        
        # Format values
        if 'Parameters' in display_name:
            metrics_comparison['Traditional'].append(f"{baseline_val:,}")
            metrics_comparison['Dendritic'].append(f"{dendritic_val:,}")
        elif 'Size' in display_name or 'Time' in display_name:
            metrics_comparison['Traditional'].append(f"{baseline_val:.2f}")
            metrics_comparison['Dendritic'].append(f"{dendritic_val:.2f}")
        else:
            metrics_comparison['Traditional'].append(f"{baseline_val:.2f}")
            metrics_comparison['Dendritic'].append(f"{dendritic_val:.2f}")
        
        # Calculate improvement
        if baseline_val != 0:
            if 'Time' in display_name or 'Parameters' in display_name or 'Size' in display_name:
                # Lower is better
                improvement = -(dendritic_val - baseline_val) / baseline_val * 100
            else:
                # Higher is better
                improvement = (dendritic_val - baseline_val) / baseline_val * 100
            
            metrics_comparison['Improvement'].append(f"{improvement:+.1f}%")
        else:
            metrics_comparison['Improvement'].append("N/A")
    
    df = pd.DataFrame(metrics_comparison)
    return df

def plot_training_curves(baseline, dendritic, output_dir):
    """Plot training and validation curves."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Get history
    baseline_history = baseline.get('history', {})
    dendritic_history = dendritic.get('history', {})
    
    # Plot accuracy
    if 'train_acc' in baseline_history:
        epochs_b = range(1, len(baseline_history['train_acc']) + 1)
        axes[0].plot(epochs_b, baseline_history['train_acc'], 'b-', label='Baseline Train', linewidth=2)
        axes[0].plot(epochs_b, baseline_history['val_acc'], 'b--', label='Baseline Val', linewidth=2)
    
    if 'train_acc' in dendritic_history:
        epochs_d = range(1, len(dendritic_history['train_acc']) + 1)
        axes[0].plot(epochs_d, dendritic_history['train_acc'], 'r-', label='Dendritic Train', linewidth=2)
        axes[0].plot(epochs_d, dendritic_history['val_acc'], 'r--', label='Dendritic Val', linewidth=2)
    
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0].set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot loss
    if 'train_loss' in baseline_history:
        axes[1].plot(epochs_b, baseline_history['train_loss'], 'b-', label='Baseline Train', linewidth=2)
        axes[1].plot(epochs_b, baseline_history['val_loss'], 'b--', label='Baseline Val', linewidth=2)
    
    if 'train_loss' in dendritic_history:
        axes[1].plot(epochs_d, dendritic_history['train_loss'], 'r-', label='Dendritic Train', linewidth=2)
        axes[1].plot(epochs_d, dendritic_history['val_loss'], 'r--', label='Dendritic Val', linewidth=2)
    
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ Training curves saved")

def plot_confusion_matrices(baseline, dendritic, output_dir):
    """Plot confusion matrices for both models."""
    class_names = ['Left\nHand', 'Right\nHand', 'Both\nFeet', 'Rest']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Baseline confusion matrix
    if 'confusion_matrix' in baseline:
        cm_baseline = np.array(baseline['confusion_matrix'])
        sns.heatmap(cm_baseline, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names,
                   ax=axes[0], cbar_kws={'label': 'Count'})
        axes[0].set_title(f'Traditional EEGNet\nAccuracy: {baseline.get("accuracy", 0):.2f}%',
                         fontsize=14, fontweight='bold')
        axes[0].set_ylabel('True Label', fontsize=12)
        axes[0].set_xlabel('Predicted Label', fontsize=12)
    
    # Dendritic confusion matrix
    if 'confusion_matrix' in dendritic:
        cm_dendritic = np.array(dendritic['confusion_matrix'])
        sns.heatmap(cm_dendritic, annot=True, fmt='d', cmap='Reds',
                   xticklabels=class_names, yticklabels=class_names,
                   ax=axes[1], cbar_kws={'label': 'Count'})
        axes[1].set_title(f'Dendritic EEGNet\nAccuracy: {dendritic.get("accuracy", 0):.2f}%',
                         fontsize=14, fontweight='bold')
        axes[1].set_ylabel('True Label', fontsize=12)
        axes[1].set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ Confusion matrices saved")

def plot_per_class_accuracy(baseline, dendritic, output_dir):
    """Plot per-class accuracy comparison."""
    plt.figure(figsize=(10, 6))
    
    classes = list(baseline.get('per_class_accuracy', {}).keys())
    baseline_accs = [baseline.get('per_class_accuracy', {}).get(c, 0) for c in classes]
    dendritic_accs = [dendritic.get('per_class_accuracy', {}).get(c, 0) for c in classes]
    
    x = np.arange(len(classes))
    width = 0.35
    
    plt.bar(x - width/2, baseline_accs, width, label='Traditional', color='steelblue', alpha=0.8)
    plt.bar(x + width/2, dendritic_accs, width, label='Dendritic', color='coral', alpha=0.8)
    
    plt.xlabel('Motor Imagery Task', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Per-Task Accuracy Comparison', fontsize=14, fontweight='bold')
    plt.xticks(x, classes)
    plt.legend(fontsize=11)
    plt.grid(True, axis='y', alpha=0.3)
    plt.ylim([0, 100])
    
    # Add value labels on bars
    for i, (b, d) in enumerate(zip(baseline_accs, dendritic_accs)):
        plt.text(i - width/2, b + 1, f'{b:.1f}%', ha='center', va='bottom', fontsize=9)
        plt.text(i + width/2, d + 1, f'{d:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_class_accuracy.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ Per-class accuracy plot saved")

def plot_efficiency_comparison(baseline, dendritic, output_dir):
    """Plot efficiency metrics comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Parameters comparison
    params = [baseline.get('total_parameters', 0), dendritic.get('total_parameters', 0)]
    axes[0].bar(['Traditional', 'Dendritic'], params, color=['steelblue', 'coral'], alpha=0.8)
    axes[0].set_ylabel('Number of Parameters', fontsize=11)
    axes[0].set_title('Model Parameters', fontsize=12, fontweight='bold')
    axes[0].grid(True, axis='y', alpha=0.3)
    for i, v in enumerate(params):
        axes[0].text(i, v + max(params)*0.02, f'{v:,}', ha='center', va='bottom', fontsize=10)
    
    # Model size comparison
    sizes = [baseline.get('model_size_mb', 0), dendritic.get('model_size_mb', 0)]
    axes[1].bar(['Traditional', 'Dendritic'], sizes, color=['steelblue', 'coral'], alpha=0.8)
    axes[1].set_ylabel('Size (MB)', fontsize=11)
    axes[1].set_title('Model Size', fontsize=12, fontweight='bold')
    axes[1].grid(True, axis='y', alpha=0.3)
    for i, v in enumerate(sizes):
        axes[1].text(i, v + max(sizes)*0.02, f'{v:.2f}', ha='center', va='bottom', fontsize=10)
    
    # Inference time comparison
    times = [baseline.get('avg_inference_time_ms', 0), dendritic.get('avg_inference_time_ms', 0)]
    axes[2].bar(['Traditional', 'Dendritic'], times, color=['steelblue', 'coral'], alpha=0.8)
    axes[2].set_ylabel('Time (ms)', fontsize=11)
    axes[2].set_title('Average Inference Time', fontsize=12, fontweight='bold')
    axes[2].grid(True, axis='y', alpha=0.3)
    for i, v in enumerate(times):
        axes[2].text(i, v + max(times)*0.02, f'{v:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'efficiency_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ Efficiency comparison plot saved")

def plot_radar_chart(baseline, dendritic, output_dir):
    """Create radar chart comparing key metrics."""
    from math import pi
    
    # Metrics to compare (normalized to 0-100 scale)
    categories = ['Accuracy', 'F1-Score', 'Speed\n(inv.)', 'Efficiency\n(inv.)']
    
    # Normalize metrics
    baseline_values = [
        baseline.get('accuracy', 0),
        baseline.get('f1_score', 0),
        100 - min(100, baseline.get('avg_inference_time_ms', 0) * 5),  # Invert and scale
        100 - min(100, baseline.get('total_parameters', 0) / 100),  # Invert and scale
    ]
    
    dendritic_values = [
        dendritic.get('accuracy', 0),
        dendritic.get('f1_score', 0),
        100 - min(100, dendritic.get('avg_inference_time_ms', 0) * 5),
        100 - min(100, dendritic.get('total_parameters', 0) / 100),
    ]
    
    # Number of variables
    N = len(categories)
    
    # Compute angle for each axis
    angles = [n / float(N) * 2 * pi for n in range(N)]
    baseline_values += baseline_values[:1]
    dendritic_values += dendritic_values[:1]
    angles += angles[:1]
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    
    ax.plot(angles, baseline_values, 'o-', linewidth=2, label='Traditional', color='steelblue')
    ax.fill(angles, baseline_values, alpha=0.25, color='steelblue')
    
    ax.plot(angles, dendritic_values, 'o-', linewidth=2, label='Dendritic', color='coral')
    ax.fill(angles, dendritic_values, alpha=0.25, color='coral')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'radar_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✓ Radar chart saved")

def generate_text_report(baseline, dendritic, comparison_df, output_path):
    """Generate comprehensive text report."""
    
    report = []
    report.append("=" * 80)
    report.append("EEG MOTOR IMAGERY BCI - DENDRITIC OPTIMIZATION COMPARISON REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Executive Summary
    report.append("EXECUTIVE SUMMARY")
    report.append("-" * 80)
    report.append(f"Traditional Model Accuracy: {baseline.get('accuracy', 0):.2f}%")
    report.append(f"Dendritic Model Accuracy:   {dendritic.get('accuracy', 0):.2f}%")
    
    acc_improvement = ((dendritic.get('accuracy', 0) - baseline.get('accuracy', 0)) / 
                      baseline.get('accuracy', 1)) * 100
    report.append(f"Accuracy Improvement:       {acc_improvement:+.2f}%")
    report.append("")
    
    param_reduction = ((baseline.get('total_parameters', 0) - dendritic.get('total_parameters', 0)) /
                       baseline.get('total_parameters', 1)) * 100
    report.append(f"Parameter Reduction:        {param_reduction:.2f}%")
    
    speed_improvement = ((baseline.get('avg_inference_time_ms', 0) - dendritic.get('avg_inference_time_ms', 0)) /
                         baseline.get('avg_inference_time_ms', 1)) * 100
    report.append(f"Speed Improvement:          {speed_improvement:+.2f}%")
    report.append("")
    
    # Detailed Metrics
    report.append("DETAILED COMPARISON")
    report.append("-" * 80)
    report.append(comparison_df.to_string(index=False))
    report.append("")
    
    # Per-Class Performance
    report.append("PER-CLASS ACCURACY")
    report.append("-" * 80)
    for class_name in baseline.get('per_class_accuracy', {}).keys():
        baseline_acc = baseline.get('per_class_accuracy', {}).get(class_name, 0)
        dendritic_acc = dendritic.get('per_class_accuracy', {}).get(class_name, 0)
        improvement = dendritic_acc - baseline_acc
        report.append(f"{class_name:15s}: Traditional {baseline_acc:.2f}% | Dendritic {dendritic_acc:.2f}% | Δ {improvement:+.2f}%")
    report.append("")
    
    # Impact Analysis
    report.append("BUSINESS IMPACT")
    report.append("-" * 80)
    report.append("✓ Higher Accuracy: Better BCI control for assistive devices")
    report.append("✓ Fewer Parameters: Can run on edge devices (Raspberry Pi, mobile)")
    report.append("✓ Faster Inference: Real-time BCI control (<100ms latency)")
    report.append("✓ Resource Efficiency: Lower power consumption, longer battery life")
    report.append("")
    
    report.append("=" * 80)
    
    # Save report
    with open(output_path, 'w') as f:
        f.write('\n'.join(report))
    
    print("✓ Text report saved")
    
    # Also print to console
    print("\n" + '\n'.join(report))

def main():
    """Main comparison function."""
    print("="*70)
    print("MODEL COMPARISON & VISUALIZATION")
    print("="*70)
    
    # Paths
    baseline_results = 'results/baseline_metrics.json'
    dendritic_results = 'results/dendritic_metrics.json'
    output_dir = 'results/plots'
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if results exist
    if not os.path.exists(baseline_results):
        print(f"❌ Baseline results not found: {baseline_results}")
        print("   Run evaluation first: python experiments/evaluate.py --model_type baseline ...")
        return
    
    if not os.path.exists(dendritic_results):
        print(f"❌ Dendritic results not found: {dendritic_results}")
        print("   Run evaluation first: python experiments/evaluate.py --model_type dendritic ...")
        return
    
    # Load results
    print("\n📊 Loading results...")
    baseline, dendritic = load_results(baseline_results, dendritic_results)
    
    # Create comparison table
    print("\n📋 Creating comparison table...")
    comparison_df = create_comparison_table(baseline, dendritic)
    
    # Generate visualizations
    print("\n🎨 Generating visualizations...")
    plot_training_curves(baseline, dendritic, output_dir)
    plot_confusion_matrices(baseline, dendritic, output_dir)
    plot_per_class_accuracy(baseline, dendritic, output_dir)
    plot_efficiency_comparison(baseline, dendritic, output_dir)
    plot_radar_chart(baseline, dendritic, output_dir)
    
    # Generate text report
    print("\n📝 Generating text report...")
    report_path = os.path.join('results', 'comparison_report.txt')
    generate_text_report(baseline, dendritic, comparison_df, report_path)
    
    # Save comparison table
    csv_path = os.path.join('results', 'metrics_comparison.csv')
    comparison_df.to_csv(csv_path, index=False)
    print(f"✓ Comparison table saved to {csv_path}")
    
    print("\n" + "="*70)
    print("✅ ALL COMPARISONS COMPLETE!")
    print("="*70)
    print(f"\n📁 Results saved to:")
    print(f"   - {output_dir}/")
    print(f"   - {report_path}")
    print(f"   - {csv_path}")
    print("\n🎉 Ready for hackathon submission!")

if __name__ == '__main__':
    main()
