# 📖 Complete Project Manual

This manual explains every component of the EEG BCI Dendritic Optimization project in detail.

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Data Pipeline](#data-pipeline)
3. [Model Architectures](#model-architectures)
4. [Training Process](#training-process)
5. [Evaluation & Metrics](#evaluation--metrics)
6. [Configuration System](#configuration-system)
7. [Troubleshooting](#troubleshooting)

---

## 1. System Architecture

### Overview

The project follows a modular architecture with clear separation of concerns:

```
Data → Preprocessing → Training → Evaluation → Comparison
```

### Component Diagram

```
┌─────────────────┐
│  PhysioNet DB   │
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  download_data  │  ← Downloads raw EEG files (.edf)
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│ preprocess_data │  ← Filters, extracts trials, splits data
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│   data_loader   │  ← Creates PyTorch DataLoaders
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
    ↓         ↓
┌────────┐ ┌──────────┐
│Baseline│ │Dendritic │  ← Model training
└───┬────┘ └────┬─────┘
    │           │
    └─────┬─────┘
          ↓
    ┌──────────┐
    │ evaluate │  ← Metrics computation
    └─────┬────┘
          ↓
    ┌──────────┐
    │ compare  │  ← Visualization & reports
    └──────────┘
```

---

## 2. Data Pipeline

### 2.1 Download (`utils/download_data.py`)

**What it does:**
- Downloads EEG data from PhysioNet database
- Fetches motor imagery runs (R03-R14) for each subject
- Includes progress bars and retry logic
- Validates downloads

**Usage:**
```bash
# Test with 10 subjects
python utils/download_data.py --num_subjects 10

# Full dataset
python utils/download_data.py --num_subjects 109
```

**File Format:**
- Input: PhysioNet URLs
- Output: `.edf` files (European Data Format for biosignals)
- Location: `data/physionet/S001R03.edf`, etc.

### 2.2 Preprocessing (`utils/preprocess_data.py`)

**What it does:**
1. **Load EDF files** using MNE library
2. **Bandpass filter** (8-30 Hz for motor imagery mu/beta bands)
3. **Extract trials** from continuous recordings
4. **Standardize** each channel (zero mean, unit variance)
5. **Split data** into train (70%), validation (15%), test (15%)

**Event Codes:**
- **T0**: Rest
- **T1**: Left hand imagery
- **T2**: Right hand imagery
- **T4**: Both feet imagery

**Output Files:**
- `X_train.npy`, `y_train.npy`
- `X_val.npy`, `y_val.npy`
- `X_test.npy`, `y_test.npy`
- `metadata.pkl` (dataset statistics)

**Data Shape:**
- X: `(num_trials, 64 channels, 480 timepoints)`
- y: `(num_trials,)` with class labels 0-3

### 2.3 Data Loading (`utils/data_loader.py`)

**What it does:**
- Creates PyTorch `Dataset` and `DataLoader` objects
- Handles batching, shuffling, and parallel loading
- Converts numpy arrays to PyTorch tensors

**Key Parameters:**
- `batch_size`: Number of samples per batch (default: 64)
- `num_workers`: Parallel data loading processes (default: 4)
- `pin_memory`: Faster GPU transfer (default: True)

---

## 3. Model Architectures

### 3.1 Baseline EEGNet (`models/baseline_eegnet.py`)

**Architecture:**

```
Input: (batch, 64 channels, 480 timepoints)
  ↓
[Temporal Conv] → (batch, 8, 64, 480)    # F1=8 temporal filters
  ↓
[Depthwise Conv] → (batch, 16, 1, 480)   # D=2 spatial filters per temporal
  ↓
[ELU + AvgPool + Dropout]
  ↓
[Separable Conv] → (batch, 16, 1, 60)    # F2=16 pointwise filters
  ↓
[ELU + AvgPool + Dropout]
  ↓
[Flatten + Linear] → (batch, 4)          # 4 classes
```

**Key Features:**
- Separates temporal and spatial filtering
- Depthwise convolution for efficiency
- Dropout for regularization

**Parameters:** ~2,500-3,000 (depends on input size)

### 3.2 Dendritic EEGNet (`models/dendritic_eegnet.py`)

**Architecture:**

Same as baseline EXCEPT the final classifier:

```
[Flatten] → (batch, features)
  ↓
[Dendritic Layer] → (batch, 4)
```

**Dendritic Layer:**

```python
# Instead of: output = Linear(input)
# We use:

1. Compute context gates:
   gates = sigmoid(input @ context_weights)
   
2. For each dendritic segment:
   segment_out[i] = activation(input @ segment_weights[i])
   
3. Weighted sum:
   output = sum(gates[i] * segment_out[i])
```

**Advantages:**
- **Context-aware**: Different segments activate for different input patterns
- **Sparse computation**: Not all segments active for every input
- **Parameter sharing**: Segments share some computation

**Parameters:** Similar or fewer than baseline (segment efficiency)

---

## 4. Training Process

### 4.1 Training Loop (`experiments/train_*.py`)

**Process:**

1. **Initialize**
   - Load data loaders
   - Create model
   - Set up optimizer (Adam), scheduler, criterion (CrossEntropy)
   - Initialize W&B logging

2. **For each epoch:**
   ```
   a. Training phase:
      - Forward pass
      - Compute loss
      - Backward pass
      - Gradient clipping
      - Optimizer step
   
   b. Validation phase:
      - Forward pass (no gradients)
      - Compute metrics
   
   c. Learning rate scheduling:
      - Reduce LR if no improvement
   
   d. Save checkpoint if best model
   
   e. Early stopping check
   ```

3. **Save results**
   - Best model checkpoint
   - Training history
   - Final metrics

### 4.2 Hyperparameters

**From `config.py`:**

```python
TRAINING_CONFIG = {
    'batch_size': 64,
    'num_epochs': 200,
    'learning_rate': 0.001,
    'weight_decay': 0.0001,
    'scheduler_patience': 10,
    'early_stopping_patience': 30,
    'gradient_clip_value': 1.0,
}
```

**Tunable via W&B Sweeps:**
- Learning rate
- Batch size
- Dropout rate
- Number of dendritic segments
- Weight decay

### 4.3 Weights & Biases Integration

**Logged Metrics:**
- Train/validation loss and accuracy per epoch
- Learning rate changes
- Epoch duration
- Best model checkpoints

**W&B Sweeps:**
- Bayesian optimization of hyperparameters
- Parallel experiments
- Visualization of hyperparameter impact

**Setup:**
```bash
# Set W&B API key in .env
WANDB_API_KEY=your_key_here

# Or login via CLI
wandb login
```

---

## 5. Evaluation & Metrics

### 5.1 Metrics Computed (`experiments/evaluate.py`)

**Performance Metrics:**
- **Accuracy**: Overall classification accuracy
- **F1-Score**: Weighted average F1 (handles class imbalance)
- **Precision**: Weighted average precision
- **Recall**: Weighted average recall
- **Per-class accuracy**: Accuracy for each motor imagery task
- **Confusion matrix**: Detailed error analysis

**Efficiency Metrics:**
- **Inference time**: Average time per sample (ms)
- **Model parameters**: Total trainable parameters
- **Model size**: Size in MB (for deployment)

**Output:**
- JSON file with all metrics
- Saved predictions for further analysis

### 5.2 Comparison (`experiments/compare_models.py`)

**Generates:**

1. **Training Curves**
   - Train/val accuracy over epochs
   - Train/val loss over epochs
   - Comparison of convergence speed

2. **Confusion Matrices**
   - Side-by-side for baseline vs dendritic
   - Shows which tasks benefit most

3. **Per-Class Accuracy**
   - Bar chart comparing each task
   - Identifies specific improvements

4. **Efficiency Comparison**
   - Parameters, model size, inference time
   - Shows deployment advantages

5. **Radar Chart**
   - Multi-dimensional comparison
   - Visual summary of all metrics

6. **Text Report**
   - Executive summary
   - Detailed metrics table
   - Business impact analysis

---

## 6. Configuration System

### 6.1 Main Config (`config.py`)

**Sections:**

1. **Dataset Config**: PhysioNet parameters
2. **Model Configs**: Baseline and dendritic architectures
3. **Training Configs**: Hyperparameters for both models
4. **System Config**: Device, workers, random seed
5. **Paths**: Where to save data and results
6. **Metrics**: What to track
7. **Visualization**: Plot settings

**Usage:**
```python
from config import BASELINE_MODEL_CONFIG, SYSTEM_CONFIG

model = create_baseline_model(BASELINE_MODEL_CONFIG)
device = SYSTEM_CONFIG['device']
```

### 6.2 Environment Variables (`.env`)

**Required:**
- `WANDB_API_KEY`: For experiment tracking
- `WANDB_PROJECT`: Project name
- `WANDB_ENTITY`: Your username/team

**Optional:**
- `PERFORATED_AI_TOKEN`: For proprietary features
- `RANDOM_SEED`: Reproducibility
- `NUM_WORKERS`: Data loading parallelism

---

## 7. How Everything Works Together

### Complete Workflow

**Day 1: Setup & Data**
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download data (start small for testing)
python utils/download_data.py --num_subjects 10

# 3. Preprocess
python utils/preprocess_data.py --num_subjects 10
```

**Day 2: Train Baseline**
```bash
# 4. Train baseline model
python experiments/train_baseline.py

# Monitor on W&B dashboard
# Wait for training to complete (~30-60 min for 10 subjects)
```

**Day 3: Train Dendritic**
```bash
# 5. Train dendritic model
python experiments/train_dendritic.py

# Compare training curves in real-time on W&B
```

**Day 4: Evaluate & Submit**
```bash
# 6. Evaluate both models
python experiments/evaluate.py \
    --model_type baseline \
    --checkpoint results/checkpoints/baseline/best_model.pth \
    --output results/baseline_metrics.json

python experiments/evaluate.py \
    --model_type dendritic \
    --checkpoint results/checkpoints/dendritic/best_model.pth \
    --output results/dendritic_metrics.json

# 7. Generate comparison report
python experiments/compare_models.py

# 8. Review results in results/comparison_report.txt
# 9. Check visualizations in results/plots/
# 10. Prepare submission materials
```

---

## 8. Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
```python
# In config.py, reduce batch size:
TRAINING_CONFIG['batch_size'] = 32  # Instead of 64
```

**2. MNE Installation Issues**
```bash
# On Mac with Apple Silicon:
pip install mne --no-binary mne
```

**3. Data Download Failures**
```bash
# Resume download - already downloaded files are skipped
python utils/download_data.py --num_subjects 109
```

**4. W&B Login Issues**
```bash
# Manual login
wandb login
# Then paste your API key
```

**5. Model Not Converging**
- Check data preprocessing (normalization)
- Try different learning rates
- Increase number of epochs
- Check for data leakage in splits

**6. Import Errors**
```bash
# Make sure you're in project root when running scripts
cd /path/to/hackathon1.0
python experiments/train_baseline.py
```

---

## 9. Advanced Topics

### Custom Dendritic Layers

To modify dendritic computation:

**Edit `models/dendritic_eegnet.py`:**
```python
class DendriticLayer(nn.Module):
    def forward(self, x):
        # Modify this section for different dendritic mechanisms
        # e.g., change activation functions, gating mechanisms
        pass
```

### Hyperparameter Optimization

**Create W&B sweep:**
```bash
# In experiments/ directory
wandb sweep config/sweep_config.yaml
wandb agent <sweep_id>
```

### Real Hardware Deployment

**Export to ONNX:**
```python
import torch.onnx

dummy_input = torch.randn(1, 64, 480)
torch.onnx.export(model, dummy_input, "model.onnx")
```

---

## 10. Files Summary

| File | Purpose | When to Edit |
|------|---------|--------------|
| `config.py` | All hyperparameters | Tuning experiments |
| `download_data.py` | Get PhysioNet data | Never (unless new dataset) |
| `preprocess_data.py` | EEG preprocessing | Different filtering params |
| `baseline_eegnet.py` | Traditional model | Never (baseline reference) |
| `dendritic_eegnet.py` | Optimized model | Experiment with dendrites |
| `train_*.py` | Training scripts | Different training strategies |
| `evaluate.py` | Metrics computation | Add new metrics |
| `compare_models.py` | Visualization | Add new plots |

---

## 11. Performance Expectations

### With 10 Subjects (Testing)
- Training time: 20-40 min per model
- Accuracy: 60-75%
- Good for testing code

### With 109 Subjects (Competition)
- Training time: 3-6 hours per model
- Accuracy: 75-90%
- Required for final submission

### Expected Improvements
- Dendritic accuracy: +5-15%
- Parameter reduction: 30-60%
- Inference speedup: 20-50%

---

**For more help, see README.md or SUBMISSION_GUIDE.md**
