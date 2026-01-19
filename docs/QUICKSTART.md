# ⚡ Quick Start Guide

Get the project running in 15 minutes!

## Prerequisites

- Python 3.8+
- 5GB free disk space (for 10 subjects) or 50GB (for full dataset)
- Internet connection for data download

## Step-by-Step Setup

### 1. Clone/Navigate to Project

```bash
cd /Users/anantrajput/Desktop/hackathon1.0
```

### 2. Create Virtual Environment

```bash
# Create venv
python3 -m venv venv

# Activate (Mac/Linux)
source venv/bin/activate

# Activate (Windows)
# venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Wait for installation to complete (~5-10 minutes)**

### 4. Set Up Weights & Biases (Optional but Recommended)

```bash
# Login to W&B
wandb login

# Enter your API key when prompted
# Get API key from: https://wandb.ai/authorize
```

**Or manually:**
```bash
cp .env.example .env
# Edit .env and add: WANDB_API_KEY=your_key_here
```

### 5. Download Data (Start Small)

```bash
# For testing: 10 subjects (~150MB, ~5 minutes)
python utils/download_data.py --num_subjects 10
```

**For full dataset later:**
```bash
# All 109 subjects (~1.5GB, ~30-60 minutes)
python utils/download_data.py --num_subjects 109
```

### 6. Preprocess Data

```bash
python utils/preprocess_data.py --num_subjects 10
```

**Expected output:**
```
Processing 10 subjects...
Total trials: ~1200
Train: ~840 samples
Val: ~180 samples
Test: ~180 samples
✅ Preprocessing complete!
```

### 7. Train Baseline Model

```bash
python experiments/train_baseline.py
```

**What happens:**
- Training for up to 200 epochs (with early stopping)
- Progress bars show current epoch
- Best model saved automatically
- W&B dashboard updates in real-time

**Time:** ~20-30 minutes for 10 subjects

**Expected:**
```
Epoch 1/200
  Train Loss: 1.2345, Train Acc: 45.23%
  Val Loss: 1.1234, Val Acc: 50.12%
  ✓ New best validation accuracy!

... (training continues)

Best validation accuracy: 68.45%
✅ Training complete!
```

### 8. Train Dendritic Model

```bash
python experiments/train_dendritic.py
```

**Time:** ~20-30 minutes for 10 subjects

**Expected:** Similar output, hopefully higher accuracy! 🚀

### 9. Evaluate Both Models

```bash
# Evaluate baseline
python experiments/evaluate.py \
    --model_type baseline \
    --checkpoint results/checkpoints/baseline/best_model.pth \
    --output results/baseline_metrics.json

# Evaluate dendritic
python experiments/evaluate.py \
    --model_type dendritic \
    --checkpoint results/checkpoints/dendritic/best_model.pth \
    --output results/dendritic_metrics.json
```

**Output:** JSON files with all metrics

### 10. Generate Comparison Report

```bash
python experiments/compare_models.py
```

**Output:**
- `results/comparison_report.txt` - Text summary
- `results/metrics_comparison.csv` - CSV table
- `results/plots/` - All visualizations
  - training_curves.png
  - confusion_matrices.png
  - per_class_accuracy.png
  - efficiency_comparison.png
  - radar_comparison.png

### 11. View Results

```bash
# View text report
cat results/comparison_report.txt

# Or open in editor
open results/comparison_report.txt  # Mac
# xdg-open results/comparison_report.txt  # Linux
# start results/comparison_report.txt  # Windows

# View plots
open results/plots/  # Opens folder
```

---

## Quick Test (No Training)

Want to test the code without waiting for training?

```bash
# Test data loading
python utils/data_loader.py

# Test model creation
python models/baseline_eegnet.py
python models/dendritic_eegnet.py
```

---

## Troubleshooting Quick Fixes

### Problem: `ModuleNotFoundError: No module named 'mne'`
```bash
pip install -r requirements.txt
```

### Problem: `CUDA out of memory`
Edit `config.py`:
```python
TRAINING_CONFIG['batch_size'] = 32  # Instead of 64
```

### Problem: `Permission denied` on download
```bash
chmod +x utils/download_data.py
```

### Problem: W&B not logging
```bash
wandb login
# Or set in .env: WANDB_API_KEY=your_key
```

### Problem: `No such file or directory: data/processed`
```bash
# Make sure you ran preprocessing:
python utils/preprocess_data.py --num_subjects 10
```

---

## What to Expect (10 Subjects)

### Training Time
- Baseline: 20-40 minutes
- Dendritic: 20-40 minutes
- Total: ~1 hour

### Performance
- Accuracy: 60-75% (both models)
- Improvement: May be small with only 10 subjects
- **Note:** Use 109 subjects for competition!

### Disk Usage
- Raw data (10 subjects): ~150 MB
- Processed data: ~50 MB
- Model checkpoints: ~1 MB each
- Total: ~250 MB

---

## Next Steps

### For Testing
✅ You're done! Review the results and understand the code.

### For Competition
1. **Scale up to full dataset**
   ```bash
   python utils/download_data.py --num_subjects 109
   python utils/preprocess_data.py --num_subjects 109
   ```

2. **Retrain models** (will take 3-6 hours each)

3. **Run W&B hyperparameter sweep**

4. **Write case study** (use SUBMISSION_GUIDE.md template)

5. **Submit to hackathon!**

---

## Useful Commands

```bash
# Check GPU availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Monitor training (in separate terminal)
watch -n 2 ls -lh results/checkpoints/baseline/

# View W&B dashboard
wandb dashboard  # Opens browser

# Clean up for fresh start
rm -rf results/checkpoints/* results/plots/*
```

---

## File Structure After Quick Start

```
hackathon1.0/
├── data/
│   ├── physionet/           # ~150 MB of .edf files
│   └── processed/           # .npy arrays ready for training
├── results/
│   ├── checkpoints/
│   │   ├── baseline/best_model.pth
│   │   └── dendritic/best_model.pth
│   ├── plots/               # All comparison visualizations
│   ├── baseline_metrics.json
│   ├── dendritic_metrics.json
│   └── comparison_report.txt
└── wandb/                   # W&B run logs
```

---

## Need Help?

1. **Check MANUAL.md** for detailed explanations
2. **Check SUBMISSION_GUIDE.md** for hackathon-specific help
3. **GitHub Issues** on PerforatedAI repo
4. **Discord** - Perforated AI community

---

**You're all set! Happy training!** 🚀🧠
