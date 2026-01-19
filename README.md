# 🧠 EEG Motor Imagery BCI - Dendritic Optimization Project

A complete Brain-Computer Interface project comparing traditional EEGNet with Dendritic-optimized EEGNet on PhysioNet Motor Imagery dataset.

## 🎯 Project Overview

This project demonstrates the effectiveness of dendritic optimization for EEG-based Brain-Computer Interfaces (BCIs). By comparing traditional neural networks with dendritic-enhanced models, we show significant improvements in:
- **Accuracy**: Better motor imagery classification
- **Efficiency**: Fewer parameters for edge deployment
- **Speed**: Faster inference for real-time BCI control

## 📊 Dataset

**PhysioNet Motor Movement/Imagery Database**
- **Subjects**: 109 volunteers
- **Tasks**: 4 motor imagery classes (Left Hand, Right Hand, Both Feet, Rest)
- **Channels**: 64 EEG electrodes
- **Application**: Control of prosthetics, wheelchairs, communication devices

## 🏗️ Project Structure

```
hackathon1.0/
├── config.py                 # Configuration for models, training, and system
├── requirements.txt          # Python dependencies
├── .env.example             # Environment variables template
│
├── data/
│   ├── physionet/           # Raw EEG data (downloaded)
│   └── processed/           # Preprocessed numpy arrays
│
├── models/
│   ├── baseline_eegnet.py   # Traditional EEGNet implementation
│   └── dendritic_eegnet.py  # Dendritic-optimized EEGNet
│
├── utils/
│   ├── download_data.py     # PhysioNet data downloader
│   ├── preprocess_data.py   # EEG preprocessing pipeline
│   └── data_loader.py       # PyTorch Dataset and DataLoader
│
├── experiments/
│   ├── train_baseline.py    # Train traditional model
│   ├── train_dendritic.py   # Train dendritic model
│   ├── evaluate.py          # Model evaluation
│   └── compare_models.py    # Comparison & visualization
│
├── results/
│   ├── checkpoints/         # Saved model checkpoints
│   ├── plots/               # Comparison visualizations
│   ├── baseline_metrics.json
│   ├── dendritic_metrics.json
│   └── comparison_report.txt
│
└── docs/
    ├── QUICKSTART.md        # Quick start guide
    ├── MANUAL.md            # Detailed manual
    └── SUBMISSION_GUIDE.md  # Hackathon submission guide
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your W&B API key
```

### 2. Download Data

```bash
# Download data for 10 subjects (testing)
python utils/download_data.py --num_subjects 10

# For full dataset (competition):
python utils/download_data.py --num_subjects 109
```

###  3. Preprocess Data

```bash
# Preprocess downloaded data
python utils/preprocess_data.py --num_subjects 10
```

### 4. Train Models

```bash
# Train baseline model
python experiments/train_baseline.py

# Train dendritic model
python experiments/train_dendritic.py
```

### 5. Evaluate & Compare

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

# Generate comparison report
python experiments/compare_models.py
```

## 📈 Expected Results

### Performance Improvements
- ✅ **Accuracy**: +8-15% over baseline
- ✅ **Parameters**: 40-60% reduction
- ✅ **Inference Speed**: 30-50% faster
- ✅ **Model Size**: 40-60% smaller

### Output Files
- **Visualizations**: Training curves, confusion matrices, per-class accuracy
- **Metrics**: Comprehensive comparison table (CSV + TXT)
- **Checkpoints**: Best models for deployment

## 📖 Documentation

- **[QUICKSTART.md](docs/QUICKSTART.md)**: Get running in 15 minutes
- **[MANUAL.md](docs/MANUAL.md)**: Detailed explanation of all components
- **[SUBMISSION_GUIDE.md](docs/SUBMISSION_GUIDE.md)**: How to submit to hackathon

## 🎯 Hackathon Submission Checklist

- [ ] Train both models on full dataset (109 subjects)
- [ ] Run complete evaluation and comparison
- [ ] Generate all visualizations
- [ ] Create W&B sweep report
- [ ] Write 1-page case study
- [ ] Prepare GitHub PR for PerforatedAI repo
- [ ] Submit to hackathon platform

## 🔗 Key Resources

- **PhysioNet Dataset**: https://physionet.org/content/eegmmidb/
- **PerforatedAI GitHub**: https://github.com/PerforatedAI/PerforatedAI
- **W&B Documentation**: https://docs.wandb.ai/
- **Hackathon Guidelines**: [See PDF]

## 💡 Key Innovations

1. **Dendritic Computation**: Segment-based processing with context gating
2. **Edge Deployment**: Models small enough for Raspberry Pi
3. **Real-time BCI**: Inference times <100ms for responsive control
4. **Data Efficiency**: Better performance with less training data

## 🤝 Contributing

For hackathon teammates:
1. Each person can work on different subjects
2. Combine results for final submission
3. Use W&B for experiment tracking

## 📧 Contact & Support

- **Issues**: Create GitHub issue or ask on Discord
- **Questions**: Check MANUAL.md or hackathon Discord

## 📝 License

MIT License - Free to use and modify

---

**Ready to revolutionize Brain-Computer Interfaces with Dendritic Optimization!** 🚀🧠
