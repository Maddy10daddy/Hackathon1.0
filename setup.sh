#!/bin/bash

# Setup script for EEG BCI project
# This will properly install all dependencies in the virtual environment

set -e

echo "======================================================================"
echo "EEG BCI PROJECT - SETUP SCRIPT"
echo "======================================================================"
echo ""

cd "$(dirname "$0")"

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
else
    echo "✓ Virtual environment already exists"
fi

echo ""
echo "📥 Installing dependencies..."
echo "This may take 5-10 minutes depending on your internet connection"
echo ""

# Activate and install with longer timeout
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install in batches with timeout
echo "Installing core packages (PyTorch, NumPy, etc.)..."
pip install --timeout 300 torch torchvision numpy scipy pandas scikit-learn

echo ""
echo "Installing EEG and visualization packages..."
pip install --timeout 300 mne matplotlib seaborn plotly

echo ""
echo "Installing experiment tracking and utilities..."
pip install --timeout 300 wandb tqdm pyyaml python-dotenv pypdf

echo ""
echo "======================================================================"
echo "✅ INSTALLATION COMPLETE!"
echo "======================================================================"
echo ""
echo "📝 To activate the environment, run:"
echo "   source venv/bin/activate"
echo ""
echo "🧪 To test the installation, run:"
echo "   source venv/bin/activate"
echo "   python -c 'import torch, mne, wandb; print(\"All packages ready!\")'"
echo ""
