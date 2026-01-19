#!/bin/bash
# Retrain both models with class weighting fix

echo "🔄 Retraining models with class imbalance fix..."
echo ""

# Clear old checkpoints
echo "🗑️  Removing old checkpoints..."
rm -rf results/checkpoints/baseline/*
rm -rf results/checkpoints/dendritic/*

echo ""
echo "🏋️  Training baseline model (with class weights)..."
python experiments/train_baseline.py

echo ""
echo "🏋️  Training dendritic model (with class weights)..."
python experiments/train_dendritic.py

echo ""
echo "✅ Retraining complete!"
echo ""
echo "📊 Now run evaluation:"
echo "   ./evaluate_all.sh"
