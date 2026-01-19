#!/bin/bash

# Complete pipeline script for EEG BCI Dendritic Optimization
# This script runs the entire workflow from data download to comparison

set -e  # Exit on error

echo "======================================================================"
echo "EEG BCI DENDRITIC OPTIMIZATION - COMPLETE PIPELINE"
echo "======================================================================"
echo ""

# Configuration
NUM_SUBJECTS=${1:-10}  # Default to 10 subjects, pass 109 for full dataset
echo "📊 Configuration:"
echo "   Subjects: $NUM_SUBJECTS"
echo "   Project: hackathon1.0"
echo ""

# Step 1: Download Data
echo "======================================================================"
echo "STEP 1: DOWNLOADING DATA"
echo "======================================================================"
python utils/download_data.py --num_subjects $NUM_SUBJECTS
echo ""

# Step 2: Preprocess Data
echo "======================================================================"
echo "STEP 2: PREPROCESSING DATA"
echo "======================================================================"
python utils/preprocess_data.py --num_subjects $NUM_SUBJECTS
echo ""

# Step 3: Train Baseline Model
echo "======================================================================"
echo "STEP 3: TRAINING BASELINE MODEL"
echo "======================================================================"
python experiments/train_baseline.py
echo ""

# Step 4: Train Dendritic Model
echo "======================================================================"
echo "STEP 4: TRAINING DENDRITIC MODEL"
echo "======================================================================"
python experiments/train_dendritic.py
echo ""

# Step 5: Evaluate Baseline
echo "======================================================================"
echo "STEP 5: EVALUATING BASELINE MODEL"
echo "======================================================================"
python experiments/evaluate.py \
    --model_type baseline \
    --checkpoint results/checkpoints/baseline/best_model.pth \
    --output results/baseline_metrics.json
echo ""

# Step 6: Evaluate Dendritic
echo "======================================================================"
echo "STEP 6: EVALUATING DENDRITIC MODEL"
echo "======================================================================"
python experiments/evaluate.py \
    --model_type dendritic \
    --checkpoint results/checkpoints/dendritic/best_model.pth \
    --output results/dendritic_metrics.json
echo ""

# Step 7: Compare Models
echo "======================================================================"
echo "STEP 7: GENERATING COMPARISON REPORT"
echo "======================================================================"
python experiments/compare_models.py
echo ""

# Summary
echo "======================================================================"
echo "✅ PIPELINE COMPLETE!"
echo "======================================================================"
echo ""
echo "📁 Results saved to:"
echo "   - results/comparison_report.txt"
echo "   - results/metrics_comparison.csv"
echo "   - results/plots/"
echo ""
echo "📊 View results:"
echo "   cat results/comparison_report.txt"
echo "   open results/plots/"
echo ""
echo "🎉 Ready for hackathon submission!"
echo "   See docs/SUBMISSION_GUIDE.md for next steps"
echo ""
