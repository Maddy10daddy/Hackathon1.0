#!/bin/bash
# Complete evaluation commands - Copy and paste these!

echo "🔍 Evaluating Baseline Model..."
python experiments/evaluate.py \
    --model_type baseline \
    --checkpoint results/checkpoints/baseline/best_model.pth \
    --output results/baseline_metrics.json

echo ""
echo "✅ Baseline evaluation complete!"
echo ""
echo "🔍 Evaluating Dendritic Model..."
python experiments/evaluate.py \
    --model_type dendritic \
    --checkpoint results/checkpoints/dendritic/best_model.pth \
    --output results/dendritic_metrics.json

echo ""
echo "✅ Dendritic evaluation complete!"
echo ""
echo "📊 Generating comparison report..."
python experiments/compare_models.py

echo ""
echo "✅ All evaluations complete!"
echo "📄 View results:"
echo "   cat results/comparison_report.txt"
echo "   open results/plots/"
