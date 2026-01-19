# 📤 Hackathon Submission Guide

Complete guide for submitting your project to the Dendritic Optimization Hackathon.

## 📋 Submission Requirements

Based on the hackathon guidelines, you need to submit:

1. ✅ **One-page case study** (matching other case studies)
2. ✅ **GitHub PR** to PerforatedAI repo (if using open source data)
3. ✅ **W&B Sweep report** (bonus points)
4. ✅ **Code that reproduces results**

---

## 1. Prepare Your Results

### 1.1 Train on Full Dataset

```bash
# Download full dataset (109 subjects)
python utils/download_data.py --num_subjects 109

# Preprocess all data
python utils/preprocess_data.py --num_subjects 109

# Train both models
python experiments/train_baseline.py
python experiments/train_dendritic.py
```

**Important:** Use the same random seed for reproducibility!

### 1.2 Generate Complete Evaluation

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

# Create comparison report
python experiments/compare_models.py
```

### 1.3 Check Your Results

**Minimum requirements for good submission:**
- ✅ Dendritic accuracy > Baseline accuracy
- ✅ Clear improvement in at least 2 metrics (accuracy, parameters, speed)
- ✅ All plots generated successfully
- ✅ W&B run completed with logs

---

## 2. Create Case Study (1-Page)

### Template

Create file: `case_study.md`

```markdown
# EEG Motor Imagery BCI with Dendritic Optimization

**Team:** [Your Team Name with "Perforated"]
**Authors:** [Your Names]
**Date:** [Submission Date]

## Problem Statement

Brain-Computer Interfaces (BCIs) for motor imagery suffer from two critical limitations:
1. **Accuracy**: Insufficient classification performance for reliable control
2. **Deployment**: High computational requirements prevent edge deployment

Current EEGNet models require powerful workstations, limiting accessibility for paralyzed patients who need portable assistive devices.

## Approach

We applied Dendritic Optimization to EEGNet architecture using:
- **Dataset**: PhysioNet Motor Imagery (109 subjects, 4 tasks)
- **Model**: EEGNet with dendritic layers replacing final classifier
- **Dendritic Features**: 10 segments with context-gated activation
- **Training**: Adam optimizer, 200 epochs, early stopping

## Results

### Performance Comparison

| Metric | Traditional | Dendritic | Improvement |
|--------|------------|-----------|-------------|
| Test Accuracy | XX.X% | XX.X% | +X.X% |
| F1-Score | XX.X% | XX.X% | +X.X% |
| Parameters | X,XXX | X,XXX | -XX.X% |
| Inference Time | XX ms | XX ms | -XX.X% |
| Model Size | XX MB | XX MB | -XX.X% |

*Replace XX with your actual numbers from results/comparison_report.txt*

### Key Findings

1. **Accuracy Improvement**: Dendritic model achieved XX.X% accuracy, outperforming baseline by X.X percentage points
2. **Parameter Efficiency**: XX% fewer parameters enable deployment on Raspberry Pi 4
3. **Real-time Performance**: XX ms inference time enables responsive BCI control
4. **Generalization**: Consistent improvements across all 4 motor imagery tasks

[Insert confusion matrix images from results/plots/]

## Impact

### Immediate Applications
- **Assistive Devices**: Enables thought-controlled wheelchairs on portable hardware
- **Communication**: ALS patients can use low-cost BCI systems
- **Prosthetics**: Real-time motor imagery control with minimal latency

### Business Value
- **Hardware Cost**: $2,000 workstation → $50 Raspberry Pi (40x reduction)
- **Power Efficiency**: Lower energy consumption extends battery life
- **Scalability**: Edge deployment enables wider accessibility

### Broader Implications
This demonstrates dendritic optimization's effectiveness for biosignal processing. Potential extensions:
- Other EEG tasks (seizure detection, sleep staging)
- EMG-based prosthetic control
- ECG analysis on wearable devices

## Technical Innovation

The dendritic layer implements biological computation principles:
- **Context Gates**: Dynamically activate relevant dendritic segments
- **Sparse Processing**: Not all segments process every input
- **Adaptive Learning**: Different segments specialize for different patterns

This biological inspiration leads to more efficient learning than traditional fully-connected layers.

## Reproducibility

- **Code**: [GitHub Repository Link]
- **W&B**: [Weights & Biases Report Link]
- **Checkpoints**: [Model weights location]
- **Random Seed**: 42 (for exact reproduction)

## Conclusion

Dendritic optimization transforms EEG-based BCIs from laboratory curiosities to practical assistive technologies. By achieving higher accuracy with dramatically fewer parameters, we enable affordable, portable brain-computer interfaces that can improve millions of lives.

**Next Steps**: Deploy on Raspberry Pi hardware and conduct real-world user testing.

---

*Submitted to Dendritic Optimization Hackathon - [Date]*
```

### Writing Tips

1. **Be Specific**: Use exact numbers from your results
2. **Show Impact**: Connect technical improvements to real-world benefits
3. **Include Visuals**: Embed 1-2 key plots (confusion matrices, comparison chart)
4. **Stay Concise**: One page max, every word counts
5. **Proofread**: Check grammar, numbers, and formatting

---

## 3. Prepare GitHub PR

### 3.1 Fork PerforatedAI Repository

```bash
# Fork on GitHub: https://github.com/PerforatedAI/PerforatedAI

# Clone your fork
git clone https://github.com/YOUR_USERNAME/PerforatedAI.git
cd PerforatedAI
```

### 3.2 Add Your Example

```bash
# Create directory for your project
mkdir -p Examples/eeg_motor_imagery_bci

# Copy necessary files
cp /path/to/hackathon1.0/models/dendritic_eegnet.py Examples/eeg_motor_imagery_bci/
cp /path/to/hackathon1.0/experiments/train_dendritic.py Examples/eeg_motor_imagery_bci/
cp /path/to/hackathon1.0/case_study.md Examples/eeg_motor_imagery_bci/README.md
cp /path/to/hackathon1.0/requirements.txt Examples/eeg_motor_imagery_bci/
```

### 3.3 Create PR

```bash
# Create branch
git checkout -b hackathon/eeg-bci-perforated-team

# Add files
git add Examples/eeg_motor_imagery_bci/

# Commit
git commit -m "Add EEG Motor Imagery BCI with Dendritic Optimization

- PhysioNet dataset with 109 subjects
- Achieved XX.X% accuracy (XX% improvement over baseline)
- XX% parameter reduction for edge deployment
- Submitted for Dendritic Optimization Hackathon"

# Push
git push origin hackathon/eeg-bci-perforated-team
```

**Then:**
1. Go to GitHub and create Pull Request
2. Title: "Hackathon: EEG Motor Imagery BCI - [Your Team]"
3. Description: Link to case study, W&B report, results summary
4. Tag with `hackathon` label

### 3.4 PR Checklist

- [ ] Code runs without errors
- [ ] requirements.txt included
- [ ] README.md with setup instructions
- [ ] Results summary in PR description
- [ ] W&B report link included
- [ ] Team name includes "Perforated"

---

## 4. Create W&B Sweep Report

### 4.1 Run Hyperparameter Sweep

```python
# Create sweep configuration
import wandb

sweep_config = {
    'method': 'bayes',
    'metric': {'name': 'val_accuracy', 'goal': 'maximize'},
    'parameters': {
        'learning_rate': {'min': 0.0001, 'max': 0.01},
        'num_segments': {'values': [5, 10, 15, 20]},
        'dropout_rate': {'min': 0.3, 'max': 0.7},
    }
}

sweep_id = wandb.sweep(sweep_config, project='eeg-dendritic-bci')
wandb.agent(sweep_id, function=train_function, count=20)
```

### 4.2 Create Report

1. Go to W&B project dashboard
2. Select "Reports" tab
3. Create new report
4. Add sections:
   - **Overview**: Project description
   - **Hyperparameter Sweep**: Parallel coordinates plot
   - **Best Configuration**: Table with top 5 runs
   - **Impact of Dendrites**: Bar chart comparing dendritic vs baseline
   - **Conclusions**: Key findings

5. Make report public
6. Copy shareable link

**Report should show:**
- Sweep exploration of dendritic parameters
- Comparison with baseline (without dendrites)
- Best hyperparameters found
- Training curves of best run

---

## 5. Final Submission Checklist

### Before Submitting

- [ ] **Run on full dataset** (109 subjects, not just 10)
- [ ] **All visualizations generated** (check results/plots/)
- [ ] **Comparison report complete** (results/comparison_report.txt)
- [ ] **Case study written** (1 page, all numbers filled in)
- [ ] **W&B report created** (public, shareable link)
- [ ] **GitHub PR submitted** (to PerforatedAI repo)
- [ ] **Team name includes "Perforated"** (hackathon requirement)
- [ ] **Code runs successfully** (test on fresh clone)
- [ ] **Random seed set** (for reproducibility)
- [ ] **Results validated** (dendritic actually better than baseline!)

### Submission Package

**Upload to hackathon platform:**

1. **case_study.md** or PDF export
2. **comparison_report.txt** or PDF with all metrics
3. **plots/** folder with all visualizations
4. **GitHub PR link**
5. **W&B report link**
6. **checkpoints/** (if size allows) or Hugging Face model link

---

## 6. Scoring Optimization

Based on hackathon rubric:

### 1. Project Prevalence (High Impact)

**Your Story:**
> "Motor imagery BCIs enable paralyzed patients to control assistive devices. However, current systems require expensive workstations ($2,000+) limiting accessibility. Our dendritic-optimized model runs on a $50 Raspberry Pi while achieving higher accuracy, democratizing BCI technology for millions."

**Evidence:**
- PhysioNet is widely used benchmark
- Motor imagery has clear medical applications
- Edge deployment enables real-world impact

### 2. Quality of Optimization (Clear Metrics)

**Highlight:**
- Accuracy improvement: +X.X% → Better BCI control
- Parameter reduction: -XX% → Edge device deployment
- Speed improvement: -XX% → Real-time responsiveness
- Data efficiency: Same accuracy with less calibration data

**Show in plots:**
- Side-by-side confusion matrices
- Training convergence comparison
- Efficiency metrics bar charts

### 3. Narrative Clarity (Tell the Story)

**Structure:**
1. **Problem**: Patients need portable BCIs
2. **Challenge**: High computational requirements
3. **Solution**: Dendritic optimization
4. **Results**: Concrete improvements
5. **Impact**: Real-world deployment enabled

**Make it visual:**
- Use plots to show improvements
- Table for quick scan of numbers
- Diagram showing deployment scenario

### 4. Bonus Points

**Opportunities:**
- ✅ **W&B Sweep**: Comprehensive hyperparameter report
- ✅ **Business Case**: Cost analysis (workstation vs Raspberry Pi)
- ✅ **Code Quality**: Clean, documented, reproducible
- ⭐ **Deploy Demo**: Actually run on Raspberry Pi (if you have one!)
- ⭐ **Video Demo**: Screen record showing model performance

---

## 7. Common Mistakes to Avoid

❌ **Submitting with only 10 subjects** → Use all 109 for competition
❌ **No comparison with baseline** → Must show traditional vs dendritic
❌ **Missing team name "Perforated"** → Hackathon requirement
❌ **Broken reproduction** → Test on fresh environment
❌ **Generic case study** → Be specific with your numbers
❌ **Private W&B report** → Make it public/shareable
❌ **No PR to PerforatedAI** → Required for open source projects
❌ **Forgetting random seed** → Affects reproducibility

---

## 8. Timeline Suggestion

**1 Week Before Deadline:**

- **Day 1-2**: Download and preprocess full dataset (109 subjects)
- **Day 3**: Train baseline model
- **Day 4**: Train dendritic model
- **Day 5**: Run evaluations, generate plots, W&B sweep
- **Day 6**: Write case study, prepare PR
- **Day 7**: Review, test reproduction, submit!

**Need Help?**
- Discord: Ask on Perforated AI Discord
- LinkedIn: Contact founder (see hackathon PDF)
- GitHub Issues: Check PerforatedAI repo

---

## 9. After Submission

### What Judges Look For

1. **Does it run?** Test reproduction from your PR
2. **Clear improvement?** Dendritic vs baseline comparison
3. **Real impact?** Application story makes sense
4. **Good documentation?** Easy to understand and reproduce

### Follow-Up

- Monitor PR for reviewer comments
- Be ready to answer questions
- Consider joining Perforated AI community

---

**Good luck with your submission! You've built something that can genuinely help people.** 🚀🧠

---

**Questions? Check:**
- MANUAL.md for technical details
- README.md for project overview
- Hackathon Discord for realtime help
