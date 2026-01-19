# ✅ Installation Issue - FIXED!

## 🔍 **What Happened**

You encountered a **timeout error** when installing packages because:
1. Your internet connection was slow/unstable
2. Pip was trying to download large packages (PyTorch = 74MB) all at once
3. The download timed out before completing

## ✅ **What I Fixed**

I created a **setup script** that:
- ✅ Installs packages in **smaller batches** to avoid timeouts
- ✅ Uses **300-second timeout** instead of default
- ✅ Properly activates the **virtual environment** 
- ✅ Shows progress for each batch

## 🚀 **How to Complete Setup**

### Run this ONE command:

```bash
cd /Users/anantrajput/Desktop/hackathon1.0
./setup.sh
```

**This will:**
1. Create/verify virtual environment
2. Upgrade pip
3. Install PyTorch & core packages (batch 1)
4. Install MNE & visualization packages (batch 2)
5. Install W&B & utilities (batch 3)

**Time:** 5-10 minutes total

---

## 📋 **Alternative: Manual Installation** (If script doesn't work)

```bash
cd /Users/anantrajput/Desktop/hackathon1.0

# 1. Activate virtual environment
source venv/bin/activate

# 2. Upgrade pip
pip install --upgrade pip

# 3. Install in batches
pip install --timeout 300 torch torchvision numpy scipy pandas scikit-learn
pip install --timeout 300 mne matplotlib seaborn plotly
pip install --timeout 300 wandb tqdm pyyaml python-dotenv pypdf
```

---

## 🧪 **Verify Installation**

After setup completes, test it:

```bash
source venv/bin/activate
python -c "import torch, mne, wandb; print('✅ All packages ready!')"
```

**Expected output:**
```
✅ All packages ready!
```

---

## 💡 **About the W&B Error**

The `wandb: command not found` error happened because:
- W&B wasn't installed yet (due to the timeout)
- Now it will be installed by the setup script
- You don't need to run `wandb login` until AFTER installation completes

---

## 📝 **Next Steps After Installation**

Once setup.sh completes successfully:

### 1. Test the models (no data needed):
```bash
source venv/bin/activate
python models/baseline_eegnet.py
python models/dendritic_eegnet.py
```

### 2. (Optional) Set up W&B:
```bash
wandb login
# Enter your API key from: https://wandb.ai/authorize
```

### 3. Download data and start training:
```bash
python utils/download_data.py --num_subjects 10
python utils/preprocess_data.py --num_subjects 10
python experiments/train_baseline.py
```

---

## 🆘 **If Setup Script Still Fails**

### Check your internet connection:
```bash
ping google.com
```

### Try installing just PyTorch first:
```bash
source venv/bin/activate
pip install --timeout 600 torch  # Even longer timeout
```

### Or use a different network:
- Try mobile hotspot
- Try different WiFi
- Try later when network is less congested

---

## ✅ **Summary**

**Problem:** Pip timeout during package download  
**Solution:** Batched installation with longer timeout  
**Action:** Run `./setup.sh` from project directory  
**Result:** All dependencies properly installed in virtual environment  

---

**Run the setup script and you'll be ready to go!** 🚀
