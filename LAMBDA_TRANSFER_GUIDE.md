# Server-to-Server Transfer Guide - Lambda Labs Multi-GPU

## 🚀 Complete Workflow: Remote Server → Lambda Labs Multi-GPU Instance

This guide shows you how to transfer your 137GB .npz file directly from your remote SSH server to a new Lambda Labs multi-GPU instance.

---

## 📋 Prerequisites

1. **Lambda Labs multi-GPU instance running** (8x A100 recommended)
2. **SSH access to your remote server** (where the 137GB file is stored)
3. **SSH key for Lambda Labs** (trinsrv2_key)

---

## 🔄 Step-by-Step Workflow

### Step 1: Launch Lambda Labs Multi-GPU Instance
```bash
# In Lambda Labs dashboard:
# - Select: 8x A100 (40GB) or 4x A100 (80GB) 
# - Memory: 400GB+ RAM recommended
# - Note the instance IP address (e.g., 198.52.81.123)
```

### Step 2: SSH to Your Remote Server
```bash
# Connect to your remote server where the 137GB file is stored
ssh your_remote_server
```

### Step 3: Verify Your Files on Remote Server
```bash
# Check your .npz file location and size
ls -lh /path/to/your/137GB_file.npz

# Make sure you have the latest code
cd /path/to/THESIS_PANK_DEV
git pull origin main
```

### Step 4: Upload Code + Transfer Dataset (From Remote Server)
```bash
# From your remote server, run the upload script with new Lambda IP:
./upload_to_lambda_custom.sh NEW_LAMBDA_IP /path/to/your/137GB_file.npz

# Example:
./upload_to_lambda_custom.sh 198.52.81.123 /path/to/combined_features.npz
```

**What this does:**
- ✅ Tests connection to your new Lambda Labs instance
- ✅ Detects GPU configuration (hopefully 4-8 GPUs!)
- ✅ Uploads all multi-GPU clustering code
- ✅ Transfers your 137GB file directly server-to-server
- ✅ Verifies file integrity after transfer

### Step 5: SSH to Lambda Labs Instance
```bash
# Connect to your new Lambda Labs instance
ssh -i /path/to/trinsrv2_key ubuntu@NEW_LAMBDA_IP

# Example:
ssh -i ~/.ssh/trinsrv2_key ubuntu@198.52.81.123
```

### Step 6: One-Time Setup (On Lambda Labs)
```bash
# Install RAPIDS + Dask-CUDA for multi-GPU clustering
./lambda_setup.sh

# This installs:
# - RAPIDS cuML + Dask-CUDA
# - Multi-GPU dependencies
# - Activation scripts
```

### Step 7: Test Multi-GPU Setup
```bash
# Test that everything works with your dataset
python quick_test.py --npz-file your_file.npz

# This will:
# - Test GPU libraries
# - Count available GPUs  
# - Test multi-GPU cluster creation
# - Validate your .npz file
# - Estimate clustering time and cost
```

### Step 8: Run Multi-GPU Clustering
```bash
# Activate the GPU environment
source activate_gpu_env.sh

# Run multi-GPU clustering on your full 137GB dataset
python lambda_labs_clustering.py --npz-file your_file.npz --multi-gpu --chunk-size-gb 25

# For your 137GB dataset, this should:
# - Process ALL cells (no sampling!)
# - Use 4-8 GPUs in parallel
# - Complete in ~2-3 hours
# - Cost ~$25-35 total
```

---

## 💡 Pro Tips for Server-to-Server Transfer

### Optimize Transfer Speed
```bash
# If the initial transfer is slow, use these rsync optimizations:
rsync -avz --progress --partial --inplace \
      --compress-level=1 \
      -e "ssh -i ~/.ssh/trinsrv2_key -o Compression=no" \
      /path/to/your_file.npz ubuntu@LAMBDA_IP:~/
```

### Monitor Transfer Progress
```bash
# The script shows progress, but you can also monitor manually:
watch -n 2 "ssh -i ~/.ssh/trinsrv2_key ubuntu@LAMBDA_IP 'ls -lh *.npz'"
```

### Use Screen/Tmux for Large Transfers
```bash
# Start a screen session before large transfers
screen -S lambda_transfer
./upload_to_lambda_custom.sh LAMBDA_IP /path/to/file.npz
# Ctrl+A, D to detach
# screen -r lambda_transfer to reattach
```

---

## 🔧 Troubleshooting

### SSH Key Issues
```bash
# Make sure key permissions are correct
chmod 600 ~/.ssh/trinsrv2_key

# Test manual connection
ssh -i ~/.ssh/trinsrv2_key ubuntu@LAMBDA_IP
```

### Transfer Interrupted
```bash
# Resume an interrupted transfer
rsync -avz --progress --partial \
      -e "ssh -i ~/.ssh/trinsrv2_key" \
      /path/to/your_file.npz ubuntu@LAMBDA_IP:~/
```

### GPU Detection Issues
```bash
# On Lambda Labs instance, verify GPU count
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

---

## 📊 Expected Performance (137GB Dataset)

| Instance Type | GPUs | RAM | Transfer Time | Clustering Time | Total Cost |
|---------------|------|-----|---------------|-----------------|------------|
| 8x A100 (40GB) | 8 | 400GB | ~23 min | ~2 hours | ~$25 |
| 4x A100 (80GB) | 4 | 200GB | ~23 min | ~3 hours | ~$30 |
| 2x A100 (80GB) | 2 | 100GB | ~23 min | ~4 hours | ~$35 |

**Transfer time assumes ~100 MB/s server-to-server bandwidth**

---

## 🎯 Quick Commands Summary

```bash
# 1. On remote server - upload everything
./upload_to_lambda_custom.sh LAMBDA_IP /path/to/file.npz

# 2. On Lambda Labs - setup
ssh -i ~/.ssh/trinsrv2_key ubuntu@LAMBDA_IP
./lambda_setup.sh

# 3. Test
python quick_test.py --npz-file your_file.npz

# 4. Run clustering  
source activate_gpu_env.sh
python lambda_labs_clustering.py --npz-file your_file.npz --multi-gpu
```

---

## ✅ Success Indicators

You'll know everything is working when:
- ✅ Upload script shows "Multi-GPU configuration detected!"
- ✅ quick_test.py reports "FULL MULTI-GPU SETUP READY!"
- ✅ Clustering starts with "Using Multi-GPU mode with X GPUs"
- ✅ nvidia-smi shows activity across all GPUs during clustering

---

**Ready to process your entire 137GB dataset without sampling! 🚀** 