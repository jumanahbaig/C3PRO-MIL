# Multi-GPU Clustering Guide - Lambda Labs

## 🚀 Complete Multi-GPU Clustering for Large Datasets (No Sampling Required!)

This guide shows you how to perform clustering on **entire large datasets** (100GB+) using multi-GPU acceleration with Dask + cuML on Lambda Labs.

**✅ No sampling required - processes your complete 137GB dataset**  
**✅ Distributed GPU computing across 4-8 GPUs**  
**✅ Memory-efficient chunked processing**  
**✅ Automatic fallback to single GPU if needed**

---

## 🎯 Quick Start (5 Steps)

### 1. Launch Multi-GPU Instance
**Recommended for 137GB dataset:**
- **8x A100 (40GB each)** = 320GB total GPU memory
- **400GB+ system RAM**
- **Cost**: ~$8-12/hour (but only need 2-3 hours = $16-36 total)

### 2. Upload Files + Setup
```bash
# Upload all files to your instance
./upload_to_lambda.sh YOUR_LAMBDA_IP your_137gb_file.npz

# Setup multi-GPU environment (once)
ssh ubuntu@YOUR_LAMBDA_IP
./lambda_setup.sh  # ~15 minutes
```

### 3. Test Setup
```bash
source activate_gpu_env.sh
python test_multi_gpu.py           # Test multi-GPU capabilities
python quick_test.py --npz-file your_file.npz  # Test your data
```

### 4. Run Multi-GPU Clustering
```bash
# Full dataset clustering (no sampling!)
python lambda_labs_clustering.py \
    --npz-file your_137gb_file.npz \
    --multi-gpu \
    --chunk-size-gb 25 \
    --k 40
```

### 5. Download Results
```bash
# From your local machine
scp -r ubuntu@YOUR_LAMBDA_IP:~/lambda_clustering_results/ ./
```

**Expected Performance for 137GB Dataset:**
- **Loading**: 20-30 minutes
- **Multi-GPU UMAP**: 60-90 minutes  
- **Multi-GPU Clustering**: 20-40 minutes
- **Total**: 2-3 hours, **no sampling**, full dataset

---

## 🏗️ Instance Recommendations

| Dataset Size | Instance | GPUs | RAM | Cost/hour | Total Cost |
|--------------|----------|------|-----|-----------|------------|
| **137GB (Your case)** | **8x A100** | **8x 40GB** | **400GB** | **~$10** | **$20-30** |
| 50-100GB | 4x A100 | 4x 40GB | 200GB | ~$6 | $12-18 |
| 20-50GB | 2x A100 | 2x 40GB | 100GB | ~$3 | $6-12 |
| <20GB | 1x A100 | 1x 40GB | 50GB | ~$1.5 | $3-6 |

---

## 📊 Multi-GPU Architecture

### How It Works
```
📂 137GB .npz file
    ↓
🔄 Load into 25GB chunks
    ↓
🚀 Distribute across 8 GPUs
    ↓
🧮 Parallel UMAP processing
    ↓
🎯 Distributed K-means clustering
    ↓
📋 Merge results (full dataset)
```

### Memory Management
- **System RAM**: Loads full dataset (137GB)
- **GPU Memory**: Processes in chunks (25GB each)
- **Network**: Coordinates between GPUs
- **Result**: Complete clustering without sampling

---

## 🔧 Command Options

### Basic Usage
```bash
# Auto-detect mode (recommended)
python lambda_labs_clustering.py --npz-file your_file.npz

# Force multi-GPU mode
python lambda_labs_clustering.py --npz-file your_file.npz --multi-gpu
```

### Advanced Options
```bash
python lambda_labs_clustering.py \
    --npz-file your_137gb_file.npz \
    --multi-gpu \                           # Force multi-GPU
    --k 40 \                               # Number of clusters
    --chunk-size-gb 25 \                   # GPU memory chunks
    --output-dir my_results \              # Output directory
    --skip-viz                             # Skip visualizations (faster)
```

### Parameters Explained
| Parameter | Default | Description |
|-----------|---------|-------------|
| `--multi-gpu` | Auto-detect | Force multi-GPU mode |
| `--k` | 40 | Number of clusters |
| `--chunk-size-gb` | 20 | GPU memory per chunk |
| `--single-gpu-fallback` | 5M | Max cells for single GPU |
| `--skip-viz` | False | Skip visualizations |

---

## 🧪 Testing & Validation

### 1. Test Multi-GPU Setup
```bash
python test_multi_gpu.py
```
**Expected Output:**
```
🧪 MULTI-GPU CLUSTERING TEST
✅ cuML 24.08
✅ Dask-CUDA available
✅ Found 8 GPU(s)
✅ Multi-GPU cluster created successfully
✅ FULL MULTI-GPU SETUP READY!
```

### 2. Test Your Data
```bash
python quick_test.py --npz-file your_137gb_file.npz
```
**Expected Output:**
```
✅ File loaded successfully in 45.2s
📊 Total cells: 35,234,567
📊 Features: 1024
📊 Data size: 137.1 GB
⏱️  Processing mode: Multi-GPU (8 GPUs)
⏱️  Total estimated time: ~165 minutes (2.8 hours)
💰 Estimated cost: ~$27.50
```

---

## 📁 Output Files

### Clustering Results
```
lambda_clustering_results/
├── clustering_results.csv       # Complete results with metadata
├── umap_embedding.csv          # 3D UMAP coordinates  
├── cluster_centers.csv         # Cluster centroids
├── clustering_metadata.json    # Performance metrics
├── umap_3d_clusters.png       # 3D visualization
└── cluster_distribution.png   # Cluster size analysis
```

### Enhanced Metadata
```json
{
  "timestamp": "2024-01-15 14:30:22",
  "total_cells": 35234567,
  "cells_clustered": 35234567,
  "n_clusters": 40,
  "processing_mode": "Multi-GPU Dask",
  "n_gpus_used": 8,
  "silhouette_score": 0.742,
  "clustering_time": 1245.6,
  "multi_gpu_used": true
}
```

---

## 🔍 Troubleshooting

### Common Issues

**1. "Multi-GPU libraries not available"**
```bash
# Check installation
conda list | grep dask-cuda
# If missing, reinstall
mamba install -c rapidsai dask-cuda -y
```

**2. "Cluster creation failed"**
```bash
# Check GPU memory
nvidia-smi
# Reduce chunk size
--chunk-size-gb 15
```

**3. "Out of memory during processing"**
```bash
# Reduce chunk size further
--chunk-size-gb 10
# Or reduce workers
# Edit script: n_workers=4 instead of 8
```

**4. "Slow upload/download"**
```bash
# Use compression
python convert_npz_to_float32.py --input file.npz --output file_compressed.npz
# Use rsync for resume
rsync -avz --progress file.npz ubuntu@IP:~/
```

### Fallback Modes

**If multi-GPU fails:**
1. **Single GPU with sampling** (automatic)
2. **CPU clustering** (very slow)
3. **Local processing** (if you have local GPU)

---

## 💡 Best Practices

### Performance Optimization
- **Chunk Size**: 20-30GB for A100 40GB GPUs
- **Worker Count**: 1 worker per GPU
- **Memory Limit**: Use 90% of GPU memory
- **Network**: TCP protocol for stability

### Cost Optimization
- **Pre-upload data** before starting instance
- **Use `screen` or `tmux`** for long processes
- **Monitor progress** with `nvidia-smi`
- **Terminate immediately** after downloading results

### Quality Assurance
- **Test with subset first** using `--single-gpu-fallback 1000000`
- **Compare metrics** across different k values
- **Validate results** with domain expertise
- **Save intermediate results** for recovery

---

## 🆚 Comparison: Multi-GPU vs Single GPU

| Aspect | Multi-GPU (8x A100) | Single GPU (1x A100) |
|--------|-------------------|---------------------|
| **Your 137GB Dataset** | ✅ Full dataset | ❌ Sampled to 5M cells |
| **Processing Time** | 2-3 hours | 1-2 hours (sampled) |
| **Cost** | $20-30 | $2-4 (but sampled) |
| **Scientific Value** | ✅ Complete analysis | ⚠️ Potentially biased |
| **Rare Cell Types** | ✅ Preserved | ❌ Potentially lost |
| **Statistical Power** | ✅ Maximum | ⚠️ Reduced |

**For research purposes, multi-GPU is strongly recommended for large datasets.**

---

## 🚀 Advanced Usage

### Custom Chunk Processing
```python
# For specialized requirements, modify the script:
# 1. Adjust chunk calculation
chunk_size_rows = int(chunk_size_bytes / (features.shape[1] * bytes_per_element))

# 2. Customize UMAP parameters
umap_reducer = cuUMAPDask(
    n_neighbors=30,      # Increase for better global structure
    min_dist=0.05,       # Decrease for tighter clusters
    n_components=3,
    random_state=42
)

# 3. Optimize cluster configuration
cluster = LocalCUDACluster(
    n_workers=n_gpus,
    threads_per_worker=1,
    memory_limit='auto',
    device_memory_limit='0.95',  # Use more GPU memory
    protocol='tcp'
)
```

### Monitoring and Logging
```bash
# Monitor GPU usage
watch -n 1 nvidia-smi

# Monitor cluster performance
# Dashboard automatically disabled for performance
# Use client.scheduler_info() in Python for status

# Check memory usage
htop
```

---

## 📞 Support

### When to Use Multi-GPU
- ✅ Dataset >50GB
- ✅ Need full dataset (no sampling)
- ✅ Research/publication requirements
- ✅ Rare cell type discovery
- ✅ Maximum statistical power

### When Single GPU is OK
- ✅ Dataset <20GB
- ✅ Exploratory analysis
- ✅ Cost optimization priority
- ✅ Quick prototyping

### Getting Help
- **GitHub Issues**: For code problems
- **Lambda Labs Support**: For instance issues
- **RAPIDS Documentation**: For cuML questions

---

**🎉 Ready to cluster your entire 137GB dataset without sampling!**

**Next Steps:**
1. Launch 8x A100 instance
2. Run the setup script
3. Execute multi-GPU clustering
4. Analyze complete results 