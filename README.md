# PANK: Pancreatic Cancer Histopathology Analysis Pipeline

A comprehensive pipeline for automated analysis of pancreatic cancer (PDAC) histopathology slides using deep learning-based segmentation, feature extraction, and clustering.

## 🚀 What's New (2024)

**🎯 Revolutionary UMAP + HDBSCAN Pipeline with Multiplicative Scoring**
- **PCA → UMAP**: Replaced linear PCA with non-linear UMAP for superior dimensionality reduction
- **Multiplicative Scoring**: `Score = (LISI base) × (Cluster factor) × (Noise factor)` - ensures LISI priority while preventing cluster explosion
- **Gaussian Cluster Targeting**: Smart targeting of 200 clusters ±150 tolerance for optimal biological discovery
- **Memory-Efficient Optimization**: CUDA OOM prevention with aggressive GPU memory cleanup
- **Silent Mode**: Clean optimization table output with real-time scoring factor breakdown
- **Error Diagnostics**: Detailed error reporting for failed trials with truncated error messages

**🔧 Technical Improvements**:
- GPU-accelerated UMAP with cuML and automatic CPU fallback
- Pre-calculated UMAP embeddings for efficient parameter optimization
- Configuration-wise processing: Calculate → Test → Unload → Next
- Real-time GPU memory monitoring and cleanup between configurations

## 🔬 Overview

This pipeline processes whole slide images (WSI) through:
- **Tissue Segmentation**: TRIDENT for automated tissue detection
- **Cell Segmentation**: StarDist for nucleus detection
- **Feature Extraction**: UNI2 foundation model for cell-level features
- **Clustering Analysis**: Revolutionary UMAP + HDBSCAN for cell phenotype discovery


## 📋 Prerequisites

### Software Requirements
- **QuPath** v0.5.1+ with StarDist extension
- **Python** 3.8+ with CUDA support
- **TRIDENT** segmentation framework
- **Git** for repository management

### Hardware Requirements
- **GPU**: NVIDIA RTX 6000/A6000 (recommended, 48GB+ VRAM)
- **CPU**: 64+ cores for parallel processing
- **RAM**: 128GB+ recommended
- **Storage**: 1TB+ for slide data and intermediate results

### Python Dependencies
```bash
# Core ML packages
torch>=2.0.0
timm>=0.9.0
transformers>=4.25.0
huggingface_hub

# Data processing
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.1.0

# Visualization
matplotlib>=3.5.0
seaborn>=0.11.0
plotly>=5.10.0

# Interactive visualization (NEW!)
Pillow>=8.0.0
scipy>=1.8.0
plotly>=5.0.0
umap-learn>=0.5.0

# Survival analysis (NEW!)
lifelines>=0.27.0
openpyxl>=3.0.0

# GPU acceleration (optional)
cuml>=22.0.0
cudf>=22.0.0
```

## 🚀 Installation

### 1. Clone Repository
```bash
git clone https://github.com/your-repo/THESIS_PANK_DEV.git
cd THESIS_PANK_DEV
```

### 2. Set Up Python Environment
```bash
# Create virtual environment
python -m venv pank_env
source pank_env/bin/activate  # Linux/Mac
# pank_env\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements_feature_extraction.txt
```

### 3. Configure HuggingFace Token
```bash
# Set your HuggingFace token for UNI2 model access
export HUGGING_FACE_TOKEN="your_hf_token_here"
```

### 4. Set Up QuPath Extensions
1. Install StarDist extension in QuPath
2. Download UNI2 model: `he_heavy_augment.pb`
3. Place model in `./models/` directory

## 📊 Pipeline Workflow

### Step 0: Project Setup

#### 0a. Create QuPath Project
```bash
# Create QuPath project from slide directory
qupath script 00_create_project.groovy --args /path/to/your/slides/
```

**Prerequisites**: WSI files (.ndpi, .svs, .tif, etc.)

#### 0b. TRIDENT Tissue Segmentation
```bash
python ./run_trident_segmentation.py \
    --qupath_project ./QuPath_MP_PDAC500 \
    --trident_output_dir ./trident_output_pdac500 \
    --trident_script_path ./TRIDENT/run_batch_of_slides.py \
    --gpu 0
```

**Prerequisites**: 
- TRIDENT framework installed
- QuPath project created
- GPU available (recommended)

#### 0c. Import TRIDENT Results
```bash
./run_pipeline_00a_import_trident_geojson.sh \
    -t ./trident_output_pdac500 \
    -p ./QuPath_MP_PDAC500
```

**Prerequisites**: TRIDENT segmentation completed

### Step 1: Cell Segmentation

#### 1a. StarDist Cell Detection
```bash
# GPU accelerated (recommended)
./run_pipeline_01_unified_stardist.sh -a -v -m gpu

# CPU fallback
./run_pipeline_01_unified_stardist.sh -a -v -m cpu
```

**Prerequisites**: 
- TRIDENT annotations imported
- StarDist model (`he_heavy_augment.pb`) available
- QuPath project with tissue annotations

#### 1b. Quality Control Export
```bash
./run_pipeline_01_unified_qc_export.sh \
    -p QuPath_MP_PDAC500/project.qpproj \
    -n 20 \
    -u \
    -t token.json
```

**Prerequisites**: Cell segmentation completed

### Step 2: Cell Tile Extraction

```bash
./run_pipeline_02_batch_tiling.sh \
    -p ./QuPath_MP_PDAC500/project.qpproj \
    -o ./output/tiles \
    -s 224
```

**Prerequisites**: 
- Cell detections available
- Sufficient storage space for tiles

### Step 3: Feature Extraction

#### 3a. UNI2 Feature Extraction
```bash
# GPU optimized (recommended)
python 03_uni2_feature_extraction_OPTIMIZED.py \
    --image_dir ./output/tiles \
    --output_csv ./output/features/features.csv \
    --batch_size 128 \
    --hf_token $HUGGING_FACE_TOKEN

# Alternative: Directory-based processing
python 03_uni2_feature_extraction_NEW2.py \
    --image_dir ./output/tiles \
    --output_csv ./output/features/features.csv \
    --batch_size 32 \
    --hf_token $HUGGING_FACE_TOKEN
```

**Prerequisites**:
- Cell tiles extracted
- HuggingFace token configured
- UNI2 model access
- GPU with sufficient VRAM

### Step 4: Clustering Analysis

#### Simple KNN-Leiden Clustering

**Fixed Parameters for Optimal Performance with UNI2 Embeddings**

Simple and efficient clustering with KNN(K=30) + Leiden(R=0.6), specifically optimized for UNI2 embeddings without dimensionality reduction.

##### Features:
- **Fixed parameters**: K=30, Resolution=0.6 - no optimization needed
- **GPU accelerated**: Automatic GPU detection with CPU fallback
- **UMAP visualization**: Per-slide UMAP plots for cluster visualization
- **Adjacent tile sampling**: Spatial diversity in tile sampling
- **Streaming processing**: Memory-efficient per-slide processing

##### Usage:
```bash
# Basic usage
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --gpu-mode

# With specific diagnostics
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --diagnostics Cancer100 NoCancer200 \
    --gpu-mode

# Custom output and sampling
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --output-dir ./clustering_results \
    --samples-per-cluster 100 \
    --gpu-mode
```

##### Output Structure:
```
clustering_results/
├── [slide_name]/
│   ├── cluster_000/
│   │   ├── cluster_data.npz       # Features + metadata
│   │   └── cluster_metadata.csv   # Cluster info
│   ├── slide_metadata.json        # Slide clustering metrics
│   └── sampled_tiles_index.csv    # Sampled tiles
├── results_metadata.json          # Global results summary
├── sampled_tiles_index.csv        # Global tile index
└── [slide_name]_umap.png          # UMAP visualization per slide
```

**Prerequisites**:
```bash
# Core requirements
pip install scanpy igraph-python leidenalg
pip install umap-learn matplotlib

# GPU acceleration (optional)
conda install -c rapidsai cuml rapids-singlecell
```

#### Step 4d: Tile Projection to Global Clusters (NEW! 🎯)

**Project all non-sampled tiles to global clustering space using three different methods**

After completing per-slide and global clustering, project all remaining tiles from the original CSV files into the global clustering space. Choose from three projection methods with different trade-offs between speed, accuracy, and complexity.

##### Three Projection Methods:

**1. BRUTE** (Fastest, Least Accurate)
- Simple cluster-to-cluster majority mapping
- Uses existing cluster mapping from sampled tiles
- No training required, instant projection
- Best for: Quick analysis, when cluster boundaries are clear

**2. KNN** (Balanced Speed/Accuracy)  
- K-Nearest Neighbors classification
- Trains on sampled tiles, projects using feature similarity
- GPU acceleration available
- Best for: General-purpose projection with good accuracy

**3. MLP** (Slowest, Most Accurate)
- Multi-Layer Perceptron neural network
- Architecture: Input (1536D) → 256 (ReLU, Dropout 0.3) → 128 → Output
- 70/15/15 train/val/test split with early stopping
- Best for: Maximum accuracy, complex cluster boundaries

##### Basic Usage:
```bash
# Method 1: Brute cluster-to-cluster mapping (fastest)
python 09_project_tiles_to_global_clusters.py \
    --phase1-dir phase1_results \
    --global-results global_clustering_results \
    --features-dir ./output/features/ \
    --method brute

# Method 2: KNN classification (balanced)
python 09_project_tiles_to_global_clusters.py \
    --phase1-dir phase1_results \
    --global-results global_clustering_results \
    --features-dir ./output/features/ \
    --method knn \
    --knn-neighbors 15 \
    --gpu-mode

# Method 3: MLP neural network (most accurate)
python 09_project_tiles_to_global_clusters.py \
    --phase1-dir phase1_results \
    --global-results global_clustering_results \
    --features-dir ./output/features/ \
    --method mlp \
    --mlp-epochs 100 \
    --gpu-mode

# Test mode (5 slides only) with any method
python 09_project_tiles_to_global_clusters.py \
    --phase1-dir phase1_results \
    --global-results global_clustering_results \
    --features-dir ./output/features/ \
    --method mlp \
    --test-mode \
    --gpu-mode
```

##### Method Comparison:

| Method | Speed | Accuracy | Training | GPU Support | Use Case |
|--------|-------|----------|----------|-------------|----------|
| **BRUTE** | ⚡⚡⚡ | ⭐⭐ | None | N/A | Quick analysis |
| **KNN** | ⚡⚡ | ⭐⭐⭐ | Instant | ✅ | General purpose |
| **MLP** | ⚡ | ⭐⭐⭐⭐ | ~10-30min | ✅ | Maximum accuracy |

##### Advanced Parameters:

**KNN Parameters:**
- `--knn-neighbors`: Number of neighbors (default: 15)

**MLP Parameters:**
- `--mlp-epochs`: Training epochs (default: 100)
- `--mlp-batch-size`: Training batch size (default: 1024)  
- `--mlp-learning-rate`: Learning rate (default: 0.001)

##### Output Structure:
```
tile_projection_results/
├── projected_tiles.csv                            # Complete projection results
├── assignment_confidence.csv                      # Confidence analysis per method
├── projection_metadata.json                       # Method metrics and parameters
├── tile_clustering_coordinates.csv                # 🆕 Clustering space coordinates for all tiles
├── projected_tiles_umap_2d_[method].png           # 🆕 UMAP 2D visualization
├── projected_tiles_umap_3d_[method].png           # 🆕 UMAP 3D static visualization (if --umap-3d)
├── projected_tiles_umap_3d_interactive_[method].html  # 🆕 UMAP 3D interactive (if --umap-3d)
├── umap_coordinates_all_tiles_2d_[method].csv     # 🆕 UMAP 2D coordinates (ALL tiles)
└── umap_coordinates_all_tiles_3d_[method].csv     # 🆕 UMAP 3D coordinates (ALL tiles, if --umap-3d)
```

##### Key Metrics:
- **Assignment Confidence**: % of tiles from per-slide cluster assigned to correct global cluster
- **Perfect Matches**: % of per-slide clusters where most common projection = expected global cluster
- **Method Accuracy**: Training/validation/test accuracy (KNN/MLP only)
- **Processing Speed**: Tiles projected per second

##### New Visualization Features (🆕):
- **Clustering Coordinates CSV**: Complete dataset with all tiles and their cluster assignments
- **UMAP 2D/3D Visualization**: Uses the **fitted UMAP model from global clustering**
  - **UMAP Transform**: Projects new tiles using `umap_model.transform()` 
  - **Same UMAP Space**: All tiles projected into the exact same space as global clustering
  - **2D + 3D Support**: Choose between 2D (fast) or 3D (more informative) with `--umap-3d`
  - **Interactive 3D**: Plotly-based interactive 3D visualization for exploration
  - **Consistent Parameters**: figsize=(12,8), dpi=150, size=1.0/2.0, alpha=0.8/1.0
  - **Optimal Glasbey Palettes**: For many clusters (>30)
- **Complete Coverage**: UMAP coordinates for ALL tiles (not just training samples)

##### Expected Performance:
- **BRUTE**: Instant projection, ~100k tiles/second
- **KNN**: ~5-10k tiles/second (GPU), ~1-2k tiles/second (CPU)
- **MLP**: ~10-20k tiles/second projection (after training)

**Prerequisites**:
```bash
# Core requirements
pip install numpy pandas scikit-learn tqdm

# For MLP method
pip install torch torchvision

# For UMAP visualization (NEW!)
pip install scanpy umap-learn matplotlib

# For 3D interactive visualization (NEW!)
pip install plotly

# For optimal color palettes (optional)
pip install glasbey

# GPU acceleration (optional but recommended)
pip install cupy-cuda12x cuml
# OR: conda install -c rapidsai cuml cupy
```

##### Automatic Parameter Optimization (NEW! 🎯)

**🚀 For Scientific-Grade Parameter Selection**

Automatically test multiple parameter combinations to find optimal validation scores:

```bash
# Comprehensive parameter optimization (48 combinations)
python optimize_validation_parameters.py

# Expected output:
# ✅ Successful runs: 144/144
# 🏆 Best validation score: 0.7xx
# 🎯 RECOMMENDED COMMAND: [optimal parameters generated automatically]
```

**Features:**
- **48 parameter combinations** tested automatically
- **Resolution optimization**: Tests 0.15, 0.2, 0.25, 0.3
- **K-neighbors optimization**: Tests 15, 20, 25, 30
- **Validation parameters**: Test fraction (0.1, 0.15, 0.2) and PCA components (30, 50, 100)
- **GPU-accelerated validation** with automatic fallback
- **Complete analysis**: Parameter impact analysis and optimal command generation
- **Robust scoring**: seedCluster reproducibility assessment

**Output Structure:**
```
parameter_optimization_results/
├── optimization_results_final.csv     # Complete results table
├── optimization_summary.json          # Best parameters summary
└── optimization_XX/                   # Individual test results
```

**Expected Runtime:** 2-4 hours for complete optimization

---

#### 4a. UMAP + K-means Clustering (Single GPU)
```bash
# Basic clustering with default parameters (3D UMAP)
python 05_UMAPKmeans_LL.py --npz-file features.npz --k 40

# Custom UMAP parameters with larger sample and 2D visualization
python 05_UMAPKmeans_LL.py --npz-file features.npz --k 200 \
    --umap-sample-size 500000 --umap-neighbors 30 --umap-min-dist 0.05 --umap-dimensions 2

# High-memory processing with larger chunks and 5D UMAP for better granularity
python 05_UMAPKmeans_LL.py --npz-file features.npz --k 100 \
    --chunk-size-gb 15 --umap-sample-size 1000000 --umap-dimensions 5

# Use cached data for faster subsequent runs
python 05_UMAPKmeans_LL.py --use-cache --k 50 --umap-dimensions 10
```

**🎯 Key Features (2024 Update)**:
- **Single GPU optimized**: Removed multi-GPU complexity for better readability
- **Flexible UMAP dimensions**: 1D-20D+ support with adaptive visualizations
- **Memory efficient**: Chunked processing with aggressive GPU cleanup
- **Enhanced granularity**: Support for larger sample sizes on H100 GPUs
- **Clean output**: Reduced emojis and verbose logging for production use
- **Comprehensive documentation**: Clear usage examples and parameter descriptions

**📊 UMAP Dimension Guidelines**:
- **2D**: Best for visualization, faster processing
- **3D**: Good balance of visualization and information preservation
- **5-10D**: Higher granularity clustering, more biological detail
- **10D+**: Maximum information retention, may require larger sample sizes

#### 4b. Lambda Labs Cloud GPU (Complete Guide) 🚀

For large datasets (50GB+) or if no local GPU available, Lambda Labs provides powerful cloud GPU instances:

##### Quick Start (5 Steps)
```bash
# 1. Upload files to Lambda Labs instance  
./upload_to_lambda.sh YOUR_LAMBDA_IP your_file.npz

# 2. Setup environment (one-time, ~15 minutes)
ssh ubuntu@YOUR_LAMBDA_IP
./lambda_setup.sh

# 3. Test setup
source activate_gpu_env.sh
python quick_test.py --npz-file your_file.npz

# 4. Run clustering (NEW: Single GPU optimized script)
python 05_UMAPKmeans_LL.py --npz-file your_file.npz --k 40

# 5. Download results
scp -r ubuntu@YOUR_LAMBDA_IP:~/clustering_results/ ./
```

##### Instance Recommendations

| Dataset Size | Instance | GPU | Cost/hour | Total Cost | Time |
|--------------|----------|-----|-----------|------------|------|
| < 5M cells | 1x A10 | 24GB | $0.75 | $1-2 | 15min |
| 5-20M cells | 1x A100 | 40GB | $1.10 | $2-4 | 25min |
| 20-100M cells | 1x A100 | 80GB | $1.85 | $4-8 | 40min |
| **100GB+ datasets** | **8x A100** | **320GB** | **$8-12** | **$20-35** | **2-3h** |

##### Large Datasets Processing (137GB+)
For very large datasets, use the optimized single GPU script with larger chunks:

```bash
# For 100GB+ datasets - optimized single GPU with large chunks
python 05_UMAPKmeans_LL.py \
    --npz-file your_large_file.npz \
    --chunk-size-gb 25 \
    --k 40 \
    --umap-sample-size 1000000 \
    --umap-dimensions 5

# Features:
# ✅ Memory-efficient chunked processing
# ✅ Large UMAP sample sizes for better granularity
# ✅ Flexible dimensions for enhanced clustering
# ✅ Aggressive GPU memory cleanup
```

##### Transfer from Remote Server
If your data is on a remote server:

```bash
# Direct server-to-server transfer (from your remote server)
./upload_to_lambda_custom.sh LAMBDA_IP /path/to/your/large_file.npz

# This handles:
# - Direct server-to-server transfer (faster than local download/upload)
# - File integrity verification  
# - Progress monitoring
# - Automatic resumption on failure
```

##### Command Options
```bash
# Basic usage with default parameters
python 05_UMAPKmeans_LL.py --npz-file file.npz

# Advanced options with UMAP parameters
python 05_UMAPKmeans_LL.py \
    --npz-file file.npz \
    --k 40 \                           # Number of clusters
    --chunk-size-gb 20 \               # Memory per chunk  
    --output-dir results \             # Output directory
    --umap-sample-size 500000 \        # UMAP sample size
    --umap-neighbors 30 \              # UMAP neighbors
    --umap-min-dist 0.05 \             # UMAP min distance
    --umap-dimensions 5 \              # UMAP dimensions
    --kmeans-n-init 20 \               # KMeans initializations
    --use-cache \                      # Use cached data (2nd run)
    --cache-file data_cache.pkl        # Cache file location
```

##### Caching for Multiple Runs
For testing different parameters on the same dataset:

```bash
# First run - creates cache automatically
python 05_UMAPKmeans_LL.py --npz-file large_file.npz --k 30

# Subsequent runs - use cache (skip 20min data loading!)
python 05_UMAPKmeans_LL.py --use-cache --k 40
python 05_UMAPKmeans_LL.py --use-cache --k 50 --umap-dimensions 2
python 05_UMAPKmeans_LL.py --use-cache --k 100 --umap-dimensions 10
```

##### Troubleshooting

**"GPU validation failed"**
```bash
nvidia-smi  # Check GPU availability
```

**"cuML not available"**  
```bash
source ~/miniconda/bin/activate gpu_clustering
mamba install -c rapidsai cuml=22.12 cupy -y
```

**"Out of memory"**
```bash
# Reduce chunk size
--chunk-size-gb 10

# Or reduce UMAP sample size
--umap-sample-size 100000

# Or reduce UMAP dimensions
--umap-dimensions 2
```

**"Upload too slow"**
```bash
# Compress first (saves 50% time)
python convert_npz_to_float32.py --input file.npz --output file_compressed.npz
```

##### Cost Optimization Tips
- **Prepare everything locally first** (scripts, parameters)
- **Use screen/tmux** for long processes: `screen -S clustering`
- **Monitor progress**: `watch -n 2 nvidia-smi`
- **Terminate immediately** after downloading results
- **Use caching** for parameter testing

##### Expected Performance
```
📊 Performance Examples:
• 5M cells (5GB):    15 minutes,  ~$1.50 total
• 20M cells (20GB):  30 minutes,  ~$3.00 total  
• 100M cells (100GB): 2 hours,   ~$15.00 total
• 200M cells (137GB): 3 hours,   ~$30.00 total (multi-GPU)
```

**Prerequisites**: 
- Lambda Labs account with credits
- SSH key configured
- Feature extraction completed
- For large datasets: Multi-GPU instance recommended

#### 4c. Advanced HDBSCAN + UMAP Clustering (NEW! 🧬)

**🚀 Revolutionary UMAP + HDBSCAN Pipeline with Multiplicative Scoring**

State-of-the-art clustering implementation with UMAP dimensionality reduction, GPU acceleration, and intelligent parameter optimization:

##### 🎯 Key Innovation: Multiplicative Scoring System
**NEW 2024**: Revolutionary scoring approach that replaces additive scoring with multiplicative factors:

```
Score = (LISI base) × (Cluster factor) × (Noise factor)
```

- **LISI Foundation**: `base_lisi_score = max(0, mean_lisi - 1.0)` - Ensures LISI remains primary objective
- **Gaussian Cluster Target**: Bell curve around 200 clusters ±150 tolerance - Prevents cluster explosion while finding biological sweet spot
- **Smart Noise Penalty**: Only penalizes above 30% threshold - Realistic noise tolerance

##### Basic Usage
```bash
python 07_hdbscan_clustering_gpu.py \
    --input ./output/features/ \
    --output-dir ./hdbscan_results
```

##### Advanced UMAP + Optimization (RECOMMENDED)
```bash
# UMAP + Optuna multi-objective optimization with new scoring
python 07_hdbscan_clustering_gpu.py \
    --input ./output/features/ \
    --optimize-optuna \
    --umap-components 50 \
    --umap-neighbors 15 \
    --umap-min-dist 0.1 \
    --umap-metric euclidean \
    --optuna-trials 20 \
    --generate-quality-report
```

##### Memory-Efficient Optimization (LARGE DATASETS)
```bash
# Memory-optimized for CUDA OOM prevention
python 07_hdbscan_clustering_gpu.py \
    --input ./output/features/ \
    --optimize-optuna \
    --umap-components 32 \
    --gpu-mode \
    --test-mode
```

**🔧 Revolutionary Features:**

**🎪 UMAP Integration (2024)**:
- **Replaces PCA**: Non-linear dimensionality reduction with UMAP
- **GPU Accelerated**: cuML UMAP with automatic CPU fallback
- **Configurable Parameters**: Components (0-128), neighbors (15-30), min_dist (0.1-1.0)
- **Full Dimensional Support**: Set `--umap-components 0` to use full 1536D features

**🎯 Multiplicative Scoring (2024)**:
- **LISI Priority**: Multiplicative ensures poor LISI = poor final score
- **Gaussian Cluster Sweet Spot**: Targets 200 clusters with ±150 tolerance
- **Smart Noise Handling**: 30% threshold with linear penalty above
- **Debug Visualization**: Real-time factor breakdown `L:2.1*C:0.85*N:1.0`

**⚡ Memory Management (2024)**:
- **CUDA OOM Prevention**: Aggressive GPU memory cleanup between UMAP configs
- **Configuration-wise Processing**: Calculate UMAP → test all HDBSCAN → unload → next UMAP
- **Memory Monitoring**: Real-time GPU memory usage tracking and warnings
- **Smart Cleanup**: `gc.collect()`, `torch.cuda.empty_cache()`, `cuml.clear_cache()`

**📊 Enhanced Visualization (2024)**:
- **Clean Table Output**: Silent mode suppresses progress bars during optimization
- **Real-time Debug Info**: Shows scoring factor breakdown for each trial
- **Error Column**: Displays specific error messages for failed trials
- **Status Indicators**: ✅ Success, ❌ Failure with detailed error info

**📊 UMAP Parameters:**
- `--umap-components`: UMAP dimensions (default: 50, 0 for full 1536D)
- `--umap-neighbors`: Number of neighbors (default: 15)
- `--umap-min-dist`: Minimum distance (default: 0.1)
- `--umap-metric`: Distance metric (euclidean, manhattan, correlation)

**📊 Classic Parameters:**
- `--min-cluster-size`: Minimum cluster size (default: 1000)
- `--min-samples`: Minimum neighborhood density (default: 100)
- `--normalize-per-slide`: Per-slide normalization for batch effect correction
- `--cpu-mode`: Force CPU mode (automatic GPU fallback available)

**🎯 Output Structure:**
```
hdbscan_results/
├── quality_report.html              # Interactive quality dashboard
├── quality_summary.json             # Machine-readable analysis  
├── hdbscan_clustering_results.csv   # Complete results with UMAP + outlier info
├── cluster_summary.csv              # Cluster statistics with multiplicative scores
├── analysis_results.json            # Advanced metrics + UMAP parameters
├── optimization_results.csv         # 🆕 Optuna trial results with scoring breakdown
└── visualizations/                  # UMAP, t-SNE, heatmaps
    ├── clusters_umap_interactive.html    # 🆕 Interactive UMAP plots
    ├── clusters_tsne_static.png
    ├── slide_cluster_heatmap.png
    └── optimization_progress.png        # 🆕 Optimization convergence
```

**⏱️ Expected Runtimes:**
- Basic UMAP + clustering: 15-45 minutes
- With Optuna optimization: 45-90 minutes (memory-efficient processing)
- Comprehensive analysis: 90-120 minutes

**🎯 Optimization Table Output:**
```
📊 RESULTS TABLE:
------------------------------------------------------------------------
Test UMAP Norm Size  Samples LISI   Clusters Noise% Score  Status     Debug/Error         
------------------------------------------------------------------------
1    50   T    200   15      2.45   198      25.3   2.125  ✅         L:1.5*C:0.98*N:1.0  
2    32   F    500   25      3.10   245      18.2   3.890  ✅         L:2.1*C:0.92*N:1.0  
3    0    T    1000  50      2.85   89       35.0   0.011  ❌         L:1.9*C:0.01*N:0.5  
```

**📦 Dependencies:**
```bash
# Core requirements
pip install numpy pandas matplotlib seaborn plotly scikit-learn umap-learn

# UMAP CPU support
pip install umap-learn

# Advanced optimization
pip install optuna scipy

# GPU acceleration (RECOMMENDED)
conda install -c rapidsai cuml cudf  # Includes GPU UMAP
conda install -c conda-forge hdbscan
```

#### 4d. Cherry-Picked Slides Analysis
```bash
./run_cherry_picked_clustering.sh
# Or manually:
python 05_clustering_analysis_cherry_picked.py
```

**Prerequisites**: 
- Feature extraction completed
- GPU recommended for large datasets
- For Lambda Labs: Account and credits

### Step 5: Diagnosis Statistics Analysis (NEW! 📊)

Perform comprehensive statistical analysis of cluster-diagnosis associations using global clustering results:

#### 5a. Statistical Analysis
```bash
# Univariate analysis only (Fisher's exact test)
python 08_diagnosis_stats.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --output-dir diagnosis_stats_results \
    --univariate

# Multivariate analysis only (logistic regression + SHAP)
python 08_diagnosis_stats.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --output-dir diagnosis_stats_results \
    --multivariate

# Both analyses (recommended)
python 08_diagnosis_stats.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --output-dir diagnosis_stats_results \
    --univariate --multivariate
```

**Features**:
- **Univariate Analysis**: Fisher's exact test for each cluster with multiple testing correction
- **Multivariate Analysis**: Logistic regression with cluster combinations analysis
- **SHAP Analysis**: Slide-level interpretable ML with XGBoost and comprehensive SHAP visualizations
- **Visualizations**: Volcano plots, heatmaps, SHAP summary plots, force plots, and waterfall plots
- **Model Saving**: Automatically saves XGBoost model for spatial analysis

**Output Structure**:
```
diagnosis_stats_results/
├── univariate_analysis.csv                    # Fisher's exact test results
├── volcano_plot_univariate.png               # Volcano plot visualization
├── multivariate_coefficients.csv             # Logistic regression coefficients
├── multivariate_coefficients.png             # Coefficient plot
├── cluster_combinations.csv                  # Cluster combination analysis
├── slide_level_model.joblib                  # 🆕 Saved XGBoost model for spatial analysis
├── shap_summary_plot.png                     # SHAP summary visualization
├── shap_feature_importance.png               # SHAP feature importance
├── shap_clustered_global_force_plot_*.png    # Global SHAP force plots
├── shap_waterfall_*.png                      # SHAP waterfall plots for extreme cases
├── shap_force_plot_*.png                     # Individual slide SHAP explanations
├── cluster_proportions_by_diagnosis.png      # Proportion analysis
├── slide_composition_heatmap.png             # Slide composition visualization
├── diagnostic_composition_heatmap.png        # Diagnostic composition analysis
└── analysis_metadata.json                    # Analysis summary and metadata
```

### Step 6: Spatial Interpretation Analysis (NEW! 🗺️)

Generate spatial heatmaps showing how different tissue regions contribute to diagnosis predictions using tile-level SHAP scores:

#### 6a. Generate Tile-Level SHAP Scores
```bash
# Generate SHAP scores for all tiles
python 09_generate_spatial_scores.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --model-path diagnosis_stats_results/slide_level_model.joblib \
    --output-file spatial_analysis/tile_scores.csv

# Generate scores for specific slides only
python 09_generate_spatial_scores.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --model-path diagnosis_stats_results/slide_level_model.joblib \
    --output-file spatial_analysis/tile_scores_subset.csv \
    --slides-subset "slide1,slide2,slide3"
```

#### 6b. Create Spatial Heatmaps
```bash
# Single slide heatmap
python 10_create_heatmap.py \
    --scores-csv spatial_analysis/tile_scores.csv \
    --slide-name 'HI050183-1-A02-1' \
    --wsi-path /path/to/slides/HI050183-1-A02-1.svs \
    --output-image heatmaps/HI050183-1-A02-1_heatmap.png \
    --downsampling 32

# Multiple slides heatmaps
python 10_create_heatmap.py \
    --scores-csv spatial_analysis/tile_scores.csv \
    --slide-name 'HI050183-1-A02-1,HI050184-1-A02-1' \
    --wsi-dir /path/to/slides/ \
    --output-dir heatmaps/ \
    --downsampling 32
```

**🎯 Key Concepts**:

**Method: Tile-Level SHAP Score Projection**
- Each tile's "importance" is determined by:
  1. Which cluster the tile belongs to
  2. How much that cluster contributes to the diagnosis prediction for that specific slide
- **Red regions**: High positive SHAP value (strong evidence for cancer)
- **Blue regions**: High negative SHAP value (strong evidence for no cancer)
- **White/Gray regions**: SHAP value near zero (little diagnostic influence)

**Technical Approach**:
1. **Slide-Level Prediction**: Calculate cluster proportions for each slide
2. **SHAP Analysis**: Use XGBoost model to get feature contributions per slide
3. **Tile Mapping**: Map cluster-specific SHAP values back to individual tiles
4. **Spatial Visualization**: Create heatmap overlay on whole-slide image

**Features**:
- **Tile-Level Resolution**: Every tile gets a diagnostic importance score
- **Slide-Specific Context**: SHAP scores are calculated per slide (same cluster can have different importance on different slides)
- **Coordinate Extraction**: Automatically extracts tile coordinates from filenames (`cell_X_Y_counter.jpg`)
- **Averaging Grid**: Handles multiple tiles per grid cell with intelligent averaging
- **Interactive Visualization**: Side-by-side original slide and heatmap overlay
- **Flexible Downsampling**: Adjustable resolution for different analysis needs

**Output Structure**:
```
spatial_analysis/
├── tile_scores.csv                           # 🆕 Tile-level SHAP scores for all tiles
├── tile_scores_slide_level_shap.csv         # Slide-level SHAP values for reference
├── tile_scores_summary.txt                  # Score statistics and summary
└── heatmaps/
    ├── slide1_shap_heatmap.png              # Spatial heatmap overlays
    ├── slide2_shap_heatmap.png
    └── ...
```

**Prerequisites**:
```bash
# Core requirements
pip install pandas numpy matplotlib pillow tqdm joblib

# SHAP analysis
pip install shap

# Whole-slide image reading
pip install openslide-python

# System dependencies (varies by OS)
# Ubuntu/Debian: sudo apt-get install openslide-tools
# macOS: brew install openslide  
# Windows: Download from https://openslide.org/download/
```

**Usage Examples**:
```bash
# Complete spatial analysis workflow
# 1. Run diagnosis statistics with multivariate analysis (saves model)
python 08_diagnosis_stats.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --output-dir diagnosis_stats_results \
    --multivariate

# 2. Generate tile-level SHAP scores
python 09_generate_spatial_scores.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --model-path diagnosis_stats_results/slide_level_model.joblib \
    --output-file spatial_analysis/tile_scores.csv

# 3. Create heatmaps for interesting slides
python 10_create_heatmap.py \
    --scores-csv spatial_analysis/tile_scores.csv \
    --slide-name 'interesting_slide_name' \
    --wsi-path /path/to/slides/interesting_slide_name.svs \
    --output-image heatmaps/interesting_slide_heatmap.png
```

### Step 7: Interactive Cluster Visualization (NEW! 🎨)

Analyze and visualize clustering results with interactive HTML interface:

#### 7a. Full Diagnostic Analysis
```bash
python cluster_diagnostic_analysis.py \
    --clustering-results ./output/clustering_results.csv \
    --output-dir ./diagnostic_analysis_results \
    --all-clusters
```

#### 7b. Single Cluster Analysis
```bash
python cluster_diagnostic_analysis.py \
    --clustering-results ./output/clustering_results.csv \
    --single-cluster 15 \
    --output-dir ./single_cluster_analysis
```

#### 7c. Interactive Survival Analysis (NEW! 💊)
```bash
python survival_clustering_analysis_simplified.py \
    --clustering-results ./output/clustering_results.csv \
    --survival-data ./data_clinical_outcomes.xlsx \
    --survival-threshold 12 \
    --output-dir ./survival_analysis_results \
    --phase1-dir ./output/KNN_perslide
```

**Features**:
- **Interactive HTML Interface**: Navigate survival-associated clusters with 50 tiles each
- **Good vs Bad Survival Analysis**: Automatic threshold-based survival grouping  
- **Mann-Whitney Statistics**: Non-parametric survival association testing
- **Kaplan-Meier Curves**: Survival curve generation for significant clusters
- **Color-coded Navigation**: 🟢 Good survival, 🔴 Bad survival associations
- **Auto-detection**: Finds clustering results and survival data automatically

**Prerequisites**: 
- Clustering results available
- Cluster sample tiles directory (auto-detected)
- Clinical outcomes data with PATHID, DEATH, MONTHS_FU columns

#### 7d. Interactive Survival UMAP Analysis (NEW! 🎯)

**🌟 ULTIMATE VISUALIZATION: Combines UMAP + Survival + Cell Samples in One Interface**

The most advanced analysis tool that integrates spatial clustering visualization with survival outcomes and morphological exploration:

```bash
# Basic usage (auto-detects clustering and survival data)
python interactive_survival_umap_analysis.py \
    --clustering-dir output/global_clustering_results_whole_dataset \
    --phase1-dir ./output/KNN_perslide \
    --output-dir interactive_survival_umap_results

# Custom parameters with specific survival threshold
python interactive_survival_umap_analysis.py \
    --clustering-dir output/global_clustering_results_whole_dataset \
    --phase1-dir ./output/KNN_perslide \
    --survival-threshold 18 \
    --survival-data data_clinical_outcomes.xlsx \
    --output-dir survival_umap_analysis_18months
```

**🎨 Interactive Interface Features**:
- **Left Panel**: Interactive UMAP with clusters colored by survival association
  - 🟢 **Green clusters**: Associated with good survival
  - 🔴 **Red clusters**: Associated with bad survival  
  - **Plotly integration**: Zoom, pan, hover for cluster details
- **Right Panel**: Click any cluster to view:
  - 📈 **Kaplan-Meier survival curves** (high vs low cluster proportion)
  - 📊 **Statistical metrics** (Mann-Whitney p-values, effect sizes)
  - 🔬 **200 representative cell samples** from the cluster
- **Responsive Design**: Works on all screen sizes
- **Real-time Updates**: Dynamic content loading on cluster interaction

**🔬 Analysis Pipeline**:
1. **Loads existing clustering results** (no re-computation of KNN + Leiden)
2. **Filters cancer-only cases** (excludes non-cancer for survival analysis)
3. **Matches with clinical data** (PATHID linking)
4. **Calculates cluster proportions** per patient case
5. **Performs survival statistics** (Mann-Whitney U tests, effect sizes)
6. **Generates Kaplan-Meier curves** for each cluster
7. **Creates interactive HTML interface** with embedded visualizations

**💡 Key Advantages**:
- **No sampling**: Uses all 971k+ cells for visualization
- **Spatial context**: UMAP preserves cellular neighborhood relationships
- **Survival context**: Direct visualization of prognostic clusters
- **Morphological validation**: See actual cell images for each cluster
- **Statistical rigor**: Multiple testing correction, effect size calculations

**Prerequisites**: 
- Global clustering results completed (`final_clusters.csv`)
- Phase 1 per-slide clustering results (`./output/KNN_perslide/`)
- UMAP coordinates available (auto-generated if missing)
- Clinical outcomes data (`data_clinical_outcomes.xlsx`)
- Original tile files accessible from Phase 1 results

**🎯 Usage Examples**:
```bash
# For your 971k clustering results
python interactive_survival_umap_analysis.py \
    --clustering-dir output/global_clustering_results_whole_dataset \
    --phase1-dir ./output/KNN_perslide \
    --survival-threshold 12 \
    --output-dir survival_umap_971k_12months

# Test with different survival thresholds
python interactive_survival_umap_analysis.py \
    --clustering-dir output/global_clustering_results_whole_dataset \
    --phase1-dir ./output/KNN_perslide \
    --survival-threshold 24 \
    --output-dir survival_umap_971k_24months
```

**🌐 Generated Interface**: 
- Open `interactive_survival_umap_results/interactive_survival_umap.html`
- **Left**: Interactive UMAP with survival-colored clusters
- **Right**: Click clusters to explore survival curves and cell morphology
- **Navigation**: Seamless exploration of 300-500 clusters

### ✨ Interactive Visualization Features

#### Diagnostic Analysis Features
| Feature | Description |
|---------|-------------|
| **200 Tiles per Cluster** | Display up to 200 representative cell tiles (increased from 50) |
| **Interactive Navigation** | Sticky navigation bar with cluster selection buttons |
| **Keyboard Navigation** | Use ← → arrow keys to navigate between clusters |
| **Real-time Statistics** | p-values, odds ratios, cancer/no-cancer proportions |
| **Responsive Design** | Modern CSS with hover effects and animations |
| **Lazy Loading** | Optimized performance for large tile collections |
| **Color Coding** | 🔴 Cancer-enriched, 🔵 No-cancer-enriched clusters |
| **Auto-detection** | Automatically finds cluster samples directory |

#### Survival Analysis Features (NEW! 💊)
| Feature | Description |
|---------|-------------|
| **200 Tiles per Cluster** | Display up to 200 representative cell tiles per survival-associated cluster |
| **Survival Navigation** | Navigate between good/bad survival clusters with color coding |
| **Mann-Whitney Statistics** | Real-time display of survival association p-values and effect sizes |
| **Survival Metrics** | Good vs bad survival means, medians, and case counts |
| **Gradient Design** | Green-to-red gradient reflecting survival outcomes |
| **Kaplan-Meier Integration** | Links to survival curves for significant clusters |
| **Auto-threshold** | Automatic survival grouping based on configurable threshold |
| **Bonferroni Correction** | Multiple testing correction indicators |

### 📊 Generated Visualizations

```
diagnostic_analysis_results/
├── index.html                           # 🌐 Interactive main interface
├── cluster_XX_cancer_interactive.html   # Individual cluster pages (50 tiles)
├── cluster_XX_cancer_samples.png        # Static PNG versions
├── cluster_proportions_heatmap.png      # Statistical heatmaps
├── volcano_plot.png                     # Significance volcano plot
└── analysis_summary.json                # Comprehensive results
```

**Usage**: 
- **Diagnostic Analysis**: Open `index.html` in your browser for cancer vs no-cancer cluster analysis
- **Survival Analysis**: Open `interactive_survival_clusters/survival_index.html` for survival outcome associations

**Interactive Features**:
- Navigation bar at the top with all cluster buttons (color-coded by outcome)
- iframe displaying cluster details with 200 representative tiles
- Statistics panel showing significance and enrichment/survival metrics
- Keyboard navigation (← →) for quick cluster browsing
- Real-time metrics display (p-values, effect sizes, proportions/survival data)

## 🌩️ Lambda Labs Cloud GPU Files

The following files enable GPU clustering on Lambda Labs cloud instances:

| File | Description |
|------|-------------|
| `05_UMAPKmeans_LL.py` | **NEW!** Main single GPU clustering script with UMAP dimensions support |
| `lambda_setup.sh` | Automated environment setup (cuML, RAPIDS, dependencies) |
| `upload_to_lambda.sh` | Standard file upload script with progress tracking |
| `upload_to_lambda_custom.sh` | Server-to-server transfer script for large files |
| `quick_test.py` | GPU validation and .npz file testing |
| `convert_npz_to_float32.py` | Convert large .npz files to save 50% upload time |
| `requirements_lambda.txt` | Python dependencies for Lambda Labs |
| `optimize_validation_parameters.py` | **NEW!** Automatic parameter optimization for validation scores |

### Benefits of Lambda Labs GPU
- **Cost**: $1-35 total for clustering (vs $1000+ for local GPU)
- **Speed**: Single GPU A100s process 200M+ cells in 2-3 hours
- **Scalability**: Handle 100GB+ datasets with chunked processing
- **Memory Efficiency**: Optimized single GPU with aggressive cleanup
- **Convenience**: No local GPU setup required
- **Flexibility**: Support for 1D-20D+ UMAP dimensions

## 🔧 Configuration

### Environment Variables
```bash
export HUGGING_FACE_TOKEN="your_token"
export MODEL_PATH="./models/he_heavy_augment.pb"
export TILES_OUTPUT="./output/tiles"
```

### Key Parameters

#### Core Clustering Parameters
- **Resolution**: 0.15-0.3 (lower = fewer, more stable clusters)
- **K-neighbors**: 15-30 (graph connectivity)
- **Batch Size**: Adjust based on GPU memory (32-128)
- **Tile Size**: 224x224 pixels (UNI2 input requirement)

#### Advanced Options (NEW!)
- **`--skip-lisi-optimization`**: Skip expensive LISI computation for speed
- **`--skip-high-resolution`**: Use only crude clustering for better validation
- **`--validation-test-fraction`**: Fraction for validation testing (0.1-0.2)
- **`--validation-pca-components`**: PCA dimensions for validation (30-100)
- **`--seed-cluster-validation`**: Enable reproducibility assessment

## 🎯 Survival Analysis Integration

After completing Phase 2 clustering, run the interactive survival analysis:

```bash
# Run survival analysis on optimized results
python interactive_survival_umap_analysis.py \
    --clustering-dir ./output/phase2_results_optimized_params \
    --phase1-dir ./output/phase1_results \
    --survival-threshold 12 \
    --output-dir survival_analysis_optimized
```

**Features:**
- Interactive HTML interface with clickable UMAP/t-SNE plots
- Kaplan-Meier survival curves for each cluster
- Statistical significance testing (Mann-Whitney U, Chi-square)
- 200 representative cell samples per cluster (increased from 50)
- Automatic detection of optimized clustering results
- Compatible with disabled `final_features.npz` for faster transfers

## 📁 Output Structure

```
output/
├── tiles/                          # Extracted cell tiles
│   └── [slide_name]/
│       └── [annotation]/
│           └── *.jpg
├── features/                       # UNI2 features
│   ├── features.csv
│   └── [slide_name]_features.csv
├── clustering_results/             # Local analysis results
│   ├── umap_3d_clusters.png
│   ├── elbow_analysis.png
│   ├── final_results.csv
│   └── analysis_summary.json
├── lambda_clustering_results/      # Lambda Labs results
│   ├── clustering_results.csv     # Complete results with metadata
│   ├── umap_embedding.csv         # 3D UMAP coordinates
│   ├── cluster_centers.csv        # Cluster centroids
│   ├── clustering_metadata.json   # Performance metrics
│   ├── umap_3d_clusters.png      # 3D visualization
│   └── cluster_distribution.png   # Cluster size analysis
├── diagnostic_analysis_results/    # Interactive cluster visualizations
│   ├── index.html                 # 🌐 Main interactive interface
│   ├── cluster_XX_cancer_interactive.html  # Cluster pages (50 tiles)
│   ├── cluster_XX_cancer_samples.png       # Static PNG versions
│   ├── cluster_proportions_heatmap.png     # Statistical analysis
│   ├── volcano_plot.png           # Significance volcano plot
│   ├── comprehensive_analysis.png # Multi-panel analysis
│   └── analysis_summary.json      # Complete statistical results
├── survival_analysis_results/      # Survival clustering analysis
│   ├── survival_cluster_analysis_results.csv
│   ├── kaplan_meier_cluster_XX.png # Survival curves by cluster
│   ├── survival_statistical_analysis.png
│   ├── analysis_dataset.csv       # Processed survival data
│   └── interactive_survival_clusters/  # Interactive HTML survival interface
│       ├── survival_index.html    # 🌐 Main survival navigation interface
│       ├── cluster_XX_good_survival_survival_interactive.html  # Good survival clusters
│       ├── cluster_XX_bad_survival_survival_interactive.html   # Bad survival clusters
│       └── [50 tiles per significant cluster with survival metrics]
├── interactive_survival_umap_results/  # 🎯 NEW: Ultimate interactive interface
│   ├── interactive_survival_umap.html  # 🌟 Main UMAP + survival interface
│   ├── survival_curves/            # Kaplan-Meier curves for all clusters
│   │   └── survival_curve_cluster_XX.png
│   ├── cluster_samples/            # Copied cell sample tiles
│   │   └── cluster_XX/
│   │       └── [200 representative tiles]
│   ├── umap_2d_coordinates.csv     # Generated UMAP coordinates (if needed)
│   ├── cluster_survival_analysis_results.csv  # Statistical results
│   ├── survival_data.json          # Survival curves data for web interface
│   └── analysis_summary.json       # Complete analysis metadata
└── qc_thumbnails/                  # Quality control images
    ├── [slide_name]_qc_thumbnail.jpg
    └── qc_summary.txt
```

## 🐛 Troubleshooting

### Common Issues

**GPU Out of Memory**
```bash
# Reduce batch size
python 03_uni2_feature_extraction_OPTIMIZED.py --batch_size 16

# Use CPU fallback
python 03_uni2_feature_extraction.py --batch_size 8
```

**QuPath Script Errors**
```bash
# Check QuPath project path
ls -la QuPath_MP_PDAC500/project.qpproj

# Verify StarDist extension installed
# In QuPath: Extensions > Manage extensions
```

**Missing Dependencies**
```bash
# Install GPU acceleration
pip install cuml cudf

# Install visualization dependencies
pip install plotly matplotlib seaborn
```

## 📖 Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{pank_pipeline_2024,
  title={PANK: Pancreatic Cancer Histopathology Analysis Pipeline},
  author={Pelloux, Maxence},
  year={2024},
  url={https://github.com/your-repo/THESIS_PANK_DEV}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📞 Support

For questions and support:
- **Email**: mpelloux1@chu-grenoble.fr

---

**⚡ Quick Start**: 
1. **Basic Pipeline**: Follow Steps 0-3 for feature extraction
2. **🚀 NEW: UMAP + HDBSCAN with Multiplicative Scoring (REVOLUTIONARY 2024)**: State-of-the-art clustering with intelligent optimization
   ```bash
   # Revolutionary UMAP + HDBSCAN with multiplicative scoring
   python 07_hdbscan_clustering_gpu.py \
       --input ./output/features/ \
       --optimize-optuna \
       --umap-components 50 \
       --umap-neighbors 15 \
       --generate-quality-report
   ```
3. **🧬 Alternative: Hierarchical Clustering with SnapATAC2**: GPU-accelerated clustering with batch effect correction
   ```bash
   # Phase 1: Per-slide clustering
   python 06_KNNLeiden_clustering_per_slide.py \
       --features-dir ./output/features/ \
       --k-neighbors 30,40,50 \
       --crude-resolutions 0.1,0.2,0.3,0.4,0.5 \
       --gpu-mode
   
   # Phase 2: Simple global clustering with KNN + Leiden
   # 🆕 Now saves fitted UMAP model (2D or 3D) for tile projection
   python 06_KNNLeiden_clustering_global.py \
       --phase1-dir phase1_results \
       --k-neighbors 40 \
       --resolution 0.3 \
       --gpu-mode \
       --umap-3d  # Optional: Generate 3D UMAP instead of 2D
   
   # Phase 3: Project all non-sampled tiles to global clusters (NEW! 🎯)
   # 🆕 Uses fitted UMAP model from Phase 2 (2D or 3D matching)
   python 09_project_tiles_to_global_clusters.py \
       --phase1-dir phase1_results \
       --global-results global_clustering_results \
       --features-dir ./output/features/ \
       --method mlp \
       --gpu-mode \
       --umap-3d  # Optional: Use 3D UMAP (must match Phase 2)
   ```
4. **Interactive Visualizations**: Run Step 5a-5b for diagnostic analysis with modern HTML interface
5. **Survival Analysis**: Run Step 5c for interactive survival outcome analysis with 50 tiles per cluster
6. **🎯 Ultimate UMAP + Survival Interface**: Run Step 5d for the most advanced interactive analysis
7. **Cloud GPU**: See Step 4b for complete Lambda Labs clustering guide

**🌐 Interactive Interfaces**:
- **Diagnostic**: `diagnostic_analysis_results/index.html` - Cancer vs No-cancer associations
- **Survival**: `survival_analysis_results/interactive_survival_clusters/survival_index.html` - Survival outcome associations
- **🌟 Ultimate UMAP + Survival**: `interactive_survival_umap_results/interactive_survival_umap.html` - UMAP spatial + survival + morphology

For detailed examples and troubleshooting, see the comprehensive guides above.

## 📊 Advanced Analysis Scripts

### 08_diagnosis_stats.py - Diagnosis Statistics Analysis

Performs comprehensive statistical analysis of cluster-diagnosis associations with automatic survival data creation.

**Key Features:**
- **Univariate Analysis**: Fisher's exact test for each cluster
- **Multivariate Analysis**: Logistic regression and cluster combinations
- **SHAP Analysis**: Interpretable machine learning explanations
- **Survival Data Creation**: Automatic Excel file generation combining clinical data with cluster proportions
- **Comprehensive Visualizations**: Heatmaps, volcano plots, ROC curves

**Usage:**
```bash
# Basic analysis
python 08_diagnosis_stats.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --output-dir diagnosis_stats_results \
    --univariate --multivariate

# With custom clinical file
python 08_diagnosis_stats.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --output-dir diagnosis_stats_results \
    --univariate --multivariate \
    --clinical-file path/to/clinical_data.xlsx

# Analysis on projected tiles (from script 09)
python 08_diagnosis_stats.py \
    --clustering-results tile_projection_results/projected_tiles.csv \
    --output-dir diagnosis_stats_projected \
    --univariate --multivariate
```

**Output Files:**
- `survival_data.xlsx` - Clinical data combined with cluster proportions (PATH_ID, Gender, DOB, SURGERY_SPECIMEN, DATE_DIAGNOSIS, Cluster1, Cluster2, ...)
- `univariate_analysis.csv` - Fisher's exact test results
- `multivariate_coefficients.csv` - Logistic regression coefficients
- `shap_summary_plot.png` - SHAP feature importance
- `slide_composition_heatmap.png` - Cluster abundance per slide
- `diagnostic_composition_heatmap.png` - Cluster abundance by diagnosis

### 09_project_tiles_to_global_clusters.py - Tile Projection

Projects all non-sampled tiles from per-slide clustering results into the global clustering space.

**Key Features:**
- **Three Projection Methods**: Brute mapping, KNN classification, MLP neural network
- **GPU Acceleration**: CUDA support for neural networks
- **Memory-Efficient Processing**: Streaming processing for large datasets
- **UMAP Visualization**: Projects tiles to UMAP space using fitted model
- **Compatible Output**: Results compatible with diagnosis statistics analysis

**Usage:**
```bash
# MLP neural network (most accurate)
python 09_project_tiles_to_global_clusters.py \
    --phase1-dir phase1_results \
    --global-results global_clustering_results \
    --features-dir path/to/original/csvs \
    --method mlp \
    --gpu-mode

# KNN classification (balanced speed/accuracy)
python 09_project_tiles_to_global_clusters.py \
    --phase1-dir phase1_results \
    --global-results global_clustering_results \
    --features-dir path/to/original/csvs \
    --method knn \
    --knn-neighbors 15

# Follow-up diagnostic analysis
python 08_diagnosis_stats.py \
    --clustering-results tile_projection_results/projected_tiles.csv \
    --output-dir diagnosis_stats_projected \
    --univariate --multivariate
```

### Step 5: Interactive Cluster Visualization

Analyze and visualize clustering results with interactive HTML interface:

#### 5a. Full Diagnostic Analysis
```bash
python cluster_diagnostic_analysis.py \
    --clustering-results ./output/clustering_results.csv \
    --output-dir ./diagnostic_analysis_results \
    --all-clusters
```

## 🌩️ Advanced Features



## 🎯 Quick Start

**Complete Pipeline**:
1. **Steps 0-4**: Run traditional pipeline for clustering analysis
2. **Step 5**: Run interactive visualizations and survival analysis



