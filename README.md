# PANK: Pancreatic Cancer Histopathology Analysis Pipeline

A comprehensive pipeline for automated analysis of pancreatic cancer (PDAC) histopathology slides using deep learning-based segmentation, feature extraction, and clustering.

## 🔬 Overview

This pipeline processes whole slide images (WSI) through:
- **Tissue Segmentation**: TRIDENT for automated tissue detection
- **Cell Segmentation**: StarDist for nucleus detection
- **Feature Extraction**: UNI2 foundation model for cell-level features
- **Clustering Analysis**: Unified crude + high resolution clustering with LISI optimization and seedCluster validation for cell phenotype discovery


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

#### 🧬 Unified Crude + High Resolution Clustering (RECOMMENDED - NEW! 🚀)

**🎯 Direct Approach Following Scientific Best Practices**

**🚨 IMPORTANT**: The previous per-slide → global approach had fragmentation issues that destroyed global structure. The new unified approach follows the original scientific recommendation correctly by processing ALL data together.

**✅ Key Advantages of Unified Approach:**
- **Maintains global structure**: No fragmentation from per-slide processing
- **Better LISI optimization**: Computed on complete dataset
- **Higher reproducibility**: >90% seedCluster validation achievable
- **Simpler workflow**: Single script instead of two-phase pipeline
- **Scientific validity**: Follows published clustering best practices

**🚀 New Unified Implementation (2024)**:
- **Unified data loading**: Load ALL features at once (no per-slide fragmentation)
- **Global crude clustering**: LISI optimization on complete dataset
- **High resolution clustering**: Loop through crude clusters with higher resolution
- **seedCluster validation**: Comprehensive parameter optimization for >90% reproducibility
- **GPU acceleration**: Full cuML/RAPIDS support with CPU fallback

##### Quick Start - Unified Approach:
```bash
# Basic usage (replaces both Phase 1 + Phase 2)
python 06_KNNLeidenUnified_crude_high_clustering.py \
    --features-dir ./output/features/ \
    --gpu-mode

# Advanced with optimization
python 06_KNNLeidenUnified_crude_high_clustering.py \
    --features-dir ./output/features/ \
    --crude-resolutions 0.1,0.2,0.3,0.4,0.5 \
    --high-resolution-factor 1.5 \
    --optimize-seed-cluster \
    --target-reproducibility 0.9 \
    --gpu-mode

# Memory-constrained usage
python 06_KNNLeidenUnified_crude_high_clustering.py \
    --features-dir ./output/features/ \
    --max-cells 500000 \
    --crude-resolutions 0.2,0.3,0.4 \
    --gpu-mode
```

##### Algorithm Details:

**Step 1: Unified Data Loading**
```bash
# Loads ALL features at once (key difference from per-slide approach)
# Maintains global cell neighborhood structure throughout
```

**Step 2: Crude Clustering with LISI Optimization**
```bash
# Tests multiple resolutions on FULL dataset
# Selects optimal resolution using normalized LISI score
# No fragmentation issues
```

**Step 3: High Resolution Clustering**
```bash
# Loops through each crude cluster
# Applies higher resolution clustering to subsets
# Maps results back to global space
```

**Step 4: seedCluster Validation**
```bash
# Tests multiple parameter combinations
# Targets >90% reproducibility
# Methods: euclidean, pearson, spearman
# PCA options: True/False with different components
```

##### Output Structure:
```
unified_clustering_results/
├── unified_clustering_results.csv      # 🎯 MAIN RESULT: Complete clustering
├── unified_metadata.json               # Comprehensive analysis metadata
├── unified_clustering_visualization.png # 4-panel comparison visualization
├── cluster_size_distributions.png      # Crude vs final cluster analysis
└── umap_coordinates.csv               # 2D coordinates for interactive viz
```

##### Key Results Columns:
| Column | Description |
|--------|-------------|
| `tile_filename` | Original tile filename |
| `slide_name` | Source slide identifier |
| `diagnostic` | Diagnostic category (Cancer100, NoCancer200, etc.) |
| `diagnostic_category` | Simplified category (Cancer, NoCancer) |
| `crude_cluster_id` | Crude clustering result |
| `final_cluster_id` | Final high-resolution clustering result |

##### Parameter Recommendations:

**Crude Resolutions**
- **Default**: `0.1,0.2,0.3,0.4,0.5`
- **Purpose**: LISI optimization selects the best resolution automatically
- **Lower values**: Fewer, more stable clusters
- **Higher values**: More clusters, potentially over-segmented

**High Resolution Factor**
- **Default**: `1.5`
- **Range**: `1.2-3.0`
- **Controls**: Granularity of subclustering within crude clusters

**seedCluster Validation**
- **Target**: `>90%` reproducibility
- **Enable with**: `--optimize-seed-cluster`
- **Automatically tests**: Method, PCA settings, scaling options

##### Migration from Previous Approach:

| **Previous (Per-slide → Global)** | **New (Unified)** |
|-----------------------------------|-------------------|
| ❌ Two-phase pipeline | ✅ Single unified script |
| ❌ Fragmented data processing | ✅ Unified data loading |
| ❌ Lost global structure | ✅ Maintains global neighborhoods |
| ❌ Poor seedCluster validation | ✅ >90% reproducibility target |
| ❌ Complex workflow | ✅ Simple direct approach |

```bash
# OLD (problematic):
python lambda_KNNLeiden_clustering_per_slide.py --features-dir ./output/features/
python lambda_KNNLeiden_clustering_global.py --phase1-dir phase1_results

# NEW (recommended):
python 06_KNNLeidenUnified_crude_high_clustering.py --features-dir ./output/features/
```

##### Prerequisites:
```bash
# Standard dependencies
pip install scanpy igraph-python leidenalg umap-learn

# For GPU acceleration
conda install -c rapidsai cuml rapids-singlecell

# For LISI and seedCluster validation
pip install scikit-learn scipy
```

**Expected Results:**
- **Better clustering quality**: Global structure preserved
- **Higher reproducibility**: >90% seedCluster validation achievable
- **300-500 high-quality clusters**: Fine-grained biological subtypes
- **Simplified workflow**: No intermediate consolidation steps
- **Comprehensive validation**: Built-in parameter optimization

---

#### 🔄 Legacy Approaches (For Reference)

The following approaches are maintained for compatibility but **NOT RECOMMENDED** for new analyses due to fragmentation issues:

##### Legacy Phase 1: Per-Slide Clustering (Fragmentation Issues)
```bash
# NOT RECOMMENDED - causes fragmentation
python lambda_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --crude-resolutions 0.1,0.2,0.3,0.4,0.5 \
    --high-resolution-factor 2.0 \
    --gpu-mode
```

##### Legacy Phase 2: Global Consolidation (Poor Performance)
```bash
# NOT RECOMMENDED - cannot recover lost structure
python lambda_KNNLeiden_clustering_global.py \
    --phase1-dir phase1_results \
    --crude-resolutions 0.1,0.2,0.3 \
    --seed-cluster-validation \
    --gpu-mode
```

---

#### 4a. Traditional UMAP + K-means Clustering
```bash
python 05_clustering_analysis_phase1.py \
    --features_dir ./output/features \
    --output_dir ./output/clustering_results
```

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

# 4. Run clustering
python lambda_labs_clustering.py --npz-file your_file.npz --k 40

# 5. Download results
scp -r ubuntu@YOUR_LAMBDA_IP:~/lambda_clustering_results/ ./
```

##### Instance Recommendations

| Dataset Size | Instance | GPU | Cost/hour | Total Cost | Time |
|--------------|----------|-----|-----------|------------|------|
| < 5M cells | 1x A10 | 24GB | $0.75 | $1-2 | 15min |
| 5-20M cells | 1x A100 | 40GB | $1.10 | $2-4 | 25min |
| 20-100M cells | 1x A100 | 80GB | $1.85 | $4-8 | 40min |
| **100GB+ datasets** | **8x A100** | **320GB** | **$8-12** | **$20-35** | **2-3h** |

##### Multi-GPU for Large Datasets (137GB+)
For very large datasets, use multi-GPU processing:

```bash
# For 100GB+ datasets - use multi-GPU mode
python lambda_labs_clustering.py \
    --npz-file your_large_file.npz \
    --multi-gpu \
    --chunk-size-gb 25 \
    --k 40

# Features:
# ✅ No sampling required - processes entire dataset
# ✅ Distributed GPU computing across 4-8 GPUs  
# ✅ Memory-efficient chunked processing
# ✅ Automatic fallback to single GPU if needed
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
# Basic usage (auto-detects best mode)
python lambda_labs_clustering.py --npz-file file.npz

# Advanced options
python lambda_labs_clustering.py \
    --npz-file file.npz \
    --k 40 \                           # Number of clusters
    --multi-gpu \                      # Force multi-GPU mode
    --chunk-size-gb 20 \               # Memory per chunk  
    --output-dir results \             # Output directory
    --skip-viz \                       # Skip visualizations (faster)
    --use-cache \                      # Use cached data (2nd run)
    --cache-file data_cache.pkl        # Cache file location
```

##### Caching for Multiple Runs
For testing different parameters on the same dataset:

```bash
# First run - creates cache automatically
python lambda_labs_clustering.py --npz-file large_file.npz --k 30

# Subsequent runs - use cache (skip 20min data loading!)
python lambda_labs_clustering.py --use-cache --k 40
python lambda_labs_clustering.py --use-cache --k 50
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

# Or increase sampling for UMAP
--max-umap-samples 1000000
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

#### 4c. Cherry-Picked Slides Analysis
```bash
./run_cherry_picked_clustering.sh
# Or manually:
python 05_clustering_analysis_cherry_picked.py
```

**Prerequisites**: 
- Feature extraction completed
- GPU recommended for large datasets
- For Lambda Labs: Account and credits

### Step 5: Interactive Cluster Visualization (NEW! 🎨)

Analyze and visualize clustering results with interactive HTML interface:

#### 5a. Full Diagnostic Analysis
```bash
python cluster_diagnostic_analysis.py \
    --clustering-results ./output/clustering_results.csv \
    --output-dir ./diagnostic_analysis_results \
    --all-clusters
```

#### 5b. Single Cluster Analysis
```bash
python cluster_diagnostic_analysis.py \
    --clustering-results ./output/clustering_results.csv \
    --single-cluster 15 \
    --output-dir ./single_cluster_analysis
```

#### 5c. Interactive Survival Analysis (NEW! 💊)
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

#### 5d. Interactive Survival UMAP Analysis (NEW! 🎯)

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
| `lambda_labs_clustering.py` | Main GPU clustering script with multi-GPU support |
| `lambda_setup.sh` | Automated environment setup (cuML, RAPIDS, dependencies) |
| `upload_to_lambda.sh` | Standard file upload script with progress tracking |
| `upload_to_lambda_custom.sh` | Server-to-server transfer script for large files |
| `quick_test.py` | GPU validation and .npz file testing |
| `convert_npz_to_float32.py` | Convert large .npz files to save 50% upload time |
| `requirements_lambda.txt` | Python dependencies for Lambda Labs |
| `optimize_validation_parameters.py` | **NEW!** Automatic parameter optimization for validation scores |

### Benefits of Lambda Labs GPU
- **Cost**: $1-35 total for clustering (vs $1000+ for local GPU)
- **Speed**: Multi-GPU A100s process 200M+ cells in 2-3 hours
- **Scalability**: Handle 100GB+ datasets without sampling
- **Multi-GPU**: Distributed processing across 4-8 GPUs
- **Convenience**: No local GPU setup required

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
2. **🧬 NEW: Unified Crude + High Resolution Clustering**: Scientifically robust clustering with LISI optimization
   ```bash
   # Single unified approach (replaces previous two-phase pipeline)
   python 06_KNNLeidenUnified_crude_high_clustering.py \
       --features-dir ./output/features/ \
       --crude-resolutions 0.1,0.2,0.3,0.4,0.5 \
       --high-resolution-factor 1.5 \
       --optimize-seed-cluster \
       --target-reproducibility 0.9 \
       --gpu-mode
   ```
3. **Interactive Visualizations**: Run Step 5a-5b for diagnostic analysis with modern HTML interface
4. **Survival Analysis**: Run Step 5c for interactive survival outcome analysis with 50 tiles per cluster
5. **🎯 Ultimate UMAP + Survival Interface**: Run Step 5d for the most advanced interactive analysis
6. **Cloud GPU**: See Step 4b for complete Lambda Labs clustering guide

**🚨 MIGRATION NOTE**: The new unified approach replaces the previous per-slide → global pipeline that had fragmentation issues.

**🌐 Interactive Interfaces**:
- **Diagnostic**: `diagnostic_analysis_results/index.html` - Cancer vs No-cancer associations
- **Survival**: `survival_analysis_results/interactive_survival_clusters/survival_index.html` - Survival outcome associations
- **🌟 Ultimate UMAP + Survival**: `interactive_survival_umap_results/interactive_survival_umap.html` - UMAP spatial + survival + morphology

For detailed examples and troubleshooting, see the comprehensive guides above.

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



