# PANK: Pancreatic Cancer Histopathology Analysis Pipeline

A comprehensive pipeline for automated analysis of pancreatic cancer (PDAC) histopathology slides using deep learning-based segmentation, feature extraction, and clustering.

## 🔬 Overview

This pipeline processes whole slide images (WSI) through:
- **Tissue Segmentation**: TRIDENT for automated tissue detection
- **Cell Segmentation**: StarDist for nucleus detection
- **Feature Extraction**: UNI2 foundation model for cell-level features
- **Clustering Analysis**: UMAP + K-means for cell phenotype discovery
- **🆕 Clinical K Optimization**: Choose optimal k based on clinical significance (NEW!)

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

#### 4a. Local GPU Analysis (Recommended)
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
    --cluster-samples-dir ./cluster_samples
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

### ✨ Interactive Visualization Features

#### Diagnostic Analysis Features
| Feature | Description |
|---------|-------------|
| **50 Tiles per Cluster** | Display up to 50 representative cell tiles (increased from 9) |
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
| **50 Tiles per Cluster** | Display up to 50 representative cell tiles per survival-associated cluster |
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
- iframe displaying cluster details with 50 representative tiles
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
- **Batch Size**: Adjust based on GPU memory (32-128)
- **UMAP Neighbors**: 15 (default, good for most datasets)
- **Cluster Range**: 5-100 (automatic elbow detection)
- **Tile Size**: 224x224 pixels (UNI2 input requirement)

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
1. **Basic Pipeline**: Follow Steps 0-4 for core analysis
2. **Interactive Visualizations**: Run Step 5a-5b for diagnostic analysis with modern HTML interface
3. **Survival Analysis**: Run Step 5c for interactive survival outcome analysis with 50 tiles per cluster
4. **Cloud GPU**: See Step 4b for complete Lambda Labs clustering guide

**🌐 Interactive Interfaces**:
- **Diagnostic**: `diagnostic_analysis_results/index.html` - Cancer vs No-cancer associations
- **Survival**: `survival_analysis_results/interactive_survival_clusters/survival_index.html` - Survival outcome associations

For detailed examples and troubleshooting, see the comprehensive guides above.

### Step 5: Clinical Significance-Based K Optimization (NEW! 🎯)

**Revolutionary Approach**: Instead of using elbow method (which optimizes clustering geometry), optimize the number of clusters based on clinical statistical significance for survival outcomes.

#### 5a. Clinical K Optimization (Supervisor's Idea)
```bash
# Test k values from 20 to 60 and choose based on survival associations
./run_clinical_k_optimization.sh

# Custom k range and parameters
./run_clinical_k_optimization.sh \
    -k 15 50 5 \
    -t 18 \
    -f your_features.npz \
    -s your_survival_data.xlsx

# Manual execution
python optimize_clusters_for_clinical_significance.py \
    --features-npz combined_features.npz \
    --survival-data data_clinical_outcomes.xlsx \
    --k-range 20 60 5 \
    --survival-threshold 12 \
    --output-dir clinical_optimization_results
```

**Key Innovation**: 
- **Traditional Elbow Method**: Optimizes intra/inter-cluster variance (geometric quality)
- **Clinical Optimization**: Optimizes statistical significance for survival associations
- **Result**: "Breaks apart" cancer clusters that were grouped together but have different survival profiles

**Prerequisites**: 
- Feature extraction completed (combined_features.npz)
- Clinical outcomes data with PATHID, DEATH, MONTHS_FU columns
- Previous clustering results for comparison

#### 5b. Understanding Clinical K Optimization Results

```bash
clinical_optimization_results/
├── clinical_k_optimization.png         # 📊 Optimization curves (4-panel plot)
├── k_optimization_metrics.csv          # 📈 Detailed metrics for all k values
├── optimization_summary.json           # 🏆 Summary with optimal k
├── optimal_clustering_k{K}.csv         # 🔬 Final clustering with optimal k
└── survival_statistics_k{K}.csv        # 💊 Survival associations per cluster
```

**Optimization Metrics**:
| Metric | Description | 
|--------|-------------|
| **Clinical Significance Score** | Combined score (higher = better k) |
| **Significant Clusters** | Number of clusters with p < 0.05 for survival |
| **Mean Effect Size** | Average Cohen's d for survival associations |
| **Proportion Significant** | Percentage of clusters that are clinically relevant |

**Example Results**:
- Traditional elbow method might choose k=40
- Clinical optimization might choose k=52 because it better separates cancer subtypes with different survival outcomes
- You get more clusters that are statistically significant for survival prediction

#### 5c. Compare Clinical vs Traditional K

```bash
# After clinical optimization, compare with traditional k=40
python survival_clustering_analysis_simplified.py \
    --clustering-results clinical_optimization_results/optimal_clustering_k52.csv \
    --survival-data data_clinical_outcomes.xlsx \
    --output-dir clinical_k52_survival_analysis

# Compare with traditional k=40 results
python survival_clustering_analysis_simplified.py \
    --clustering-results output/clustering_results.csv \
    --survival-data data_clinical_outcomes.xlsx \
    --output-dir traditional_k40_survival_analysis
```

### Step 6: Interactive Cluster Visualization (Enhanced with Clinical K)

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
    --cluster-samples-dir ./cluster_samples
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

### ✨ Clinical K Optimization Features (NEW! 🎯)

#### Supervisor's Innovation Implementation
| Feature | Description |
|---------|-------------|
| **Clinical Significance Score** | Combines p-values, effect sizes, and proportion of significant clusters |
| **K Range Testing** | Tests multiple k values (e.g., 20-60) systematically |
| **Mann-Whitney Optimization** | Chooses k that maximizes survival association significance |
| **Cancer Subtype Discovery** | "Breaks apart" merged cancer clusters with different survival profiles |
| **Comparative Analysis** | Compare clinical-optimized k vs traditional elbow method k |
| **Statistical Validation** | Multiple testing correction and effect size calculations |

#### Why This Matters Clinically
- **Problem**: Elbow method k=40 might merge cancer clusters with different survival
- **Solution**: Clinical optimization might choose k=52 to separate these survival-distinct subtypes
- **Benefit**: Better survival prediction and biological insight into cancer heterogeneity
- **Example**: Traditional clustering might group "aggressive cancer" and "slow-growing cancer" together, while clinical optimization separates them

#### Generated Visualizations

```
clinical_optimization_results/
├── clinical_k_optimization.png         # 4-panel optimization plot:
│   ├── Panel 1: Clinical Significance Score vs k (main optimization criterion)  
│   ├── Panel 2: Number of Significant Clusters vs k
│   ├── Panel 3: Mean Effect Size vs k
│   └── Panel 4: Proportion of Significant Clusters vs k
├── k_optimization_metrics.csv          # Tabular results for all k values
├── optimization_summary.json           # Machine-readable summary
└── [survival analysis results for optimal k]
```

**Interpretation Guide**:
- **Peak in Clinical Significance Score** = Optimal k for your clinical question
- **Higher Significant Clusters** = More biologically relevant clusters  
- **Larger Effect Sizes** = Stronger survival associations
- **Red dashed line** = Selected optimal k across all plots

## 🌩️ Advanced Features

### Clinical K Optimization Files (NEW!)

| File | Description |
|------|-------------|
| `optimize_clusters_for_clinical_significance.py` | Main clinical optimization script |
| `run_clinical_k_optimization.sh` | Automated runner with parameter validation |
| Clinical optimization implementation of supervisor's idea |

### Benefits of Clinical K Optimization
- **Precision**: Choose k based on your specific clinical question (survival)
- **Discovery**: Identify cancer subtypes with distinct survival profiles  
- **Validation**: Statistical validation of clinical relevance
- **Innovation**: Go beyond geometric clustering to clinically-informed clustering

## 🎯 Quick Start Enhanced

**Enhanced Pipeline**:
1. **Steps 0-4**: Run traditional pipeline (elbow method k=40)
2. **Step 5a**: Run clinical k optimization to find clinically-optimal k
3. **Step 5b**: Compare clinical-optimal vs traditional k
4. **Step 5c**: Use optimal k for final survival analysis

**🚀 Super Quick Start**:
```bash
# 1. Traditional clustering
./run_pipeline_05_clustering_analysis.sh

# 2. NEW! Clinical k optimization  
./run_clinical_k_optimization.sh

# 3. Compare results
# Traditional: survival_analysis_results/ (k=40)
# Clinical: clinical_optimization_results/ (k=optimal)
```

## 💡 Supervisor's Innovation Explained

**The Problem**: 
- Elbow method optimizes clustering based on feature variance
- But our goal is clinical significance (survival prediction)
- k=40 might be geometrically optimal but clinically suboptimal

**The Solution**:
- Test multiple k values (20, 25, 30, 35, 40, 45, 50, 55, 60...)
- For each k, calculate survival associations (Mann-Whitney U tests)
- Choose k that maximizes clinical statistical significance
- "Cumulate average scores" across all clusters

**The Benefit**:
- "Break apart" cancer clusters that were merged due to geometric similarity
- But have different survival profiles (biological reality)
- Better survival prediction and biological insight

**Example**:
```
Traditional k=40: 
  - Cluster 15: Mixed cancer (good + bad survival, p=0.3)
  
Clinical k=52:
  - Cluster 15a: Aggressive cancer subtype (bad survival, p=0.001)  
  - Cluster 15b: Indolent cancer subtype (good survival, p=0.002)
```

**Usage**:
```bash
# Quick test
./run_clinical_k_optimization.sh -k 20 50 5

# Full optimization
./run_clinical_k_optimization.sh
```

**🎯 This implements your supervisor's brilliant idea of optimizing clustering for clinical relevance rather than just mathematical optimality!**

