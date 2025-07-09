# PANK: Pancreatic Cancer Histopathology Analysis Pipeline

A comprehensive pipeline for automated analysis of pancreatic cancer (PDAC) histopathology slides using deep learning-based segmentation, feature extraction, and clustering.

## 🔬 Overview

This pipeline processes whole slide images (WSI) through:
- **Tissue Segmentation**: TRIDENT for automated tissue detection
- **Cell Segmentation**: StarDist for nucleus detection
- **Feature Extraction**: UNI2 foundation model for cell-level features
- **Clustering Analysis**: UMAP + K-means for cell phenotype discovery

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

#### 4b. Lambda Labs Cloud GPU (NEW! 🚀)
For large datasets or if no local GPU available:

```bash
# 1. Convert features to float32 (optional, saves 50% upload time)
python convert_npz_to_float32.py --input combined_features.npz --output combined_features_float32.npz

# 2. Upload to Lambda Labs instance
./upload_to_lambda.sh YOUR_LAMBDA_IP combined_features_float32.npz

# 3. On Lambda Labs instance
./lambda_setup.sh                    # One-time setup
source activate_gpu_env.sh           # Activate environment
python lambda_labs_clustering.py --npz-file combined_features_float32.npz
```

**See `README_LAMBDA.md` for complete Lambda Labs guide**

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

## 🌩️ Lambda Labs Cloud GPU Files (NEW!)

The following files enable GPU clustering on Lambda Labs cloud instances:

| File | Description |
|------|-------------|
| `lambda_labs_clustering.py` | Main GPU clustering script optimized for cloud instances |
| `lambda_setup.sh` | Automated environment setup (cuML, RAPIDS, dependencies) |
| `upload_to_lambda.sh` | Automated file upload script with progress tracking |
| `quick_test.py` | GPU validation and .npz file testing |
| `convert_npz_to_float32.py` | Convert large .npz files to save 50% upload time |
| `requirements_lambda.txt` | Python dependencies for Lambda Labs |
| `GUIDE_LAMBDA_LABS.md` | Complete step-by-step Lambda Labs guide |
| `README_LAMBDA.md` | Quick reference for Lambda Labs workflow |

### Benefits of Lambda Labs GPU
- **Cost**: $1-5 total for clustering (vs $1000+ for local GPU)
- **Speed**: A100 80GB processes 20M+ cells in 30-40 minutes
- **Scalability**: Handle datasets too large for local memory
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
4. **Cloud GPU**: See `README_LAMBDA.md` for Lambda Labs clustering

**🌐 Interactive Interfaces**:
- **Diagnostic**: `diagnostic_analysis_results/index.html` - Cancer vs No-cancer associations
- **Survival**: `survival_analysis_results/interactive_survival_clusters/survival_index.html` - Survival outcome associations

For detailed examples, see [examples/quickstart.md](examples/quickstart.md)
