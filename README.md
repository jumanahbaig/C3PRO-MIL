# Cellular Level Analysis Pipeline For Pathology Diagnosis and Prognosis Prediction

![ChatGPT Image May 30, 2025 at 04_04_05 PM](https://github.com/user-attachments/assets/7d9c9036-5df3-4d95-879d-a9203c68da14)

A comprehensive pipeline for cell analysis in H&E stained images, including tissue segmentation, cell detection, tile extraction, feature extraction, and clustering analysis using deep learning models.

## Overview

This pipeline processes whole-slide images through several automated steps:

1. **Tissue Segmentation** (TRIDENT) - Identifies tissue regions
2. **Cell Detection** (StarDist) - Detects individual cells within tissue
3. **Tile Extraction** - Extracts 224x224 patches around each cell
4. **Feature Extraction** (UNI2-h) - Generates embeddings for each tile
5. **Clustering & Visualization** (UMAP + K-means) - Groups similar cells

## Quick Start

### Prerequisites
- Linux/Unix system with Python 3.8+
- QuPath 0.5.1+ installed
- NVIDIA GPU with CUDA (recommended)
- HuggingFace account and API token
- **RAPIDS cuML for GPU acceleration** (optional but recommended for Phase 1)

#### GPU Acceleration Setup (Recommended)
For 40-100x faster clustering on large datasets:
```bash
# Install RAPIDS cuML for GPU-accelerated K-means
./install_gpu_acceleration.sh

# Test GPU acceleration
python -c "from cuml.cluster import KMeans; print('✅ GPU acceleration ready!')"
```

### Installation
```bash
git clone <repository-url>
cd <repository-name>
pip install -r requirements.txt

# Optional: Install GPU acceleration for 40-100x faster clustering
./install_gpu_acceleration.sh
```

### Basic Usage

#### 1. Test Your Setup
```bash
# Test with QuPath_MP_PDAC100 project
./validate_unified_pipeline.sh -p ../QuPath_MP_PDAC100 -v
```

#### 2. Run Complete Pipeline for QuPath_MP_PDAC100

The pipeline consists of multiple steps that can be run sequentially:

```bash
# Step 0: Tissue Segmentation (TRIDENT) - Optional, only if needed
python run_trident_segmentation.py \
    --qupath_project ../QuPath_MP_PDAC100 \
    --trident_output_dir ./trident_output_pdac100 \
    --trident_script_path /path/to/trident/run_batch_of_slides.py

# Import TRIDENT results into QuPath (if Step 0 was performed)
./run_pipeline_00a_import_trident_geojson.sh -p ../QuPath_MP_PDAC100

# Step 1: Cell Detection + Tile Extraction (Unified Process)
./run_pipeline_01_unified_stardist.sh -p ../QuPath_MP_PDAC100

# Step 2: Feature Extraction
./run_pipeline_03.sh \
    -p ../QuPath_MP_PDAC100 \
    -o features_pdac100 \
    -t $HUGGING_FACE_TOKEN \
    --optimized

# Step 3: Phase 1 Clustering Analysis (NEW - Automated GPU Pipeline)
./run_pipeline_05_clustering_analysis.sh
# Expected: 5-15 minutes with GPU, 30-60 minutes CPU fallback

# Optional: Generate QC thumbnails and upload to Google Drive
./run_pipeline_01_unified_qc_export.sh -p ../QuPath_MP_PDAC100 -u
```

**Project-specific outputs:**
- **QuPath Project**: `../QuPath_MP_PDAC100/`
- **Tiles**: `output/tiles/QuPath_MP_PDAC100/` (extracted from PDAC100 cells)
- **Features**: `output/features/QuPath_MP_PDAC100/` (1536-dimensional embeddings per slide)
- **Clustering Results**: `output/clustering_results_phase1/` (comprehensive analysis outputs)
- **QC Images**: `qc_thumbnails/` (quality control outputs)

## Pipeline Steps

### Step 0: Tissue Segmentation (TRIDENT)

Automatically segments tissue regions from whole-slide images. Supports both directory-based and QuPath project-based input.

![03000664-00781901-22HI053912-1-A01-6_qc_thumbnail](https://github.com/user-attachments/assets/eed93c55-66a1-4d6a-a7d5-95d15c9dd0cb)

**QuPath project-based approach (Recommended):**
```bash
# Process images from a specific QuPath project
python run_trident_segmentation.py \
    --qupath_project ../QuPath_MP_PDAC100 \
    --trident_output_dir ./trident_output_pdac100 \
    --trident_script_path /path/to/trident/run_batch_of_slides.py \
    --gpu 0

# With custom temporary directory
python run_trident_segmentation.py \
    --qupath_project ../QuPath_MP_PDAC100 \
    --trident_output_dir ./trident_output_pdac100 \
    --trident_script_path /path/to/trident/run_batch_of_slides.py \
    --temp_dir /tmp/trident_work \
    --keep_temp
```

**Features:**
- **QuPath Project Input**: Extract and process images directly from QuPath projects
- **Automatic Image Discovery**: Reads `server.json` files to locate actual image paths
- **Temporary Symlinks**: Creates temporary directory with symbolic links for seamless processing
- **Flexible Cleanup**: Option to preserve temporary files for debugging

### Step 1: Cell Detection + Tile Extraction (Unified Process)

Detects individual cells within TRIDENT-defined tissue regions using StarDist and automatically extracts tiles.

![03000664-00781897-22HI053907-1-A02-6_cell_detection_qc](https://github.com/user-attachments/assets/a6257ce2-f873-4079-8f64-611c9820cbe3)

**Automatic Configuration:**
- **GPU Mode**: QuPath 0.5.1 + CUDA → Faster processing
- **CPU Mode**: QuPath 0.6 + Multi-core → High compatibility

```bash
# Unified process (cell detection + tile extraction)
./run_pipeline_01_unified_stardist.sh -p ../QuPath_MP_PDAC100

# Force specific mode
./run_pipeline_01_unified_stardist.sh -p ../QuPath_MP_PDAC100 -m gpu
./run_pipeline_01_unified_stardist.sh -p ../QuPath_MP_PDAC100 -m cpu
```

**Output**: Generates both cell detections and 224x224 pixel patches centered around each detected cell:

![ROI_1_30826_26867_057335](https://github.com/user-attachments/assets/67a0403d-af2a-4ae9-9462-abe360d36593)
![ROI_1_34975_7797_057278](https://github.com/user-attachments/assets/3c7a637b-0033-40de-b1d9-c32a034669ac)
![ROI_1_35206_7874_057376](https://github.com/user-attachments/assets/1d789512-85a8-478f-96ae-45b742b763bc)

### Step 2: Feature Extraction

Extracts 1536-dimensional features from each tile using UNI2-h model.

```bash
# QuPath project mode (per-slide files) - Recommended
./run_pipeline_03.sh \
    -p ../QuPath_MP_PDAC100 \
    -o features_output \
    -t $HUGGING_FACE_TOKEN \
    --optimized

# Standard directory processing
./run_pipeline_03.sh \
    -i output/tiles \
    -o features.csv \
    -t $HUGGING_FACE_TOKEN \
    --optimized
```

**GPU Optimizations**: The `--optimized` flag enables RTX 6000/A6000 specific optimizations including dynamic batch sizing, advanced memory management, and model compilation for 4-8x performance improvement.

**Output Structure**: Features are saved to `output/features/QuPath_MP_PDAC100/` with one CSV file per slide for efficient processing.

### Step 3: Phase 1 Clustering Analysis (NEW)

**🎯 Current Focus**: Comprehensive clustering analysis with GPU acceleration for large-scale datasets.

![umap_3d_visualization](https://github.com/user-attachments/assets/b56f97fd-5802-402b-b004-3fbc8b316998)

#### Automated GPU-Accelerated Pipeline (Recommended)
```bash
# Complete automated setup + analysis
./run_pipeline_05_clustering_analysis.sh

# Setup environment only
./run_pipeline_05_clustering_analysis.sh --setup-only

# Run analysis only (assume environment exists)
./run_pipeline_05_clustering_analysis.sh --run-only

# Force environment reinstall
./run_pipeline_05_clustering_analysis.sh --force-reinstall
```

#### Manual Execution
```bash
# Direct Python execution (requires manual environment setup)
python 05_clustering_analysis_phase1.py
```

**Performance Expectations:**
| Hardware Configuration | Processing Time | Memory Usage | Dataset Size |
|------------------------|-----------------|--------------|--------------|
| **GPU + RAPIDS cuML** | **5-15 min** | 8-16 GB GPU | 22M cells |
| **CPU MiniBatch** | 30-60 minutes | 32-64 GB RAM | 22M cells |
| **CPU Standard** | 4-8 hours | 64-128 GB RAM | 22M cells |

**GPU Acceleration Benefits:**
- **40-100x faster** K-means clustering with RAPIDS cuML
- Automatic GPU detection with intelligent CPU fallback
- Full dataset analysis (22M cells) for maximum statistical robustness
- Memory optimized for large-scale analysis

**Generated Outputs:**
- `elbow_analysis.png` - Optimal k determination plots
- `umap_3d_clusters.png` - Interactive 3D cluster visualization
- `final_results.csv` - Complete cell assignments with UMAP coordinates
- `clustering_results.json` - Detailed analysis metrics
- `analysis_summary.json` - Pipeline execution summary

#### Legacy clustering (for comparison)
```bash
python 04_05_umap_3d_kmeans30.py \
    --input_csv features.csv \
    --output_dir results/
```

## Quality Control

### Google Drive Integration

Upload results to Google Drive for collaborative review:

```bash
# Setup authentication
python generate_drive_token.py --credentials_file drive_credentials.json

# Upload QC thumbnails
./run_pipeline_01_unified_qc_export.sh -p ../QuPath_MP_PDAC100 -u
```

### QC Outputs
- **Tissue segmentation thumbnails** with contour overlays
- **Cell detection thumbnails** showing detected cells
- **Summary reports** with statistics and warnings

## Project Structure

```
.
├── 00_create_project.groovy                    # QuPath project creation
├── 00a_import_trident_geojson.groovy           # Import tissue segmentations
├── 01_he_stardist_cell_segmentation*.groovy    # Cell detection scripts
├── 02_he_wsubfolder_jpg_cell_tile*.groovy      # Tile extraction scripts
├── 03_uni2_feature_extraction_NEW2.py          # Feature extraction (optimized)
├── 04_05_umap_3d_kmeans30.py                  # Legacy clustering script
├── 05_clustering_analysis_phase1.py            # NEW: GPU-accelerated clustering (Phase 1)
├── run_pipeline_05_clustering_analysis.sh      # NEW: Automated clustering pipeline
├── run_trident_segmentation.py                 # TRIDENT wrapper
├── run_pipeline_01_unified_stardist.sh         # Unified cell detection + tiling
├── run_pipeline_03.sh                          # Feature extraction pipeline
├── install_gpu_acceleration.sh                 # RAPIDS cuML installation
└── logs/                                       # Execution logs
```

### Key Features Added for Phase 1
- **`05_clustering_analysis_phase1.py`**: GPU-accelerated clustering with intelligent fallback strategies
- **`run_pipeline_05_clustering_analysis.sh`**: Fully automated environment setup and execution
- **Real-time feedback**: Progress tracking, memory monitoring, and detailed status updates
- **Robust error handling**: Multiple acceleration modes and automatic fallback mechanisms

## Configuration

### Hardware Optimization
The pipeline automatically detects and optimizes for your hardware:

- **GPU Servers**: RAPIDS cuML acceleration for clustering (40-100x faster)
- **CPU Servers**: MiniBatch K-means optimization for large datasets
- **Memory Management**: Dynamic batch sizing based on available resources
- **Fallback Strategies**: Automatic detection and graceful degradation

#### Phase 1 Clustering Performance Matrix
| Dataset Size | GPU (cuML) | CPU (MiniBatch) | CPU (Standard) |
|--------------|------------|-----------------|----------------|
| **22M cells** | **5-15 min** | 30-60 min | 4-8 hours |
| **5M cells** | **1-3 min** | 8-15 min | 1-2 hours |
| **1M cells** | **15-30 sec** | 2-5 min | 10-20 min |

### Environment Variables

```bash
# Required
export HUGGING_FACE_TOKEN="your_hf_token_here"

# Optional - QuPath paths (auto-detected if in standard locations)
export QUPATH_06_PATH="/path/to/qupath_0.6/bin/QuPath"
export QUPATH_051_PATH="/path/to/qupath_0.5.1/bin/QuPath"

# Optional - Output directories
export OUTPUT_DIR="/path/to/general/output"
```

## Troubleshooting

### Common Issues

**"GPU acceleration not available"**
```bash
# Install RAPIDS cuML
./install_gpu_acceleration.sh

# Test installation
python -c "from cuml.cluster import KMeans; print('✅ GPU ready!')"
```

**"QuPath not found"**
```bash
# Specify custom QuPath path
./run_pipeline_01_unified_stardist.sh -q /path/to/QuPath -p project.qpproj
```

**"No feature files found"**
```bash
# Check feature extraction output
ls -la output/features/QuPath_MP_PDAC100/
# Re-run feature extraction if needed
./run_pipeline_03.sh -p ../QuPath_MP_PDAC100 --optimized
```

**"Out of memory during clustering"**
```bash
# Use automatic fallback to CPU MiniBatch
./run_pipeline_05_clustering_analysis.sh
# The script automatically handles memory constraints
```

### Log Files
All operations generate detailed logs in the `logs/` directory:
- `clustering_pipeline_*.log` - Main clustering execution logs
- `pipeline_*.log` - General pipeline execution logs
- `qupath_*.log` - QuPath-specific output

## Output Structure

### Phase 1 Generated Files
```
output/
├── features/QuPath_MP_PDAC100/         # Feature embeddings (per-slide CSV files)
├── clustering_results_phase1/          # NEW: Comprehensive clustering analysis
│   ├── elbow_analysis.png              # Optimal k determination
│   ├── umap_3d_clusters.png           # 3D cluster visualization
│   ├── final_results.csv              # Complete cell assignments
│   ├── clustering_results.json        # Analysis metrics
│   └── analysis_summary.json          # Execution summary
├── tiles/QuPath_MP_PDAC100/           # Extracted cell patches
└── qc_thumbnails/                     # Quality control images
```

## Current Status: Phase 1 Analysis

**Dataset**: QuPath_MP_PDAC100 (100 slides, ~22M cells)
**Expected Results**:
- Optimal k value for clustering (data-driven)
- 3D UMAP embedding with cluster assignments
- Comprehensive visualizations and analysis reports
- Statistical validation of cluster quality

**Next Steps for Vincent**:
1. Review `elbow_analysis.png` for optimal k validation
2. Examine `umap_3d_clusters.png` for cluster visualization
3. Analyze `final_results.csv` for detailed cell assignments
4. Prepare data for Phase 2 analysis expansion

## Citation

If you use this pipeline in your research, please cite:

```
PANK Thesis Project - Cell Analysis Pipeline
Phase 1: GPU-Accelerated Clustering Analysis
Copyright (c) 2024 Maxence PELLOUX
```

## Contact

For questions or support: mpelloux1@chu-grenoble.fr

## License

Copyright (c) 2024 Maxence PELLOUX. All rights reserved.
