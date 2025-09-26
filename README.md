# PANK: Pancreatic Cancer Histopathology Analysis Pipeline

A computational pipeline for automated analysis of pancreatic cancer (PDAC) histopathology slides. The pipeline performs tissue segmentation, cell segmentation, feature extraction, and clustering analysis on whole slide images.

## Overview

This pipeline processes whole slide images through the following stages:

1. **Tissue Segmentation**: TRIDENT framework for automated tissue detection
2. **Cell Segmentation**: StarDist for nucleus detection 
3. **Feature Extraction**: UNI2 foundation model for cell-level features
4. **Clustering Analysis**: Multiple clustering approaches for cell phenotype discovery
5. **Statistical Analysis**: Diagnostic and survival analysis
6. **Spatial Analysis**: Generation of diagnostic heatmaps

## Prerequisites

### Software Requirements
- QuPath v0.5.1+ with StarDist extension
- Python 3.8+ with CUDA support
- TRIDENT segmentation framework
- Git for repository management

### Hardware Requirements
- GPU: NVIDIA RTX 6000/A6000 (recommended, 48GB+ VRAM)
- CPU: 64+ cores for parallel processing
- RAM: 128GB+ recommended
- Storage: 1TB+ for slide data and intermediate results

### Python Dependencies
```bash
pip install -r requirements_feature_extraction.txt
pip install -r requirements_hierarchical_clustering.txt
pip install -r requirements_survival_analysis.txt
```

## Pipeline Steps

### Step 0: Project Setup

#### 00_create_project.groovy
Creates QuPath project from slide directory.

```bash
qupath script 00_create_project.groovy --args /path/to/your/slides/
```

**Input**: WSI files (.ndpi, .svs, .tif, etc.)
**Output**: QuPath project file

#### 00a_import_trident_geojson.groovy
Imports TRIDENT tissue segmentation results into QuPath project.

```bash
./run_pipeline_00a_import_trident_geojson.sh \
    -t ./trident_output_pdac500 \
    -p ./QuPath_MP_PDAC500
```

**Prerequisites**: TRIDENT segmentation completed
**Input**: TRIDENT GeoJSON files
**Output**: QuPath project with tissue annotations

#### 00b_export_annotated_thumbnails_qc.groovy
Exports quality control thumbnails for tissue segmentation verification.

**Input**: QuPath project with tissue annotations
**Output**: QC thumbnail images

#### 00c_export_cell_detection_qc_thumbnails.groovy
Exports quality control thumbnails for cell detection verification.

**Input**: QuPath project with cell detections
**Output**: Cell detection QC thumbnails

### Step 1: Cell Segmentation

#### 01_he_stardist_cell_segmentation.groovy
Performs nucleus detection using StarDist model.

```bash
# GPU accelerated
./run_pipeline_01_unified_stardist.sh -a -v -m gpu

# CPU fallback
./run_pipeline_01_unified_stardist.sh -a -v -m cpu
```

**Prerequisites**: 
- TRIDENT annotations imported
- StarDist model (he_heavy_augment.pb) available
- QuPath project with tissue annotations

**Input**: QuPath project with tissue annotations
**Output**: Cell detections within tissue regions

### Step 2: Cell Tile Extraction

#### 02_he_wsubfolder_jpg_cell_tile_224x224_qupath.groovy
Extracts 224x224 pixel tiles centered on detected cells.

```bash
./run_pipeline_02_batch_tiling.sh \
    -p ./QuPath_MP_PDAC500/project.qpproj \
    -o ./output/tiles \
    -s 224
```

**Prerequisites**: Cell detections available
**Input**: QuPath project with cell detections
**Output**: Cell tile images (224x224 pixels)

### Step 3: Feature Extraction

#### 03_uni2_feature_extraction.py
Extracts 1536-dimensional features from cell tiles using UNI2 foundation model.

```bash
# GPU optimized
python 03_uni2_feature_extraction_OPTIMIZED.py \
    --image_dir ./output/tiles \
    --output_csv ./output/features/features.csv \
    --batch_size 128 \
    --hf_token $HUGGING_FACE_TOKEN

# Alternative processing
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

**Input**: Cell tile images
**Output**: CSV files with 1536-dimensional feature vectors per tile

### Step 4: Clustering Analysis

#### 04_05_umap_3d_kmeans30.py
UMAP dimensionality reduction followed by K-means clustering.

```bash
python 04_05_umap_3d_kmeans30.py \
    --npz-file features.npz \
    --k 40 \
    --umap-sample-size 500000
```

**Input**: Feature vectors in NPZ format
**Output**: Cluster assignments and UMAP embeddings

#### 05_UMAPKmeans_LL.py
Single GPU clustering script optimized for Lambda Labs cloud instances.

```bash
python 05_UMAPKmeans_LL.py \
    --npz-file features.npz \
    --k 40 \
    --chunk-size-gb 15
```

**Input**: Feature vectors in NPZ format
**Output**: Clustering results with memory-efficient processing

#### 05_clustering_analysis_cherry_picked.py
Clustering analysis on selected slide subsets.

```bash
python 05_clustering_analysis_cherry_picked.py
```

**Input**: Feature vectors from selected slides
**Output**: Focused clustering analysis results

#### 05_clustering_analysis_phase1.py
Phase 1 clustering analysis for hierarchical pipeline.

**Input**: Feature vectors
**Output**: Initial clustering results for hierarchical processing

### Step 6: Hierarchical Clustering

#### 06_KNNLeiden_clustering_per_slide.py
Per-slide clustering using KNN graph construction and Leiden algorithm.

```bash
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --gpu-mode
```

**Input**: Feature CSV files per slide
**Output**: Per-slide clustering results with UMAP visualization

#### 06_KNNLeiden_clustering_global.py
Global clustering combining results from per-slide clustering.

```bash
python 06_KNNLeiden_clustering_global.py \
    --phase1-dir phase1_results \
    --k-neighbors 40 \
    --resolution 0.3 \
    --gpu-mode
```

**Input**: Per-slide clustering results
**Output**: Global cluster assignments

### Step 7: Advanced Clustering

#### 07_hdbscan_clustering_gpu.py
HDBSCAN clustering with UMAP dimensionality reduction and GPU acceleration.

```bash
python 07_hdbscan_clustering_gpu.py \
    --input ./output/features/ \
    --optimize-optuna \
    --umap-components 50 \
    --generate-quality-report
```

**Input**: Feature vectors
**Output**: HDBSCAN clustering results with optimization

#### 07_project_tiles_to_global_clusters.py
Projects non-sampled tiles to global clustering space using multiple methods.

```bash
# KNN projection
python 07_project_tiles_to_global_clusters.py \
    --phase1-dir phase1_results \
    --global-results global_clustering_results \
    --features-dir ./output/features/ \
    --method knn \
    --gpu-mode

# MLP projection
python 07_project_tiles_to_global_clusters.py \
    --phase1-dir phase1_results \
    --global-results global_clustering_results \
    --features-dir ./output/features/ \
    --method mlp \
    --gpu-mode
```

**Input**: Phase 1 results and global clustering results
**Output**: Complete tile-to-cluster assignments

### Step 8: Statistical Analysis

#### 08_diagnosis_stats.py
Statistical analysis of cluster-diagnosis associations.

```bash
python 08_diagnosis_stats.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --output-dir diagnosis_stats_results \
    --univariate --multivariate
```

**Features**:
- Univariate analysis using Fisher's exact test
- Multivariate analysis using logistic regression
- SHAP analysis for interpretable machine learning
- Statistical visualizations

**Input**: Clustering results with diagnosis labels
**Output**: Statistical analysis results and visualizations

### Step 9: Spatial Analysis

#### 09_generate_spatial_scores.py
Generates tile-level SHAP scores for spatial interpretation.

```bash
python 09_generate_spatial_scores.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --model-path diagnosis_stats_results/slide_level_model.joblib \
    --output-file spatial_analysis/tile_scores.csv
```

**Input**: Clustering results and trained model
**Output**: Tile-level diagnostic importance scores

### Step 10: Heatmap Generation

#### 10_create_heatmap.py
Creates spatial heatmaps showing diagnostic importance across tissue regions.

```bash
python 10_create_heatmap.py \
    --scores-csv spatial_analysis/tile_scores.csv \
    --slide-name 'HI050183-1-A02-1' \
    --wsi-path /path/to/slides/HI050183-1-A02-1.svs \
    --output-image heatmaps/HI050183-1-A02-1_heatmap.png \
    --downsampling 32
```

**Input**: Tile-level scores and whole slide images
**Output**: Spatial heatmap overlays showing diagnostic regions

## Configuration

### Environment Variables
```bash
export HUGGING_FACE_TOKEN="your_token"
export MODEL_PATH="./models/he_heavy_augment.pb"
export TILES_OUTPUT="./output/tiles"
```

### Key Parameters

#### Clustering Parameters
- Resolution: 0.15-0.3 (controls cluster granularity)
- K-neighbors: 15-30 (graph connectivity)
- Batch Size: 32-128 (adjust based on GPU memory)
- Tile Size: 224x224 pixels (UNI2 requirement)

#### Feature Extraction Parameters
- Feature Dimension: 1536 (UNI2 output)
- Batch Size: Adjust based on available GPU memory
- Image Format: JPEG tiles at 224x224 resolution

## Output Structure

```
output/
├── tiles/                          # Extracted cell tiles
├── features/                       # UNI2 feature vectors
├── clustering_results/             # Clustering analysis results
├── diagnosis_stats_results/        # Statistical analysis
├── spatial_analysis/               # Spatial score analysis
└── heatmaps/                       # Diagnostic heatmaps
```

## Test Scripts

The repository includes several test scripts for validation:

- `test_gpu_config.py`: GPU configuration validation
- `test_model_saving.py`: Model saving functionality test
- `test_real_structure.py`: Pipeline structure validation
- `quick_test.py`: Quick functionality test

## Troubleshooting

### GPU Out of Memory
Reduce batch size in feature extraction scripts:
```bash
python 03_uni2_feature_extraction_OPTIMIZED.py --batch_size 16
```

### QuPath Script Errors
Verify QuPath project path and StarDist extension installation.

### Missing Dependencies
Install required packages using provided requirements files:
```bash
pip install -r requirements_feature_extraction.txt
```

## Usage Examples

### Complete Pipeline Execution
```bash
# 1. Create project and import tissue segmentation
qupath script 00_create_project.groovy --args /path/to/slides/
./run_pipeline_00a_import_trident_geojson.sh -t ./trident_output -p ./QuPath_Project

# 2. Cell segmentation
./run_pipeline_01_unified_stardist.sh -a -v -m gpu

# 3. Tile extraction
./run_pipeline_02_batch_tiling.sh -p ./QuPath_Project/project.qpproj -o ./output/tiles -s 224

# 4. Feature extraction
python 03_uni2_feature_extraction_OPTIMIZED.py \
    --image_dir ./output/tiles \
    --output_csv ./output/features/features.csv \
    --hf_token $HUGGING_FACE_TOKEN

# 5. Clustering analysis
python 06_KNNLeiden_clustering_per_slide.py --features-dir ./output/features/ --gpu-mode
python 06_KNNLeiden_clustering_global.py --phase1-dir phase1_results --gpu-mode

# 6. Statistical analysis
python 08_diagnosis_stats.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --output-dir diagnosis_stats_results \
    --univariate --multivariate

# 7. Spatial analysis and heatmap generation
python 09_generate_spatial_scores.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --model-path diagnosis_stats_results/slide_level_model.joblib \
    --output-file spatial_analysis/tile_scores.csv

python 10_create_heatmap.py \
    --scores-csv spatial_analysis/tile_scores.csv \
    --slide-name 'slide_name' \
    --wsi-path /path/to/slide.svs \
    --output-image heatmaps/slide_heatmap.png
```

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{pank_pipeline_2024,
  title={PANK: Pancreatic Cancer Histopathology Analysis Pipeline},
  author={Pelloux, Maxence},
  year={2024},
  url={https://github.com/your-repo/THESIS_PANK_DEV}
}
```