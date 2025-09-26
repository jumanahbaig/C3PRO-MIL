# PANK: Pancreatic Cancer Histopathology Analysis Pipeline

A computational pipeline for automated analysis of pancreatic cancer (PDAC) histopathology slides. The pipeline performs tissue segmentation, cell segmentation, feature extraction, and clustering analysis on whole slide images.

## Overview

This pipeline processes whole slide images through the following stages:

1. **Tissue Segmentation**: TRIDENT framework for automated tissue detection
2. **Cell Segmentation**: StarDist for nucleus detection 
3. **Feature Extraction**: UNI2 foundation model for cell-level features
4. **Clustering Analysis**: KNN-Leiden and UMAP-KMeans clustering approaches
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
Alternative clustering approach using HDBSCAN with UMAP dimensionality reduction.

```bash
python 07_hdbscan_clustering_gpu.py \
    --input output/features \
    --test-mode \
    --normalize-per-slide \
    --min-cluster-size 0 \
    --min-samples 20 \
    --pca-components 300 \
    --max-test-files 10
```

**Input**: Feature vectors
**Output**: HDBSCAN clustering results

### Step 8: Tile Projection

#### 08_project_tiles_to_global_clusters.py
Projects non-sampled tiles to global clustering space using multiple methods.

```bash
python 08_project_tiles_to_global_clusters.py \
    --phase1-dir ./output/KNN_Leiden_perslide_K25_R05 \
    --global-results ./output/KNN_Leiden_global_K25_R065_17092025 \
    --features-dir ./output/features/ \
    --method mlp \
    --gpu-mode \
    --output-dir ./output/projected_results
```

**Input**: Phase 1 results and global clustering results
**Output**: Complete tile-to-cluster assignments

### Step 9: Diversified Cluster Sampling

#### 11_diversified_cluster_sampling.py
Samples tiles from each global cluster in a diversified and spatially representative manner.

```bash
# Full sampling (1000 tiles per cluster)
python 11_diversified_cluster_sampling.py \
    --projected-tiles ./output/projected_results/projected_tiles.csv \
    --tiles-base-dir output \
    --output-dir cluster_samples \
    --samples-per-cluster 1000

# Test mode (quick validation)
python 11_diversified_cluster_sampling.py \
    --projected-tiles ./output/projected_results/projected_tiles.csv \
    --tiles-base-dir output \
    --output-dir cluster_samples_test \
    --test-mode \
    --samples-per-cluster 10 \
    --max-clusters 3

# Custom spatial parameters
python 11_diversified_cluster_sampling.py \
    --projected-tiles ./output/projected_results/projected_tiles.csv \
    --tiles-base-dir output \
    --output-dir cluster_samples \
    --samples-per-cluster 500 \
    --min-spatial-distance 500 \
    --max-tiles-per-slide 100
```

**Features**:
- GPU-accelerated spatial clustering for efficient processing
- Intelligent spatial sampling to avoid redundant adjacent tiles
- Slide-based stratification for balanced representation
- Automatic average image generation per cluster
- Quality control visualizations and statistics
- Test mode for quick validation

**Input**: Projected tiles results from script 07
**Output**: 
- Organized cluster directories with sampled tiles
- Average images for each cluster (224x224 and 448x448)
- Quality control visualizations
- Sampling statistics and metadata

### Step 10: Statistical Analysis

#### 08_diagnosis_stats.py
Statistical analysis of cluster-diagnosis associations.

```bash
python 08_diagnosis_stats.py \
    --clustering-results ./output/projected_results/projected_tiles.csv \
    --output-dir ./output/diagnosis_stats_results \
    --multivariate \
    --optuna-trials 100
```

**Features**:
- Univariate analysis using Fisher's exact test
- Multivariate analysis using logistic regression
- SHAP analysis for interpretable machine learning
- Statistical visualizations

**Input**: Clustering results with diagnosis labels
**Output**: Statistical analysis results and visualizations

### Step 11: Spatial Analysis

#### 09_generate_spatial_scores.py
Generates tile-level SHAP scores for spatial interpretation.

```bash
python 09_generate_spatial_scores.py \
    --clustering-results ./output/projected_results/projected_tiles.csv \
    --model-path ./output/diagnosis_stats_results/slide_level_model.joblib \
    --output-file ./output/spatial_scores_analysis/tile_scores.csv
```

**Input**: Clustering results and trained model
**Output**: Tile-level diagnostic importance scores

### Step 12: Heatmap Generation

#### 10_create_heatmap.py
Creates spatial heatmaps showing diagnostic importance across tissue regions.

```bash
python 10_create_heatmap.py \
    --scores-csv ./output/spatial_scores_analysis/tile_scores.csv \
    --slide-name '23HI004858-1-A01-1' \
    --wsi-path /u/trinhvq/Documents/maxencepelloux/STUDY1/Cancer100/23HI004858-1-A01-1.ndpi \
    --output-image ./output/heatmaps/slide_23HI004858-1-A01-1_heatmap.png \
    --background-quality 1 \
    --downsampling 64 \
    --sigma 2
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
├── projected_results/              # Tile projection results
├── cluster_samples/                # Diversified cluster samples
│   ├── cluster_000/                # Cluster 0 sampled tiles
│   │   ├── cell_*.jpg              # Individual tile images
│   │   ├── cluster_000_average.jpg # Average image (224x224)
│   │   └── cluster_000_average_large.jpg # Large average (448x448)
│   └── sampling_visualizations/    # Quality control plots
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
# 1. TRIDENT tissue segmentation
python ./run_trident_segmentation.py \
    --qupath_project /u/trinhvq/Documents/maxencepelloux/STUDY1/QuPathCancer100 \
    --trident_output_dir ./output/trident/trident_output_cancer100 \
    --trident_script_path ../TRIDENT/run_batch_of_slides.py \
    --gpu 0

# 2. Import TRIDENT results
./run_pipeline_00a_import_trident_geojson.sh \
    -t ./output/trident/trident_output_cancer100 \
    -p /u/trinhvq/Documents/maxencepelloux/STUDY1/QuPathCancer100

# 3. Cell segmentation with StarDist
./run_pipeline_01_unified_stardist.sh \
    -p /u/trinhvq/Documents/maxencepelloux/STUDY1/QuPathCancer100/project.qpproj \
    -q -v -m gpu

# 4. Quality control export
./run_pipeline_01_unified_qc_export.sh \
    -p /u/trinhvq/Documents/maxencepelloux/STUDY1/QuPathCancer100/project.qpproj \
    -n 20 -u -t token.json

# 5. Feature extraction
export HF_TOKEN="your_huggingface_token"
./run_pipeline_03_ENHANCED.sh \
    -d output/tiles_Cancer100 \
    -t $HF_TOKEN \
    --batch 192 \
    --optimized

# 6. Per-slide clustering
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --k-neighbors 25 \
    --resolution 0.6 \
    --samples-per-cluster 100 \
    --output-dir ./output/KNN_Leiden_perslide_K25_R05 \
    --gpu-mode

# 7. Global clustering
python 06_KNNLeiden_clustering_global.py \
    --phase1-dir ./output/KNN_Leiden_perslide_K25_R05 \
    --k-neighbors 25 \
    --resolution 0.65 \
    --gpu-mode \
    --output-dir ./output/KNN_Leiden_global_K25_R065

# 8. Project tiles to global clusters
python 08_project_tiles_to_global_clusters.py \
    --phase1-dir ./output/KNN_Leiden_perslide_K25_R05 \
    --global-results ./output/KNN_Leiden_global_K25_R065 \
    --features-dir ./output/features/ \
    --method mlp \
    --gpu-mode \
    --output-dir ./output/projected_results

# 9. Statistical analysis
python 08_diagnosis_stats.py \
    --clustering-results ./output/projected_results/projected_tiles.csv \
    --output-dir ./output/diagnosis_stats_results \
    --multivariate \
    --optuna-trials 100

# 10. Diversified cluster sampling
python 11_diversified_cluster_sampling.py \
    --projected-tiles ./output/projected_results/projected_tiles.csv \
    --tiles-base-dir output \
    --output-dir ./output/cluster_samples \
    --samples-per-cluster 1000

# 11. Generate spatial scores
python 09_generate_spatial_scores.py \
    --clustering-results ./output/projected_results/projected_tiles.csv \
    --model-path ./output/diagnosis_stats_results/slide_level_model.joblib \
    --output-file ./output/spatial_scores_analysis/tile_scores.csv

# 12. Create heatmaps
python 10_create_heatmap.py \
    --scores-csv ./output/spatial_scores_analysis/tile_scores.csv \
    --slide-name '23HI004858-1-A01-1' \
    --wsi-path /u/trinhvq/Documents/maxencepelloux/STUDY1/Cancer100/23HI004858-1-A01-1.ndpi \
    --output-image ./output/heatmaps/slide_23HI004858-1-A01-1_heatmap.png \
    --background-quality 1 \
    --downsampling 64 \
    --sigma 2
```

### Subset Testing Examples

#### Test with specific slides
```bash
# Per-slide clustering on subset
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --slides-subset 22HI050183-1-A02-1 22HI050189-1-A02-1 22HI050193-1-A01-1 22HI051485-1-A01-3 \
    --k-neighbors 25 \
    --resolution 0.6 \
    --samples-per-cluster 100 \
    --output-dir KNN_Leiden_perslide_subset \
    --gpu-mode

# Global clustering in test mode
python 06_KNNLeiden_clustering_global.py \
    --phase1-dir ./output/KNN_Leiden_perslide_K25_R05 \
    --test-mode \
    --harmony \
    --k-neighbors 25 \
    --resolution 0.7 \
    --gpu-mode \
    --output-dir ./output/KNN_Leiden_global_subset_h_K25_R07
```

#### Alternative clustering with UMAP-KMeans
```bash
python lambda_labs_clustering.py \
    --npz-file ALL_COMBINED_features_float32.npz \
    --chunk-size-gb 3 \
    --k 40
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