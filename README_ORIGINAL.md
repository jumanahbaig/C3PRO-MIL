# PANK: Pancreatic Cancer Histopathology Analysis Pipeline

A computational pipeline for automated analysis of pancreatic cancer (PDAC) whole slide images, from tissue segmentation to spatial biomarker discovery.

## Overview

This pipeline processes H&E-stained whole slide images through:
1. Tissue segmentation (TRIDENT)
2. Cell detection (StarDist)
3. Feature extraction (UNI2)
4. Clustering analysis (KNN-Leiden)
5. Statistical analysis and spatial heatmaps

## Prerequisites

**Software**
- QuPath v0.5.1+ with StarDist extension
- Python 3.8+ with CUDA support
- TRIDENT segmentation framework

**Hardware**
- GPU: NVIDIA RTX 6000/A6000 (48GB+ VRAM recommended)
- CPU: 64+ cores
- RAM: 128GB+
- Storage: 1TB+

**Python Dependencies**
```bash
pip install -r requirements_feature_extraction.txt
pip install -r requirements_hierarchical_clustering.txt
pip install -r requirements_survival_analysis.txt
```

## Pipeline

### Step 0: Tissue Segmentation

Run TRIDENT segmentation on whole slide images:

```bash
python ./run_trident_segmentation.py \
    --qupath_project /path/to/QuPathProject \
    --trident_output_dir ./output/trident/trident_output \
    --trident_script_path ../TRIDENT/run_batch_of_slides.py \
    --gpu 0
```

**Input**: WSI files (.ndpi, .svs, .tif) in QuPath project  
**Output**: GeoJSON tissue annotations in `./output/trident/trident_output/contours_geojson/`

### Step 1: Import Tissue Annotations

Import TRIDENT results into QuPath:

```bash
./run_pipeline_00a_import_trident_geojson.sh \
    -t ./output/trident/trident_output \
    -p /path/to/QuPathProject
```

**Input**: TRIDENT GeoJSON files  
**Output**: QuPath project with tissue annotations

### Step 2: Cell Segmentation

Run StarDist cell detection:

```bash
./run_pipeline_01_unified_stardist.sh \
    -p /path/to/QuPathProject/project.qpproj \
    -q -v -m gpu
```

**Input**: QuPath project with tissue annotations  
**Output**: Cell detections within tissue regions

Optional QC export:
```bash
./run_pipeline_01_unified_qc_export.sh \
    -p /path/to/QuPathProject/project.qpproj \
    -n 20 -u -t token.json
```

### Step 3: Extract Cell Tiles

Extract 224×224 tiles centered on detected cells (automatically done by StarDist script).

**Input**: QuPath project with cell detections  
**Output**: Cell tile images in `output/tiles_[ProjectName]/`

### Step 4: Feature Extraction

Extract UNI2 features from cell tiles:

```bash
export HF_TOKEN="your_huggingface_token"
./run_pipeline_03_ENHANCED.sh \
    -d output/tiles_Cancer100 \
    -t $HF_TOKEN \
    --batch 192 \
    --optimized
```

**Input**: Cell tile images (224×224 JPG)  
**Output**: Feature CSV files (1536 dimensions per tile) in `output/features/`

### Step 5: Per-Slide Clustering

Cluster cells within each slide:

```bash
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --k-neighbors 25 \
    --resolution 0.6 \
    --samples-per-cluster 100 \
    --output-dir ./output/KNN_Leiden_perslide_K25_R06 \
    --gpu-mode
```

**Input**: Feature CSV files per slide  
**Output**: Per-slide clustering results with sampled representative tiles

For testing on specific slides:
```bash
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --slides-subset slide1 slide2 slide3 \
    --k-neighbors 25 \
    --resolution 0.6 \
    --samples-per-cluster 100 \
    --output-dir ./output/test_perslide \
    --gpu-mode
```

### Step 6: Global Clustering

Combine per-slide clusters into global clusters:

```bash
python 06_KNNLeiden_clustering_global.py \
    --phase1-dir ./output/KNN_Leiden_perslide_K25_R06 \
    --k-neighbors 25 \
    --resolution 0.65 \
    --gpu-mode \
    --output-dir ./output/KNN_Leiden_global_K25_R065
```

**Input**: Per-slide clustering results  
**Output**: Global cluster assignments and UMAP visualization

Test mode with batch correction:
```bash
python 06_KNNLeiden_clustering_global.py \
    --phase1-dir ./output/KNN_Leiden_perslide_K25_R06 \
    --test-mode \
    --harmony \
    --k-neighbors 25 \
    --resolution 0.7 \
    --gpu-mode \
    --output-dir ./output/test_global
```

### Step 7: Project All Tiles

Project non-sampled tiles to global clusters:

```bash
python 07_project_tiles_to_global_clusters.py \
    --phase1-dir ./output/KNN_Leiden_perslide_K25_R06 \
    --global-results ./output/KNN_Leiden_global_K25_R065 \
    --features-dir ./output/features/ \
    --method mlp \
    --gpu-mode \
    --output-dir ./output/projected_results
```

**Input**: Phase 1 per-slide results, global clustering results, all feature files  
**Output**: Complete tile-to-cluster assignments in `projected_tiles.csv`

### Step 8: Statistical Analysis

Identify diagnostic clusters using Fisher's exact test and logistic regression:

```bash
python 08_diagnosis_stats.py \
    --clustering-results ./output/projected_results/projected_tiles.csv \
    --output-dir ./output/diagnosis_stats \
    --multivariate \
    --optuna-trials 100 \
    --tiles-dir ./output/cluster_samples \
    --top-n-showcases 10
```

**Input**: Projected tiles with cluster assignments  
**Output**: Statistical results, SHAP values, trained model, cluster showcase images

Univariate only (faster):
```bash
python 08_diagnosis_stats.py \
    --clustering-results ./output/projected_results/projected_tiles.csv \
    --output-dir ./output/diagnosis_stats \
    --univariate \
    --min-cluster-size-univariate 10000
```

### Step 9: Generate Spatial Scores

Generate tile-level diagnostic scores for heatmaps:

```bash
python 09_generate_spatial_scores.py \
    --clustering-results ./output/projected_results/projected_tiles.csv \
    --model-path ./output/diagnosis_stats/slide_level_model.joblib \
    --output-file ./output/spatial_scores/tile_scores.csv
```

**Input**: Projected tiles CSV, trained model  
**Output**: Tile-level SHAP scores in `tile_scores.csv`

### Step 10: Create Spatial Heatmaps

Generate diagnostic heatmaps overlaid on whole slide images:

```bash
python 10_create_heatmap.py \
    --scores-csv ./output/spatial_scores/tile_scores.csv \
    --slide-name '23HI004858-1-A01-1' \
    --wsi-path /path/to/slides/23HI004858-1-A01-1.ndpi \
    --output-image ./output/heatmaps/slide_23HI004858-1-A01-1.png \
    --background-quality 8 \
    --downsampling 128 \
    --sigma 1.5 \
    --method avg \
    --percentile-clip 75 \
    --alpha 0.5 \
    --cmap RdYlBu_custom_r \
    --geojson-dir ./output/trident/trident_output/contours_geojson/
```

**Input**: Tile scores CSV, original WSI file, optional TRIDENT GeoJSON  
**Output**: Heatmap image showing diagnostic importance across tissue

### Step 11: Sample Cluster Tiles

Extract diverse representative tiles for each cluster:

```bash
python 11_diversified_cluster_sampling.py \
    --projected-tiles ./output/projected_results/projected_tiles.csv \
    --tiles-base-dir . \
    --output-dir ./output/cluster_samples \
    --samples-per-cluster 1000 \
    --min-spatial-distance 300 \
    --min-cluster-size 5000
```

**Input**: Projected tiles CSV  
**Output**: Organized cluster directories with sampled tiles, average images, QC visualizations

Test mode (quick validation):
```bash
python 11_diversified_cluster_sampling.py \
    --projected-tiles ./output/projected_results/projected_tiles.csv \
    --tiles-base-dir . \
    --output-dir ./output/cluster_samples_test \
    --test-mode \
    --samples-per-cluster 10 \
    --max-clusters 3
```

### Step 12: Extract Top SHAP Clusters

Extract tiles from highest SHAP-scoring clusters for specific slides:

```bash
python 12_extract_top_shap_clusters.py \
    --slide-names 23HI012446,23HI006012,22HI050183 \
    --spatial-scores ./output/spatial_scores/tile_scores.csv \
    --tiles-base-dir . \
    --output-dir ./output/illustration_samples \
    --n-tiles-per-cluster 100 \
    --n-top-clusters 10 \
    --min-spatial-distance 300
```

**Input**: Spatial scores CSV  
**Output**: Per-slide directories with top positive, negative, and largest clusters

## Output Structure

```
output/
├── trident/
│   └── trident_output/
│       └── contours_geojson/           # Tissue segmentation GeoJSON files
├── tiles_[Project]/                    # Extracted cell tiles (224×224)
├── features/                           # UNI2 feature vectors (1536-dim per tile)
├── KNN_Leiden_perslide_K25_R06/       # Per-slide clustering results
├── KNN_Leiden_global_K25_R065/        # Global clustering results with UMAP
├── projected_results/
│   └── projected_tiles.csv             # Complete tile-to-cluster assignments
├── diagnosis_stats/
│   ├── slide_level_model.joblib        # Trained diagnostic model
│   ├── univariate_results.csv          # Fisher's test results
│   └── shap_values.csv                 # SHAP importance scores
├── spatial_scores/
│   └── tile_scores.csv                 # Tile-level diagnostic scores
├── heatmaps/                           # Diagnostic heatmap overlays
└── cluster_samples/                    # Representative tiles per cluster
    ├── cluster_000/
    │   ├── cluster_000_average.jpg     # Average tile image
    │   └── *.jpg                       # Sampled tiles
    └── sampling_visualizations/        # QC plots
```

## Alternative Clustering: UMAP + K-Means

For single-GPU clustering on large datasets:

```bash
python 05_UMAPKmeans_LL.py \
    --npz-file ALL_COMBINED_features_float32.npz \
    --chunk-size-gb 3 \
    --k 40
```

**Input**: Combined features in NPZ format  
**Output**: K-means clustering with UMAP embeddings

## Key Parameters

| Parameter | Description | Typical Values |
|-----------|-------------|----------------|
| `k-neighbors` | Graph connectivity for KNN | 15-30 |
| `resolution` | Leiden clustering granularity | 0.3-0.8 |
| `batch-size` | Feature extraction batch size | 32-192 (GPU-dependent) |
| `min-spatial-distance` | Minimum tile spacing (pixels) | 200-500 |
| `samples-per-cluster` | Tiles sampled per cluster | 100-1000 |

## Troubleshooting

**GPU Out of Memory**
- Reduce `--batch` size in feature extraction
- Use `--chunk-size-gb` parameter for clustering

**Missing StarDist Model**
- Set `MODEL_PATH` environment variable
- Default location: `./models/he_heavy_augment.pb`

**HuggingFace Authentication**
- Set `HUGGING_FACE_TOKEN` environment variable
- Or use `--hf-token` parameter

## Citation

```bibtex
@software{pank_pipeline_2024,
  title={PANK: Pancreatic Cancer Histopathology Analysis Pipeline},
  author={Pelloux, Maxence},
  year={2024},
  url={https://github.com/your-repo/THESIS_PANK_DEV}
}
```
