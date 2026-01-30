# C3PRO-MIL User Guide

Complete step-by-step guide for using the C3PRO-MIL computational pathology pipeline.

## Table of Contents

1. [Getting Started](#getting-started)
2. [Configuration](#configuration)
3. [Pipeline Workflow](#pipeline-workflow)
4. [Module-by-Module Guide](#module-by-module-guide)
5. [Common Use Cases](#common-use-cases)
6. [Troubleshooting](#troubleshooting)
7. [Performance Optimization](#performance-optimization)
8. [Best Practices](#best-practices)

---

## Getting Started

### Prerequisites

Before starting, ensure you have:

1. **Python Environment**: Python 3.8+ with pip
2. **QuPath**: Version 0.5.1+ installed ([download here](https://qupath.github.io/))
3. **GPU** (optional but recommended): NVIDIA GPU with CUDA support
4. **Data**: Whole slide images (WSI) in supported formats (.ndpi, .svs, .tif)

### Installation

```bash
# Clone repository
git clone https://github.com/your-repo/C3PRO-MIL.git
cd C3PRO-MIL

# Install with all features
pip install -e .[all]

# Verify installation
c3pro-mil --version
python3 -c "import c3pro_mil; print(c3pro_mil.__version__)"
```

For GPU support, see [INSTALL.md](../INSTALL.md#gpu-acceleration-optional).

### Directory Structure Setup

Create your project directory structure:

```bash
mkdir -p my_project/{data,output,configs}
cd my_project

# Copy example config
cp /path/to/C3PRO-MIL/configs/example_config.yaml configs/my_config.yaml
```

**Recommended structure**:
```
my_project/
├── data/
│   └── slides/              # WSI files (.ndpi, .svs)
├── output/
│   ├── qupath_project/      # QuPath project
│   ├── tiles/               # Exported cell tiles
│   ├── features/            # Feature embeddings
│   ├── clusters/            # Clustering results
│   ├── analysis/            # Statistical analysis
│   └── visualizations/      # Heatmaps and plots
└── configs/
    └── my_config.yaml       # Configuration file
```

---

## Configuration

### Creating a Configuration File

Edit `configs/my_config.yaml`:

```yaml
# Project Configuration
project:
  name: "MyPDAC_Study"
  root_dir: "/absolute/path/to/my_project"
  qupath_project: "/absolute/path/to/my_project/output/qupath_project/project.qpproj"

# Preprocessing (QuPath)
preprocessing:
  enabled: true
  qupath_path: "/Applications/QuPath.app"  # macOS
  # qupath_path: "/usr/local/QuPath"       # Linux
  # qupath_path: "C:\\QuPath\\QuPath.exe"  # Windows
  qupath_version: "0.5.1"
  cell_detection:
    method: "stardist"
    model: "dsb2018_heavy_augment"
  tile_export:
    size: 224
    format: "jpg"
    quality: 90

# Feature Extraction (UNI2)
features:
  enabled: true
  model: "uni2"
  batch_size: 128       # Adjust based on GPU memory
  device: "cuda"        # or "cpu"
  num_workers: 4
  output_format: "npz"  # or "h5"

# Clustering
clustering:
  enabled: true
  method: "knn_leiden"  # Options: knn_leiden, kmeans, hdbscan, cherry_picked
  
  # KNN-Leiden parameters
  knn_leiden:
    k_neighbors: 30
    resolution: 1.0
    n_pcs: 50
    mode: "global"      # or "per_slide"
  
  # K-means parameters (if method: "kmeans")
  kmeans:
    n_clusters: 30
    n_components_umap: 3
    random_state: 42
  
  # HDBSCAN parameters (if method: "hdbscan")
  hdbscan:
    min_cluster_size: 100
    min_samples: 10
    use_gpu: true

# Analysis
analysis:
  enabled: true
  diagnostic_stats:
    enabled: true
    test_method: "chi2"    # or "fisher"
    alpha: 0.05
  spatial_scoring:
    enabled: true
    window_size: 500
    step_size: 250
  survival_analysis:
    enabled: true
    time_column: "survival_time"
    event_column: "event"

# Visualization
visualization:
  enabled: true
  heatmaps:
    enabled: true
    downsample: 4
    colormap: "viridis"
  cluster_sampling:
    enabled: true
    n_samples: 5
    method: "diverse"
  shap_analysis:
    enabled: true
    n_top_clusters: 10

# Logging
logging:
  level: "INFO"          # DEBUG, INFO, WARNING, ERROR
  log_file: "output/pipeline.log"
```

### Configuration Tips

**GPU Memory Management**:
```yaml
# For 48GB GPU (A6000)
features:
  batch_size: 256

# For 24GB GPU (RTX 3090)
features:
  batch_size: 128

# For 12GB GPU (RTX 3060)
features:
  batch_size: 64

# For CPU only
features:
  batch_size: 32
  device: "cpu"
```

**Clustering Method Selection**:
- **knn_leiden**: Best for biological structure discovery (recommended)
- **kmeans**: Fast, good for initial exploration
- **hdbscan**: Automatic cluster number detection, handles noise
- **cherry_picked**: For analyzing specific slides

---

## Pipeline Workflow

### Full Pipeline Execution

**Option 1: Python API**
```python
from c3pro_mil.pipeline.orchestrator import PipelineOrchestrator

# Initialize pipeline
pipeline = PipelineOrchestrator("configs/my_config.yaml")

# Run complete pipeline
pipeline.run_full_pipeline()
```

**Option 2: CLI**
```bash
c3pro-mil run-full configs/my_config.yaml
```

**Option 3: Python script**
```bash
python3 main.py --config configs/my_config.yaml --mode full
```

### Step-by-Step Execution

Run individual pipeline steps:

```python
from c3pro_mil.pipeline.orchestrator import PipelineOrchestrator

pipeline = PipelineOrchestrator("configs/my_config.yaml")

# Step 1: Preprocessing
pipeline.run_preprocessing()

# Step 2: Feature Extraction
pipeline.run_feature_extraction()

# Step 3: Clustering
pipeline.run_clustering()

# Step 4: Analysis
pipeline.run_analysis()

# Step 5: Visualization
pipeline.run_visualization()
```

Or via CLI:
```bash
c3pro-mil preprocess configs/my_config.yaml
c3pro-mil extract-features configs/my_config.yaml
c3pro-mil cluster configs/my_config.yaml
c3pro-mil analyze configs/my_config.yaml
c3pro-mil visualize configs/my_config.yaml
```

---

## Module-by-Module Guide

### 1. Preprocessing with QuPath

#### Setting Up QuPath Project

**Create Project**:
```python
from c3pro_mil.pipeline.preprocessing import QuPathRunner

runner = QuPathRunner(
    qupath_path="/Applications/QuPath.app",
    project_path="/path/to/project.qpproj"
)

# Create new project and import slides
runner.run_script(
    "groovy/00_create_project.groovy",
    slide_dir="/path/to/slides"
)
```

**Or manually in QuPath**:
1. Open QuPath
2. Create new project: `File > Project > Create project`
3. Add images: `File > Add images`

#### Running Cell Detection

```python
# Run StarDist cell detection
runner.run_script(
    "groovy/01_he_stardist_cell_segmentation.groovy",
    model="dsb2018_heavy_augment"
)
```

**Parameters**:
- `model`: StarDist model name
  - `"dsb2018_heavy_augment"`: Default, works well for H&E
  - `"he_heavy_augment"`: Optimized for H&E staining

**Expected Output**:
- Cell detection annotations in QuPath project
- Detection metadata (cell count, coordinates)

**Quality Control**:
```python
# Export QC thumbnails
runner.run_script(
    "groovy/00c_export_cell_detection_qc_thumbnails.groovy",
    output_dir="/path/to/qc_thumbnails"
)
```

Review thumbnails to verify detection quality.

#### Exporting Cell Tiles

```python
# Export 224x224 tiles for each detected cell
runner.run_script(
    "groovy/02_he_wsubfolder_jpg_cell_tile_224x224.groovy",
    output_dir="/path/to/tiles",
    tile_size=224,
    format="jpg"
)
```

**Output Structure**:
```
tiles/
├── slide_001/
│   ├── cell_00001.jpg
│   ├── cell_00002.jpg
│   └── ...
├── slide_002/
│   └── ...
└── metadata.csv
```

**Troubleshooting**:
- **Memory errors**: Reduce `memory_gb` parameter in QuPathRunner
- **Slow processing**: Process slides in batches
- **Missing cells**: Adjust StarDist threshold in Groovy script

---

### 2. Feature Extraction with UNI2

#### Basic Feature Extraction

```python
from c3pro_mil.pipeline.features import UNI2Extractor

# Initialize extractor
extractor = UNI2Extractor(
    model_name="uni2",
    device="cuda",
    batch_size=128
)

# Extract features from tiles
features = extractor.extract_from_directory(
    tile_dir="/path/to/tiles",
    output_path="/path/to/features.npz"
)

print(f"Extracted features: {features.shape}")  # (N, 1536)
```

#### Processing Large Datasets

For large datasets (>1M cells), process in batches:

```python
import os
from glob import glob

# Get all slide directories
slide_dirs = glob("/path/to/tiles/*/")

# Process each slide separately
for slide_dir in slide_dirs:
    slide_name = os.path.basename(slide_dir.rstrip('/'))
    
    print(f"Processing {slide_name}...")
    
    features = extractor.extract_from_directory(
        tile_dir=slide_dir,
        output_path=f"/path/to/features/{slide_name}_features.npz"
    )
    
    print(f"  Extracted {features.shape[0]} cells")
```

#### GPU Memory Management

Monitor GPU usage:
```python
from c3pro_mil.utils import GPUManager

# Check GPU status
gpu_info = GPUManager.detect_gpu()
print(f"GPU: {gpu_info['device_name']}")
print(f"Memory: {gpu_info['total_memory'] / 1e9:.1f} GB")

# Extract features
features = extractor.extract_from_directory(...)

# Clean up GPU memory
GPUManager.cleanup_gpu()
```

**Performance Tips**:
- **Batch size**: Larger = faster but more memory
- **Num workers**: Match CPU cores (typically 4-8)
- **Mixed precision**: Enabled by default for speed

#### Output Format

**NPZ file contains**:
```python
import numpy as np

# Load features
data = np.load("features.npz", allow_pickle=True)

features = data['features']      # (N, 1536) float32
file_paths = data['file_paths']  # (N,) string
metadata = data['metadata'].item()  # dict

print(f"Features: {features.shape}")
print(f"Metadata: {metadata.keys()}")
```

---

### 3. Clustering

#### KNN-Leiden Clustering (Recommended)

```python
from c3pro_mil.pipeline.clustering import KNNLeidenClustering

# Initialize clustering
clustering = KNNLeidenClustering(
    k_neighbors=30,
    resolution=1.0,
    n_pcs=50,
    use_gpu=True
)

# Run global clustering
results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/clusters",
    mode="global"  # All slides together
)

# Or per-slide clustering
results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/clusters",
    mode="per_slide"  # Each slide separately
)
```

**Parameter Tuning**:
- `k_neighbors`: Higher = larger clusters (try 15-50)
- `resolution`: Higher = more clusters (try 0.5-2.0)
- `n_pcs`: PCA components (typically 30-100)

#### K-means Clustering

```python
from c3pro_mil.pipeline.clustering import KMeansClustering

clustering = KMeansClustering(
    n_clusters=30,
    n_components_umap=3,
    random_state=42
)

results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/clusters"
)

# Access results
print(f"Cluster labels: {results['cluster_labels'].shape}")
print(f"UMAP embedding: {results['umap_embedding'].shape}")
```

**Choosing Number of Clusters**:
```python
# Try multiple k values
for k in [20, 30, 40, 50]:
    clustering = KMeansClustering(n_clusters=k)
    results = clustering.fit_predict(
        features="/path/to/features.npz",
        output_dir=f"/path/to/clusters_k{k}"
    )
```

#### HDBSCAN Clustering

```python
from c3pro_mil.pipeline.clustering import HDBSCANClustering

clustering = HDBSCANClustering(
    min_cluster_size=100,  # Minimum cells per cluster
    min_samples=10,
    use_gpu=True
)

results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/clusters"
)

# Check number of clusters found
n_clusters = len(set(results['cluster_labels'])) - 1  # -1 for noise
print(f"Found {n_clusters} clusters")
```

**HDBSCAN advantages**:
- Automatic cluster number detection
- Handles varying density
- Identifies noise points (label = -1)

#### Cherry-Picked Clustering

For analyzing specific slides:

```python
from c3pro_mil.pipeline.clustering import CherryPickedClustering

# Specify slides to analyze
slides = ["PDAC_001", "PDAC_005", "PDAC_010", "PDAC_015"]

clustering = CherryPickedClustering(
    slide_list=slides,
    use_elbow_method=True  # Auto-select k
)

results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/cherry_picked"
)

print(f"Optimal k: {results['optimal_k']}")
```

#### Clustering Output Files

All clustering methods produce:
```
clusters/
├── clusters.csv              # Cell IDs and cluster labels
├── umap_embedding.csv        # UMAP coordinates
├── cluster_stats.csv         # Per-cluster statistics
├── umap_plot.png             # UMAP visualization
└── cluster_metadata.json     # Parameters and metadata
```

---

### 4. Analysis

#### Diagnostic Statistics

Analyze cluster-diagnosis associations:

```python
from c3pro_mil.pipeline.analysis import DiagnosticStats

stats = DiagnosticStats(
    output_dir="/path/to/analysis",
    alpha=0.05  # Significance level
)

results = stats.run(
    cluster_file="/path/to/clusters/clusters.csv",
    metadata_file="/path/to/metadata.csv",
    test_method="chi2"  # or "fisher"
)

# View significant clusters
sig_clusters = results['significant_clusters']
print(f"Significant clusters (p < 0.05): {sig_clusters}")
```

**Metadata CSV format**:
```csv
cell_id,slide_id,diagnosis,grade,stage
cell_001,slide_001,PDAC,G2,T2
cell_002,slide_001,PDAC,G2,T2
cell_003,slide_002,Normal,NA,NA
...
```

#### Spatial Scoring

Calculate spatial enrichment:

```python
from c3pro_mil.pipeline.analysis import SpatialScoring

spatial = SpatialScoring(
    window_size=500,      # 500 pixels
    step_size=250,        # 50% overlap
    min_cells_per_window=10
)

scores = spatial.run(
    cluster_file="/path/to/clusters/clusters.csv",
    coordinates_file="/path/to/coordinates.csv",
    output_dir="/path/to/spatial"
)

# Identify hotspots
hotspots = scores['hotspots']
print(f"Found {len(hotspots)} enrichment hotspots")
```

**Coordinates CSV format**:
```csv
cell_id,x,y
cell_001,1024,2048
cell_002,1050,2055
...
```

#### Survival Analysis

**Kaplan-Meier Analysis**:
```python
from c3pro_mil.pipeline.analysis import SurvivalAnalysis

survival = SurvivalAnalysis(
    time_column="days_to_death",
    event_column="vital_status",
    output_dir="/path/to/survival"
)

# Run Kaplan-Meier
km_results = survival.run_kaplan_meier(
    cluster_file="/path/to/clusters/clusters.csv",
    clinical_data="/path/to/clinical.csv",
    stratify_by="cluster_dominance"
)

print(f"Log-rank p-value: {km_results['log_rank_p']:.4f}")
```

**Cox Regression**:
```python
# Cox proportional hazards
cox_results = survival.run_cox_regression(
    cluster_file="/path/to/clusters/clusters.csv",
    clinical_data="/path/to/clinical.csv",
    covariates=["age", "stage", "grade", "cluster_5_percent"]
)

print("Hazard ratios:")
print(cox_results['hazard_ratios'])
```

---

### 5. Visualization

#### Spatial Heatmaps

Generate heatmaps on whole slides:

```python
from c3pro_mil.pipeline.visualization import HeatmapGenerator

heatmap = HeatmapGenerator(
    tile_size=224,
    downsample=4,
    colormap="viridis"
)

# Generate heatmap for specific cluster
heatmap.generate(
    slide_path="/path/to/slide.ndpi",
    cluster_file="/path/to/clusters/clusters.csv",
    coordinates_file="/path/to/coordinates.csv",
    output_path="/path/to/heatmaps/cluster_5_heatmap.png",
    cluster_id=5,
    alpha=0.6  # Overlay transparency
)
```

**Generate heatmaps for all clusters**:
```python
import pandas as pd

clusters_df = pd.read_csv("/path/to/clusters/clusters.csv")
unique_clusters = clusters_df['cluster'].unique()

for cluster_id in unique_clusters:
    heatmap.generate(
        slide_path="/path/to/slide.ndpi",
        cluster_file="/path/to/clusters/clusters.csv",
        coordinates_file="/path/to/coordinates.csv",
        output_path=f"/path/to/heatmaps/cluster_{cluster_id}.png",
        cluster_id=cluster_id
    )
    print(f"Generated heatmap for cluster {cluster_id}")
```

#### Cluster Sampling

Sample representative tiles:

```python
from c3pro_mil.pipeline.visualization import ClusterSampler

sampler = ClusterSampler(
    n_samples_per_cluster=10,
    sampling_method="diverse"  # or "centroid", "random"
)

sampler.sample(
    cluster_file="/path/to/clusters/clusters.csv",
    features_file="/path/to/features.npz",
    tile_dir="/path/to/tiles",
    output_dir="/path/to/samples"
)
```

**Output**: Grid images showing representative tiles per cluster

**Sampling methods**:
- `"centroid"`: Tiles closest to cluster center
- `"diverse"`: Maximum diversity within cluster
- `"random"`: Random selection

#### SHAP Analysis

Identify most important clusters:

```python
from c3pro_mil.pipeline.visualization import ShapClusterExtractor

shap = ShapClusterExtractor(
    model_type="xgboost",
    n_top_clusters=10
)

shap_results = shap.extract(
    cluster_file="/path/to/clusters/clusters.csv",
    features_file="/path/to/features.npz",
    target_file="/path/to/targets.csv",
    output_dir="/path/to/shap"
)

print(f"Top clusters: {shap_results['top_clusters']}")
```

**Target CSV format**:
```csv
cell_id,target
cell_001,1  # PDAC
cell_002,1
cell_003,0  # Normal
...
```

---

## Common Use Cases

### Use Case 1: New Dataset Analysis

Complete workflow for new dataset:

```python
from c3pro_mil.pipeline.orchestrator import PipelineOrchestrator

# 1. Create configuration
config_path = "configs/new_dataset.yaml"

# 2. Initialize pipeline
pipeline = PipelineOrchestrator(config_path)

# 3. Run full pipeline
pipeline.run_full_pipeline()

# Pipeline will:
# - Run cell detection in QuPath
# - Export cell tiles
# - Extract UNI2 features
# - Run KNN-Leiden clustering
# - Generate diagnostic statistics
# - Create spatial heatmaps
```

### Use Case 2: Comparing Clustering Methods

Compare different clustering algorithms:

```python
from c3pro_mil.pipeline.clustering import (
    KNNLeidenClustering, KMeansClustering, HDBSCANClustering
)

features = "/path/to/features.npz"

# Method 1: KNN-Leiden
knn_leiden = KNNLeidenClustering(k_neighbors=30, resolution=1.0)
results_knn = knn_leiden.fit_predict(features, "output/knn_leiden")

# Method 2: K-means
kmeans = KMeansClustering(n_clusters=30)
results_kmeans = kmeans.fit_predict(features, "output/kmeans")

# Method 3: HDBSCAN
hdbscan = HDBSCANClustering(min_cluster_size=100)
results_hdbscan = hdbscan.fit_predict(features, "output/hdbscan")

# Compare cluster counts
print(f"KNN-Leiden: {len(set(results_knn['cluster_labels']))} clusters")
print(f"K-means: {len(set(results_kmeans['cluster_labels']))} clusters")
print(f"HDBSCAN: {len(set(results_hdbscan['cluster_labels']))} clusters")
```

### Use Case 3: Batch Processing Multiple Projects

Process multiple projects in batch:

```python
import os
from pathlib import Path

projects = [
    "project_001",
    "project_002",
    "project_003"
]

for project_name in projects:
    print(f"\n{'='*60}")
    print(f"Processing {project_name}")
    print(f"{'='*60}")
    
    # Create project-specific config
    config_path = f"configs/{project_name}.yaml"
    
    # Run pipeline
    pipeline = PipelineOrchestrator(config_path)
    
    try:
        pipeline.run_full_pipeline()
        print(f"✓ {project_name} completed successfully")
    except Exception as e:
        print(f"✗ {project_name} failed: {e}")
        continue
```

### Use Case 4: Re-running Analysis with Different Parameters

Re-analyze existing features:

```python
# Features already extracted, try different clustering
features = "/path/to/features.npz"

# Try different k values for K-means
for k in [20, 30, 40, 50]:
    clustering = KMeansClustering(n_clusters=k, random_state=42)
    results = clustering.fit_predict(
        features=features,
        output_dir=f"/path/to/clusters_k{k}"
    )
    
    # Run analysis on each
    stats = DiagnosticStats(output_dir=f"/path/to/analysis_k{k}")
    stats.run(
        cluster_file=f"/path/to/clusters_k{k}/clusters.csv",
        metadata_file="/path/to/metadata.csv"
    )
```

---

## Troubleshooting

### Common Issues

#### Issue: Out of GPU Memory

**Symptoms**: `RuntimeError: CUDA out of memory`

**Solutions**:
```python
# 1. Reduce batch size
extractor = UNI2Extractor(batch_size=64)  # Instead of 128

# 2. Clear GPU cache between operations
from c3pro_mil.utils import GPUManager
GPUManager.cleanup_gpu()

# 3. Process in smaller batches
for batch in slide_batches:
    features = extractor.extract_from_directory(batch)
    GPUManager.cleanup_gpu()

# 4. Use CPU
extractor = UNI2Extractor(device="cpu", batch_size=32)
```

#### Issue: QuPath Script Fails

**Symptoms**: Non-zero exit code from QuPathRunner

**Solutions**:
```python
# 1. Check QuPath path
runner = QuPathRunner(
    qupath_path="/Applications/QuPath.app",  # Verify this path
    project_path="/path/to/project.qpproj"
)

# 2. Increase memory
runner = QuPathRunner(
    qupath_path="/Applications/QuPath.app",
    project_path="/path/to/project.qpproj",
    memory_gb=32  # Increase from default 16
)

# 3. Check QuPath logs
# QuPath logs are typically in: ~/.qupath/logs/
```

#### Issue: Missing Dependencies

**Symptoms**: `ImportError: No module named 'scanpy'`

**Solution**:
```bash
# Install specific extras
pip install -e .[clustering]

# Or install all
pip install -e .[all]

# Or specific package
pip install scanpy igraph leidenalg
```

#### Issue: Clustering Takes Too Long

**Solutions**:
```python
# 1. Reduce number of PCA components
clustering = KNNLeidenClustering(n_pcs=30)  # Instead of 50

# 2. Use fewer neighbors
clustering = KNNLeidenClustering(k_neighbors=15)  # Instead of 30

# 3. Enable GPU acceleration
clustering = KNNLeidenClustering(use_gpu=True)

# 4. For huge datasets, use random sampling
import numpy as np

# Load features
data = np.load("features.npz")
features = data['features']

# Sample 100k cells
n_sample = 100000
indices = np.random.choice(len(features), n_sample, replace=False)
sampled_features = features[indices]

# Cluster sample
clustering.fit_predict(sampled_features, "output/sampled")
```

---

## Performance Optimization

### Hardware Recommendations

**GPU**:
- Minimum: NVIDIA GTX 1080 (8GB)
- Recommended: NVIDIA RTX 3090 (24GB) or A6000 (48GB)
- Optimal: NVIDIA A100 (80GB)

**CPU**:
- Minimum: 8 cores
- Recommended: 16-32 cores
- Data loading benefits from more cores

**Memory**:
- Minimum: 32 GB RAM
- Recommended: 64-128 GB RAM
- Large datasets may need 256+ GB

**Storage**:
- SSD strongly recommended
- 1TB+ for typical project
- Network storage may be slower

### Performance Benchmarks

**Feature Extraction** (UNI2, batch_size=128, RTX 3090):
- 10K cells: ~2 minutes
- 100K cells: ~15 minutes
- 1M cells: ~2.5 hours

**Clustering** (KNN-Leiden, k=30, resolution=1.0):
- 100K cells: ~5 minutes
- 1M cells: ~30 minutes
- 10M cells: ~4 hours

**Total Pipeline** (100 slides, ~10M cells):
- Preprocessing: 2-4 hours
- Feature extraction: 2-3 hours
- Clustering: 30 minutes
- Analysis: 30 minutes
- Visualization: 1 hour
- **Total: 6-9 hours**

### Optimization Tips

**1. Parallel Processing**:
```python
from concurrent.futures import ProcessPoolExecutor

slide_dirs = glob("/path/to/tiles/*/")

def process_slide(slide_dir):
    extractor = UNI2Extractor(device="cuda", batch_size=128)
    features = extractor.extract_from_directory(slide_dir, ...)
    return features

# Process multiple slides in parallel
with ProcessPoolExecutor(max_workers=4) as executor:
    results = executor.map(process_slide, slide_dirs)
```

**2. Caching Results**:
```python
import os

# Check if features already exist
feature_file = "/path/to/features.npz"

if os.path.exists(feature_file):
    print("Loading cached features")
    features = np.load(feature_file)['features']
else:
    print("Extracting features")
    extractor = UNI2Extractor()
    features = extractor.extract_from_directory(...)
```

**3. Progressive Processing**:
```python
# Process and analyze progressively
for slide_batch in slide_batches:
    # Extract features
    features = extractor.extract_from_directory(slide_batch)
    
    # Cluster immediately
    clustering.fit_predict(features, f"output/batch_{i}")
    
    # Free memory
    del features
    GPUManager.cleanup_gpu()
```

---

## Best Practices

### 1. Project Organization

```
project/
├── data/
│   ├── raw_slides/          # Original WSI files (read-only)
│   └── metadata.csv         # Slide metadata
├── output/
│   ├── preprocessing/
│   │   ├── qupath_project/
│   │   └── tiles/
│   ├── features/
│   ├── clustering/
│   │   ├── knn_leiden/
│   │   ├── kmeans/
│   │   └── hdbscan/
│   ├── analysis/
│   └── visualizations/
├── configs/
│   ├── dev_config.yaml      # Development/testing
│   └── prod_config.yaml     # Production
├── logs/
│   └── pipeline_YYYYMMDD.log
└── results/
    └── figures/             # Publication-ready figures
```

### 2. Version Control

```bash
# Track configuration files
git add configs/*.yaml

# Track scripts and notebooks
git add scripts/*.py notebooks/*.ipynb

# Don't track data or outputs
echo "data/" >> .gitignore
echo "output/" >> .gitignore
echo "*.npz" >> .gitignore
```

### 3. Documentation

Document your analysis:
```python
# analysis_notebook.ipynb

"""
# PDAC Study Analysis

**Date**: 2026-01-30
**Dataset**: PDAC cohort (N=100 slides)
**Goal**: Identify cell clusters associated with poor prognosis

## Configuration
- Clustering: KNN-Leiden (k=30, resolution=1.0)
- Features: UNI2 (1536-dim)
- Analysis: Survival analysis with Cox regression
"""

# Your analysis code...
```

### 4. Reproducibility

Ensure reproducible results:
```python
import random
import numpy as np

# Set seeds
random.seed(42)
np.random.seed(42)

# Use fixed random_state in clustering
clustering = KMeansClustering(
    n_clusters=30,
    random_state=42
)
```

### 5. Quality Control

Always perform QC:
```python
# 1. Check cell detection quality
runner.run_script("groovy/export_qc_thumbnails.groovy")

# 2. Verify feature extraction
features = np.load("features.npz")['features']
print(f"Features shape: {features.shape}")
print(f"Features range: [{features.min():.2f}, {features.max():.2f}]")
assert features.shape[1] == 1536, "Wrong feature dimension!"

# 3. Validate clustering
clusters = pd.read_csv("clusters.csv")
print(f"Number of clusters: {clusters['cluster'].nunique()}")
print(f"Cluster sizes:\n{clusters['cluster'].value_counts()}")

# 4. Check for outliers
# Clusters with <10 cells may be noise
small_clusters = clusters['cluster'].value_counts()[lambda x: x < 10]
print(f"Small clusters: {len(small_clusters)}")
```

---

## Next Steps

After completing the pipeline:

1. **Validate Results**: Review heatmaps and cluster samples
2. **Statistical Analysis**: Run diagnostic stats and survival analysis
3. **Interpretation**: Consult with pathologists to interpret clusters
4. **Refinement**: Adjust parameters and re-run if needed
5. **Publication**: Generate publication-ready figures

---

## Additional Resources

- **API Reference**: [docs/API_REFERENCE.md](API_REFERENCE.md)
- **Installation Guide**: [INSTALL.md](../INSTALL.md)
- **Testing Guide**: [tests/TESTING.md](../tests/TESTING.md)
- **Contributing**: [CONTRIBUTING.md](../CONTRIBUTING.md)

For support, open an issue on [GitHub](https://github.com/your-repo/C3PRO-MIL/issues).
