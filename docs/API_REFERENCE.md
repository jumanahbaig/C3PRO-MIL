# C3PRO-MIL API Reference

Complete API documentation for all C3PRO-MIL modules, classes, and functions.

## Table of Contents

- [Core Utilities](#core-utilities)
  - [Configuration Management](#configuration-management)
  - [GPU Management](#gpu-management)
  - [Logging](#logging)
- [Pipeline Modules](#pipeline-modules)
  - [Preprocessing](#preprocessing)
  - [Feature Extraction](#feature-extraction)
  - [Clustering](#clustering)
  - [Analysis](#analysis)
  - [Visualization](#visualization)
  - [Orchestrator](#orchestrator)

---

## Core Utilities

### Configuration Management

#### `c3pro_mil.utils.config_loader.Config`

Configuration management class that loads and validates YAML configuration files.

**Constructor**
```python
Config(config_path: str)
```

**Parameters**:
- `config_path` (str): Path to YAML configuration file

**Attributes**:
- `config` (dict): Loaded configuration dictionary
- `config_path` (str): Path to configuration file

**Methods**:

##### `get(key: str, default=None)`
Get configuration value by key with optional default.

```python
config = Config("configs/example_config.yaml")
value = config.get("project.name", "DefaultProject")
```

**Parameters**:
- `key` (str): Dot-separated key path (e.g., "project.name")
- `default` (any, optional): Default value if key not found

**Returns**: Configuration value or default

##### `validate()`
Validate required configuration fields.

```python
config.validate()
```

**Raises**:
- `ValueError`: If required fields are missing

##### `get_path(key: str, create: bool = False)`
Get absolute path from configuration, optionally creating directories.

```python
output_dir = config.get_path("output.directory", create=True)
```

**Parameters**:
- `key` (str): Configuration key for path
- `create` (bool, optional): Create directory if it doesn't exist

**Returns**: `Path` object

**Example Configuration**:
```yaml
project:
  name: "PDAC100"
  root_dir: "/path/to/project"
  qupath_project: "/path/to/project.qpproj"

preprocessing:
  enabled: true
  qupath_version: "0.5.1"
  cell_detection: "stardist"

features:
  enabled: true
  model: "uni2"
  batch_size: 128
  device: "cuda"
```

---

### GPU Management

#### `c3pro_mil.utils.gpu_manager.GPUManager`

GPU detection, management, and cleanup utilities.

**Class Methods**:

##### `detect_gpu() -> Dict[str, Any]`
Detect available GPUs and CUDA capabilities.

```python
from c3pro_mil.utils import GPUManager

gpu_info = GPUManager.detect_gpu()
print(f"CUDA available: {gpu_info['cuda_available']}")
print(f"Device count: {gpu_info['device_count']}")
```

**Returns**: Dictionary with GPU information:
- `cuda_available` (bool): Whether CUDA is available
- `device_count` (int): Number of GPUs
- `device_name` (str): Name of primary GPU
- `device_capability` (tuple): Compute capability
- `total_memory` (int): Total GPU memory in bytes

##### `cleanup_gpu()`
Clean up GPU memory and cache.

```python
GPUManager.cleanup_gpu()
```

**Usage**:
- Call after large GPU operations
- Use in exception handlers
- Call between pipeline steps

##### `get_optimal_batch_size(model_size_mb: int, available_memory_mb: int) -> int`
Calculate optimal batch size based on model and memory.

```python
batch_size = GPUManager.get_optimal_batch_size(
    model_size_mb=500,
    available_memory_mb=40000
)
```

**Parameters**:
- `model_size_mb` (int): Model size in megabytes
- `available_memory_mb` (int): Available GPU memory in MB

**Returns**: Optimal batch size (int)

##### `select_device(preferred: str = "cuda") -> str`
Select best available device (cuda/cpu).

```python
device = GPUManager.select_device(preferred="cuda")
```

**Parameters**:
- `preferred` (str, optional): Preferred device ("cuda" or "cpu")

**Returns**: Selected device string

---

### Logging

#### `c3pro_mil.utils.logger`

Centralized logging utilities with colored output and structured formatting.

##### `setup_logger(name: str, level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger`

Set up logger with console and optional file output.

```python
from c3pro_mil.utils.logger import setup_logger

logger = setup_logger(
    name="my_module",
    level="DEBUG",
    log_file="logs/pipeline.log"
)
```

**Parameters**:
- `name` (str): Logger name
- `level` (str, optional): Logging level ("DEBUG", "INFO", "WARNING", "ERROR")
- `log_file` (str, optional): Path to log file

**Returns**: Configured `logging.Logger` instance

##### `get_logger(name: str) -> logging.Logger`

Get existing logger by name.

```python
from c3pro_mil.utils.logger import get_logger

logger = get_logger("my_module")
logger.info("Processing started")
```

**Parameters**:
- `name` (str): Logger name

**Returns**: `logging.Logger` instance

##### `LoggerContext`

Context manager for temporary logging configuration.

```python
from c3pro_mil.utils.logger import LoggerContext

with LoggerContext(level="DEBUG", log_file="temp.log"):
    logger.debug("Detailed debug information")
# Reverts to previous configuration after context
```

**Parameters**:
- `level` (str, optional): Temporary logging level
- `log_file` (str, optional): Temporary log file

---

## Pipeline Modules

### Preprocessing

#### `c3pro_mil.pipeline.preprocessing.QuPathRunner`

QuPath integration for running Groovy scripts from Python.

**Constructor**:
```python
QuPathRunner(
    qupath_path: str,
    project_path: str,
    memory_gb: int = 16
)
```

**Parameters**:
- `qupath_path` (str): Path to QuPath executable
- `project_path` (str): Path to QuPath project (.qpproj)
- `memory_gb` (int, optional): Memory allocation for QuPath (default: 16)

**Methods**:

##### `run_script(script_path: str, **kwargs) -> int`

Run a Groovy script in QuPath.

```python
runner = QuPathRunner(
    qupath_path="/Applications/QuPath.app",
    project_path="/path/to/project.qpproj"
)

# Run cell detection
result = runner.run_script(
    "groovy/stardist_cell_detection.groovy",
    model="dsb2018_heavy_augment"
)
```

**Parameters**:
- `script_path` (str): Path to Groovy script
- `**kwargs`: Additional parameters passed to script

**Returns**: Exit code (0 = success)

##### `get_available_scripts() -> List[str]`

List all available Groovy scripts.

```python
scripts = runner.get_available_scripts()
print(scripts)
# ['stardist_cell_detection.groovy', 'export_cell_tiles.groovy', ...]
```

**Returns**: List of script names

**Available Scripts**:
1. `00_create_project.groovy` - Create new QuPath project
2. `00a_import_trident_geojson.groovy` - Import TRIDENT annotations
3. `00b_export_annotated_thumbnails_qc.groovy` - Export QC thumbnails
4. `00c_export_cell_detection_qc_thumbnails.groovy` - Export cell detection QC
5. `01_he_stardist_cell_segmentation.groovy` - StarDist cell detection
6. `02_he_wsubfolder_jpg_cell_tile_224x224.groovy` - Export 224x224 cell tiles

---

### Feature Extraction

#### `c3pro_mil.pipeline.features.UNI2Extractor`

UNI2 Vision Transformer feature extraction for cell tiles.

**Constructor**:
```python
UNI2Extractor(
    model_name: str = "uni2",
    device: str = "cuda",
    batch_size: int = 128,
    num_workers: int = 4
)
```

**Parameters**:
- `model_name` (str, optional): Model identifier (default: "uni2")
- `device` (str, optional): Compute device ("cuda" or "cpu")
- `batch_size` (int, optional): Batch size for inference
- `num_workers` (int, optional): DataLoader workers

**Methods**:

##### `extract_from_directory(tile_dir: str, output_path: str, **kwargs) -> np.ndarray`

Extract features from all images in a directory.

```python
extractor = UNI2Extractor(device="cuda", batch_size=256)

features = extractor.extract_from_directory(
    tile_dir="/path/to/tiles",
    output_path="/path/to/features.npz",
    recursive=True,
    file_pattern="*.jpg"
)
```

**Parameters**:
- `tile_dir` (str): Directory containing tile images
- `output_path` (str): Path to save features (NPZ format)
- `recursive` (bool, optional): Search subdirectories
- `file_pattern` (str, optional): File glob pattern

**Returns**: Feature array (N x 1536)

##### `extract_from_files(file_list: List[str]) -> np.ndarray`

Extract features from specific files.

```python
files = ["tile_001.jpg", "tile_002.jpg"]
features = extractor.extract_from_files(files)
```

**Parameters**:
- `file_list` (List[str]): List of image file paths

**Returns**: Feature array (N x 1536)

##### `extract_single(image_path: str) -> np.ndarray`

Extract features from single image.

```python
feature_vector = extractor.extract_single("cell_tile.jpg")
print(feature_vector.shape)  # (1536,)
```

**Parameters**:
- `image_path` (str): Path to image file

**Returns**: Feature vector (1536-dim)

**Output Format**:
NPZ file contains:
- `features` (np.ndarray): Feature embeddings (N x 1536)
- `file_paths` (List[str]): Corresponding file paths
- `metadata` (dict): Extraction metadata

---

### Clustering

#### Base Clustering Interface

All clustering classes inherit from a common interface:

```python
class ClusteringBase:
    def fit_predict(
        self,
        features: Union[str, np.ndarray],
        output_dir: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Fit clustering and predict labels"""
        pass
```

---

#### `c3pro_mil.pipeline.clustering.KNNLeidenClustering`

KNN-Leiden graph-based clustering (per-slide and global).

**Constructor**:
```python
KNNLeidenClustering(
    k_neighbors: int = 30,
    resolution: float = 1.0,
    n_pcs: int = 50,
    use_gpu: bool = True
)
```

**Parameters**:
- `k_neighbors` (int, optional): Number of nearest neighbors (default: 30)
- `resolution` (float, optional): Leiden resolution parameter (default: 1.0)
- `n_pcs` (int, optional): Number of PCA components (default: 50)
- `use_gpu` (bool, optional): Use GPU acceleration if available

**Methods**:

##### `fit_predict(features, output_dir, mode="global", **kwargs)`

Run KNN-Leiden clustering.

```python
from c3pro_mil.pipeline.clustering import KNNLeidenClustering

clustering = KNNLeidenClustering(k_neighbors=30, resolution=1.0)

results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/output",
    mode="global"  # or "per_slide"
)
```

**Parameters**:
- `features` (str or np.ndarray): Feature file path or array
- `output_dir` (str): Output directory
- `mode` (str, optional): "global" or "per_slide" clustering
- `**kwargs`: Additional parameters

**Returns**: Dictionary with:
- `cluster_labels` (np.ndarray): Cluster assignments
- `umap_embedding` (np.ndarray): UMAP coordinates
- `metadata` (pd.DataFrame): Cell metadata with clusters

**Outputs**:
- `clusters.csv`: Cluster assignments
- `umap_embedding.csv`: UMAP coordinates
- `cluster_stats.csv`: Cluster statistics
- `umap_plot.png`: UMAP visualization

---

#### `c3pro_mil.pipeline.clustering.KMeansClustering`

K-means clustering with UMAP dimensionality reduction.

**Constructor**:
```python
KMeansClustering(
    n_clusters: int = 30,
    n_components_umap: int = 3,
    n_neighbors_umap: int = 15,
    min_dist_umap: float = 0.1,
    random_state: int = 42
)
```

**Parameters**:
- `n_clusters` (int, optional): Number of clusters (default: 30)
- `n_components_umap` (int, optional): UMAP dimensions (default: 3)
- `n_neighbors_umap` (int, optional): UMAP neighbors (default: 15)
- `min_dist_umap` (float, optional): UMAP min_dist (default: 0.1)
- `random_state` (int, optional): Random seed

**Methods**:

##### `fit_predict(features, output_dir, **kwargs)`

Run UMAP + K-means clustering.

```python
from c3pro_mil.pipeline.clustering import KMeansClustering

clustering = KMeansClustering(n_clusters=30, n_components_umap=3)

results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/output"
)
```

**Returns**: Dictionary with:
- `cluster_labels` (np.ndarray): K-means labels
- `umap_embedding` (np.ndarray): UMAP coordinates (N x 3)
- `cluster_centers` (np.ndarray): Cluster centroids

**Outputs**:
- `kmeans_clusters.csv`: Cluster assignments
- `umap_embeddings_3d.csv`: UMAP coordinates
- `umap_3d_interactive.html`: Interactive 3D plot (Plotly)
- `cluster_stats.csv`: Cluster statistics

---

#### `c3pro_mil.pipeline.clustering.HDBSCANClustering`

Hierarchical density-based clustering with GPU acceleration.

**Constructor**:
```python
HDBSCANClustering(
    min_cluster_size: int = 100,
    min_samples: int = 10,
    metric: str = "euclidean",
    use_gpu: bool = True
)
```

**Parameters**:
- `min_cluster_size` (int, optional): Minimum cluster size (default: 100)
- `min_samples` (int, optional): Minimum samples (default: 10)
- `metric` (str, optional): Distance metric (default: "euclidean")
- `use_gpu` (bool, optional): Use cuML if available (default: True)

**Methods**:

##### `fit_predict(features, output_dir, **kwargs)`

Run HDBSCAN clustering.

```python
from c3pro_mil.pipeline.clustering import HDBSCANClustering

clustering = HDBSCANClustering(
    min_cluster_size=100,
    use_gpu=True
)

results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/output"
)
```

**Returns**: Dictionary with:
- `cluster_labels` (np.ndarray): Cluster assignments (-1 = noise)
- `probabilities` (np.ndarray): Cluster membership probabilities
- `outlier_scores` (np.ndarray): Outlier scores

**Outputs**:
- `hdbscan_clusters.csv`: Cluster assignments
- `cluster_probabilities.csv`: Membership probabilities
- `cluster_hierarchy.png`: Dendrogram visualization

---

#### `c3pro_mil.pipeline.clustering.CherryPickedClustering`

Clustering analysis on manually curated slides.

**Constructor**:
```python
CherryPickedClustering(
    slide_list: Optional[List[str]] = None,
    n_clusters: Optional[int] = None,
    use_elbow_method: bool = True
)
```

**Parameters**:
- `slide_list` (List[str], optional): List of slide IDs (default: PDAC100 subset)
- `n_clusters` (int, optional): Number of clusters (auto-detect if None)
- `use_elbow_method` (bool, optional): Use elbow method for k selection

**Methods**:

##### `fit_predict(features, output_dir, **kwargs)`

Run clustering on cherry-picked slides.

```python
from c3pro_mil.pipeline.clustering import CherryPickedClustering

clustering = CherryPickedClustering(
    slide_list=["PDAC_001", "PDAC_005", "PDAC_010"],
    use_elbow_method=True
)

results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/output"
)
```

**Returns**: Dictionary with:
- `cluster_labels` (np.ndarray): Cluster assignments
- `optimal_k` (int): Selected number of clusters
- `elbow_scores` (List[float]): Elbow method scores

**Outputs**:
- `cherry_picked_clusters.csv`: Cluster assignments
- `elbow_plot.png`: Elbow method visualization
- `umap_cherry_picked.png`: UMAP plot

---

### Analysis

#### `c3pro_mil.pipeline.analysis.DiagnosticStats`

Statistical analysis of cluster-diagnosis associations.

**Constructor**:
```python
DiagnosticStats(
    output_dir: str,
    alpha: float = 0.05
)
```

**Parameters**:
- `output_dir` (str): Output directory
- `alpha` (float, optional): Significance level (default: 0.05)

**Methods**:

##### `run(cluster_file: str, metadata_file: str, **kwargs)`

Run diagnostic statistics.

```python
from c3pro_mil.pipeline.analysis import DiagnosticStats

stats = DiagnosticStats(output_dir="/path/to/output")

results = stats.run(
    cluster_file="/path/to/clusters.csv",
    metadata_file="/path/to/metadata.csv",
    test_method="chi2"  # or "fisher"
)
```

**Parameters**:
- `cluster_file` (str): Path to cluster assignments CSV
- `metadata_file` (str): Path to metadata with diagnosis labels
- `test_method` (str, optional): Statistical test ("chi2" or "fisher")

**Returns**: Dictionary with:
- `p_values` (pd.DataFrame): P-values per cluster
- `effect_sizes` (pd.DataFrame): Effect sizes
- `significant_clusters` (List[int]): Clusters with p < alpha

**Outputs**:
- `diagnostic_stats.csv`: Statistical test results
- `cluster_diagnosis_heatmap.png`: Association heatmap
- `significant_clusters.txt`: List of significant clusters

---

#### `c3pro_mil.pipeline.analysis.SpatialScoring`

Spatial enrichment analysis for clusters.

**Constructor**:
```python
SpatialScoring(
    window_size: int = 500,
    step_size: int = 250,
    min_cells_per_window: int = 10
)
```

**Parameters**:
- `window_size` (int, optional): Spatial window size in pixels (default: 500)
- `step_size` (int, optional): Step size for sliding window (default: 250)
- `min_cells_per_window` (int, optional): Minimum cells per window (default: 10)

**Methods**:

##### `run(cluster_file: str, coordinates_file: str, **kwargs)`

Generate spatial enrichment scores.

```python
from c3pro_mil.pipeline.analysis import SpatialScoring

spatial = SpatialScoring(window_size=500)

scores = spatial.run(
    cluster_file="/path/to/clusters.csv",
    coordinates_file="/path/to/coordinates.csv",
    output_dir="/path/to/output"
)
```

**Parameters**:
- `cluster_file` (str): Path to cluster assignments
- `coordinates_file` (str): Path to cell coordinates (x, y)
- `output_dir` (str): Output directory

**Returns**: Dictionary with:
- `enrichment_scores` (pd.DataFrame): Scores per window
- `hotspots` (pd.DataFrame): Identified enrichment hotspots

**Outputs**:
- `spatial_scores.csv`: Enrichment scores per window
- `spatial_heatmap.png`: Heatmap visualization
- `hotspots.csv`: Enrichment hotspot coordinates

---

#### `c3pro_mil.pipeline.analysis.SurvivalAnalysis`

Survival analysis (Kaplan-Meier, Cox regression).

**Constructor**:
```python
SurvivalAnalysis(
    time_column: str = "survival_time",
    event_column: str = "event",
    output_dir: str = "."
)
```

**Parameters**:
- `time_column` (str, optional): Survival time column name
- `event_column` (str, optional): Event indicator column (1=death, 0=censored)
- `output_dir` (str, optional): Output directory

**Methods**:

##### `run_kaplan_meier(cluster_file: str, clinical_data: str, **kwargs)`

Run Kaplan-Meier survival analysis.

```python
from c3pro_mil.pipeline.analysis import SurvivalAnalysis

survival = SurvivalAnalysis(
    time_column="days_to_death",
    event_column="vital_status"
)

results = survival.run_kaplan_meier(
    cluster_file="/path/to/clusters.csv",
    clinical_data="/path/to/clinical.csv"
)
```

**Parameters**:
- `cluster_file` (str): Cluster assignments
- `clinical_data` (str): Clinical data with survival info
- `stratify_by` (str, optional): Stratification column

**Returns**: Dictionary with:
- `survival_curves` (Dict): Survival curves per group
- `log_rank_p` (float): Log-rank test p-value
- `median_survival` (Dict): Median survival times

**Outputs**:
- `kaplan_meier_curves.png`: Survival curves
- `survival_stats.csv`: Survival statistics
- `log_rank_test.txt`: Statistical test results

##### `run_cox_regression(cluster_file: str, clinical_data: str, covariates: List[str])`

Run Cox proportional hazards regression.

```python
results = survival.run_cox_regression(
    cluster_file="/path/to/clusters.csv",
    clinical_data="/path/to/clinical.csv",
    covariates=["age", "stage", "grade"]
)
```

**Parameters**:
- `cluster_file` (str): Cluster assignments
- `clinical_data` (str): Clinical data
- `covariates` (List[str]): Covariate columns

**Returns**: Dictionary with:
- `hazard_ratios` (pd.DataFrame): Hazard ratios with CI
- `p_values` (pd.DataFrame): P-values per covariate
- `c_index` (float): Concordance index

**Outputs**:
- `cox_regression_results.csv`: Regression coefficients
- `forest_plot.png`: Hazard ratio visualization

---

### Visualization

#### `c3pro_mil.pipeline.visualization.HeatmapGenerator`

Generate spatial heatmaps on whole slide images.

**Constructor**:
```python
HeatmapGenerator(
    tile_size: int = 224,
    downsample: int = 4,
    colormap: str = "viridis"
)
```

**Parameters**:
- `tile_size` (int, optional): Tile size in pixels (default: 224)
- `downsample` (int, optional): Downsampling factor (default: 4)
- `colormap` (str, optional): Matplotlib colormap (default: "viridis")

**Methods**:

##### `generate(slide_path: str, cluster_file: str, coordinates_file: str, output_path: str, **kwargs)`

Generate spatial heatmap.

```python
from c3pro_mil.pipeline.visualization import HeatmapGenerator

heatmap = HeatmapGenerator(downsample=4, colormap="jet")

heatmap.generate(
    slide_path="/path/to/slide.ndpi",
    cluster_file="/path/to/clusters.csv",
    coordinates_file="/path/to/coordinates.csv",
    output_path="/path/to/heatmap.png",
    cluster_id=5  # Visualize specific cluster
)
```

**Parameters**:
- `slide_path` (str): Path to whole slide image
- `cluster_file` (str): Cluster assignments CSV
- `coordinates_file` (str): Cell coordinates CSV
- `output_path` (str): Output image path
- `cluster_id` (int, optional): Specific cluster to visualize
- `alpha` (float, optional): Overlay transparency (0-1)

**Outputs**:
- Heatmap image (PNG/SVG)

---

#### `c3pro_mil.pipeline.visualization.ClusterSampler`

Sample representative tiles from each cluster.

**Constructor**:
```python
ClusterSampler(
    n_samples_per_cluster: int = 5,
    sampling_method: str = "centroid"
)
```

**Parameters**:
- `n_samples_per_cluster` (int, optional): Samples per cluster (default: 5)
- `sampling_method` (str, optional): "centroid", "random", or "diverse"

**Methods**:

##### `sample(cluster_file: str, features_file: str, tile_dir: str, output_dir: str, **kwargs)`

Sample representative tiles.

```python
from c3pro_mil.pipeline.visualization import ClusterSampler

sampler = ClusterSampler(
    n_samples_per_cluster=10,
    sampling_method="diverse"
)

sampler.sample(
    cluster_file="/path/to/clusters.csv",
    features_file="/path/to/features.npz",
    tile_dir="/path/to/tiles",
    output_dir="/path/to/samples"
)
```

**Parameters**:
- `cluster_file` (str): Cluster assignments
- `features_file` (str): Feature embeddings
- `tile_dir` (str): Directory with tile images
- `output_dir` (str): Output directory

**Outputs**:
- `cluster_XX_samples.png`: Grid of sampled tiles per cluster
- `sampling_metadata.csv`: Sample metadata

---

#### `c3pro_mil.pipeline.visualization.ShapClusterExtractor`

Extract top SHAP clusters for interpretability.

**Constructor**:
```python
ShapClusterExtractor(
    model_type: str = "xgboost",
    n_top_clusters: int = 10
)
```

**Parameters**:
- `model_type` (str, optional): Model for SHAP ("xgboost" or "random_forest")
- `n_top_clusters` (int, optional): Number of top clusters (default: 10)

**Methods**:

##### `extract(cluster_file: str, features_file: str, target_file: str, output_dir: str, **kwargs)`

Extract and visualize SHAP clusters.

```python
from c3pro_mil.pipeline.visualization import ShapClusterExtractor

shap_extractor = ShapClusterExtractor(
    model_type="xgboost",
    n_top_clusters=10
)

shap_extractor.extract(
    cluster_file="/path/to/clusters.csv",
    features_file="/path/to/features.npz",
    target_file="/path/to/targets.csv",
    output_dir="/path/to/shap"
)
```

**Parameters**:
- `cluster_file` (str): Cluster assignments
- `features_file` (str): Feature embeddings
- `target_file` (str): Target labels (diagnosis, survival)
- `output_dir` (str): Output directory

**Returns**: Dictionary with:
- `top_clusters` (List[int]): Most important clusters
- `shap_values` (np.ndarray): SHAP values

**Outputs**:
- `shap_summary.png`: SHAP summary plot
- `top_clusters_shap.csv`: Top clusters with SHAP scores
- `feature_importance.png`: Feature importance plot

---

### Orchestrator

#### `c3pro_mil.pipeline.orchestrator.PipelineOrchestrator`

High-level pipeline orchestrator for running complete workflows.

**Constructor**:
```python
PipelineOrchestrator(
    config_path: str,
    log_level: str = "INFO"
)
```

**Parameters**:
- `config_path` (str): Path to configuration YAML
- `log_level` (str, optional): Logging level (default: "INFO")

**Methods**:

##### `run_full_pipeline()`

Run complete pipeline from preprocessing to visualization.

```python
from c3pro_mil.pipeline.orchestrator import PipelineOrchestrator

pipeline = PipelineOrchestrator("configs/example_config.yaml")
pipeline.run_full_pipeline()
```

**Execution Order**:
1. Preprocessing (QuPath scripts)
2. Feature extraction (UNI2)
3. Clustering (KNN-Leiden/K-means/HDBSCAN)
4. Analysis (Diagnostics, Spatial, Survival)
5. Visualization (Heatmaps, Sampling, SHAP)

##### `run_preprocessing()`
Run preprocessing steps only.

##### `run_feature_extraction()`
Run feature extraction only.

##### `run_clustering()`
Run clustering only.

##### `run_analysis()`
Run analysis only.

##### `run_visualization()`
Run visualization only.

**Example**:
```python
# Run individual steps
pipeline = PipelineOrchestrator("configs/example_config.yaml")

pipeline.run_preprocessing()
pipeline.run_feature_extraction()
pipeline.run_clustering()
pipeline.run_analysis()
pipeline.run_visualization()
```

---

## CLI Interface

### Main CLI Entry Point

```bash
c3pro-mil [command] [options]
```

### Available Commands

#### `run-full`
Run complete pipeline.
```bash
c3pro-mil run-full configs/example_config.yaml
```

#### `preprocess`
Run preprocessing only.
```bash
c3pro-mil preprocess configs/example_config.yaml
```

#### `extract-features`
Run feature extraction only.
```bash
c3pro-mil extract-features configs/example_config.yaml --batch-size 256
```

#### `cluster`
Run clustering only.
```bash
c3pro-mil cluster configs/example_config.yaml --method kmeans --k 30
```

#### `analyze`
Run analysis only.
```bash
c3pro-mil analyze configs/example_config.yaml
```

#### `visualize`
Run visualization only.
```bash
c3pro-mil visualize configs/example_config.yaml
```

#### `--version`
Show version information.
```bash
c3pro-mil --version
```

#### `--help`
Show help message.
```bash
c3pro-mil --help
```

---

## Examples

### Complete Pipeline Example

```python
from c3pro_mil.pipeline.orchestrator import PipelineOrchestrator

# Initialize with config
pipeline = PipelineOrchestrator("configs/example_config.yaml")

# Run full pipeline
pipeline.run_full_pipeline()
```

### Custom Clustering Pipeline

```python
from c3pro_mil.pipeline.features import UNI2Extractor
from c3pro_mil.pipeline.clustering import KMeansClustering
from c3pro_mil.pipeline.visualization import HeatmapGenerator

# Extract features
extractor = UNI2Extractor(device="cuda")
features = extractor.extract_from_directory(
    tile_dir="/path/to/tiles",
    output_path="/path/to/features.npz"
)

# Run clustering
clustering = KMeansClustering(n_clusters=30)
results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/clusters"
)

# Generate heatmap
heatmap = HeatmapGenerator()
heatmap.generate(
    slide_path="/path/to/slide.ndpi",
    cluster_file="/path/to/clusters/kmeans_clusters.csv",
    coordinates_file="/path/to/coordinates.csv",
    output_path="/path/to/heatmap.png"
)
```

### Analysis Pipeline

```python
from c3pro_mil.pipeline.analysis import DiagnosticStats, SpatialScoring, SurvivalAnalysis

# Diagnostic statistics
stats = DiagnosticStats(output_dir="/path/to/stats")
stats_results = stats.run(
    cluster_file="/path/to/clusters.csv",
    metadata_file="/path/to/metadata.csv"
)

# Spatial analysis
spatial = SpatialScoring(window_size=500)
spatial_results = spatial.run(
    cluster_file="/path/to/clusters.csv",
    coordinates_file="/path/to/coordinates.csv",
    output_dir="/path/to/spatial"
)

# Survival analysis
survival = SurvivalAnalysis(
    time_column="days_to_death",
    event_column="vital_status"
)
km_results = survival.run_kaplan_meier(
    cluster_file="/path/to/clusters.csv",
    clinical_data="/path/to/clinical.csv"
)
```

---

## Error Handling

All modules include comprehensive error handling:

```python
try:
    pipeline = PipelineOrchestrator("configs/example_config.yaml")
    pipeline.run_full_pipeline()
except FileNotFoundError as e:
    print(f"Configuration file not found: {e}")
except ValueError as e:
    print(f"Invalid configuration: {e}")
except RuntimeError as e:
    print(f"Pipeline execution failed: {e}")
```

---

## Version Information

```python
import c3pro_mil

print(c3pro_mil.__version__)  # "1.0.0"
print(c3pro_mil.get_full_version())  # "1.0.0+dev"
```

---

For more information, see:
- [User Guide](USER_GUIDE.md)
- [Installation Guide](../INSTALL.md)
- [Testing Guide](../tests/TESTING.md)
- [Contributing Guide](../CONTRIBUTING.md)
