# C3PRO-MIL: Computational Pathology Pipeline for Multiple Instance Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A comprehensive, modular computational pipeline for analyzing pancreatic cancer (PDAC) whole slide images using multiple instance learning and deep learning-based feature extraction.

## 🌟 Overview

C3PRO-MIL transforms whole slide histopathology images into actionable biological insights through:

1. **Preprocessing**: Tissue segmentation (TRIDENT) and cell detection (StarDist via QuPath)
2. **Feature Extraction**: UNI2 Vision Transformer (1536-dim embeddings)
3. **Clustering**: Multiple algorithms (KNN-Leiden, K-means+UMAP, HDBSCAN, Cherry-picked analysis)
4. **Analysis**: Diagnostic statistics, survival analysis, spatial scoring
5. **Visualization**: Spatial heatmaps, cluster sampling, SHAP analysis

## 📦 Installation

### Quick Start

```bash
# Clone repository
git clone https://github.com/your-repo/C3PRO-MIL.git
cd C3PRO-MIL

# Install package
pip install -e .

# Or install with all features
pip install -e .[all]
```

### Installation Options

**Minimal (Core only)**
```bash
pip install -e .
```

**Feature-specific**
```bash
# Feature extraction only
pip install -e .[features]

# Clustering only
pip install -e .[clustering]

# Analysis only
pip install -e .[analysis]

# Multiple features
pip install -e .[features,clustering,analysis]
```

**Complete installation**
```bash
pip install -e .[all]
# or
pip install -r requirements_full.txt
```

**Development**
```bash
pip install -e .[dev]
# or
pip install -r requirements_dev.txt
```

For detailed installation instructions, GPU setup, and troubleshooting, see [INSTALL.md](INSTALL.md).

## 🚀 Quick Start

### Using the Python API

```python
from c3pro_mil.pipeline.orchestrator import PipelineOrchestrator

# Initialize pipeline
pipeline = PipelineOrchestrator(config_path="configs/example_config.yaml")

# Run complete pipeline
pipeline.run_full_pipeline()

# Or run individual steps
pipeline.run_preprocessing()
pipeline.run_feature_extraction()
pipeline.run_clustering()
pipeline.run_analysis()
pipeline.run_visualization()
```

### Using the CLI

```bash
# Full pipeline
c3pro-mil run-full configs/example_config.yaml

# Individual steps
c3pro-mil preprocess configs/example_config.yaml
c3pro-mil extract-features configs/example_config.yaml
c3pro-mil cluster configs/example_config.yaml
c3pro-mil analyze configs/example_config.yaml
c3pro-mil visualize configs/example_config.yaml

# Check version
c3pro-mil --version
```

### Using Legacy Scripts (Backward Compatible)

```bash
# Original scripts still work
python 01_he_stardist_cell_segmentation.groovy
python 03_uni2_feature_extraction.py
python 06_KNNLeiden_clustering_global.py
```

## 📚 Documentation

- **[Installation Guide](INSTALL.md)**: Complete installation instructions
- **[User Guide](docs/USER_GUIDE.md)**: Step-by-step pipeline walkthrough
- **[API Reference](docs/API_REFERENCE.md)**: Detailed module documentation
- **[Testing Guide](tests/TESTING.md)**: Running tests and validation
- **[Contributing Guide](CONTRIBUTING.md)**: Development guidelines

## 🏗️ Package Structure

```
C3PRO-MIL/
├── src/c3pro_mil/
│   ├── utils/                  # Core utilities
│   │   ├── config_loader.py    # Configuration management
│   │   ├── gpu_manager.py      # GPU detection and cleanup
│   │   └── logger.py           # Centralized logging
│   │
│   ├── pipeline/
│   │   ├── preprocessing/      # QuPath integration
│   │   │   ├── qupath_runner.py
│   │   │   └── groovy/         # Groovy scripts (11 scripts)
│   │   │
│   │   ├── features/           # Feature extraction
│   │   │   └── uni2_extractor.py   # UNI2 ViT embeddings
│   │   │
│   │   ├── clustering/         # Clustering algorithms
│   │   │   ├── knn_leiden.py       # KNN-Leiden (per-slide + global)
│   │   │   ├── kmeans.py           # K-means with UMAP
│   │   │   ├── hdbscan.py          # GPU-accelerated HDBSCAN
│   │   │   └── cherry_picked.py    # Curated slide analysis
│   │   │
│   │   ├── analysis/           # Statistical analysis
│   │   │   ├── diagnostic_stats.py     # Diagnosis-cluster associations
│   │   │   ├── spatial_scoring.py      # Spatial enrichment scores
│   │   │   └── survival_analysis.py    # Kaplan-Meier, Cox regression
│   │   │
│   │   ├── visualization/      # Visualization modules
│   │   │   ├── heatmap_generator.py    # Spatial heatmaps
│   │   │   ├── cluster_sampler.py      # Representative sampling
│   │   │   └── shap_extractor.py       # SHAP cluster analysis
│   │   │
│   │   └── orchestrator.py     # Pipeline orchestrator
│   │
│   ├── __version__.py          # Version metadata
│   └── __init__.py             # Package initialization
│
├── configs/                    # Configuration files
│   └── example_config.yaml     # Example configuration
│
├── tests/                      # Test suite
│   ├── unit/                   # Unit tests (TODO)
│   ├── integration/            # Integration tests (21 tests)
│   └── TESTING.md              # Testing documentation
│
├── main.py                     # CLI entry point
├── run_tests.py                # Test runner
├── setup.py                    # Package setup
├── pyproject.toml              # Modern Python packaging
├── requirements*.txt           # Dependency management
└── README.md                   # This file
```

## 🔧 Configuration

Create a configuration file (see [configs/example_config.yaml](configs/example_config.yaml)):

```yaml
project:
  name: "PDAC100"
  root_dir: "/path/to/project"
  qupath_project: "/path/to/QuPathProject"

preprocessing:
  enabled: true
  qupath_version: "0.5.1"
  cell_detection: "stardist"
  tile_size: 224

features:
  enabled: true
  model: "uni2"
  batch_size: 128
  device: "cuda"

clustering:
  enabled: true
  method: "knn_leiden"  # or "kmeans", "hdbscan", "cherry_picked"
  k: 30
  resolution: 1.0

analysis:
  enabled: true
  diagnostic_stats: true
  spatial_scoring: true
  survival_analysis: true

visualization:
  enabled: true
  generate_heatmaps: true
  cluster_sampling: 5
  shap_analysis: true
```

## 🧪 Pipeline Workflow

### 1. Preprocessing (QuPath Integration)

```python
from c3pro_mil.pipeline.preprocessing import QuPathRunner

runner = QuPathRunner(
    qupath_path="/path/to/QuPath",
    project_path="/path/to/project.qpproj"
)

# Run cell detection
runner.run_script("stardist_cell_detection.groovy")

# Generate tiles
runner.run_script("export_cell_tiles.groovy")
```

**Outputs**:
- Cell detection annotations (GeoJSON)
- 224x224 cell tiles (JPG)

### 2. Feature Extraction (UNI2)

```python
from c3pro_mil.pipeline.features import UNI2Extractor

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
```

**Outputs**:
- Feature embeddings (1536-dim, NPZ format)
- Metadata (CSV with tile paths, coordinates)

### 3. Clustering

```python
from c3pro_mil.pipeline.clustering import KNNLeidenClustering

clustering = KNNLeidenClustering(
    k_neighbors=30,
    resolution=1.0
)

# Run clustering
results = clustering.fit_predict(
    features="/path/to/features.npz",
    output_dir="/path/to/clusters"
)
```

**Outputs**:
- Cluster assignments (CSV)
- UMAP embeddings (CSV)
- Visualization plots (PNG)

### 4. Analysis

```python
from c3pro_mil.pipeline.analysis import DiagnosticStats, SpatialScoring

# Diagnostic statistics
stats = DiagnosticStats()
stats.run(
    cluster_file="/path/to/clusters.csv",
    metadata_file="/path/to/metadata.csv"
)

# Spatial scoring
spatial = SpatialScoring()
spatial.run(
    cluster_file="/path/to/clusters.csv",
    coordinates_file="/path/to/coordinates.csv"
)
```

**Outputs**:
- Statistical test results (CSV)
- Enrichment scores (CSV)
- Visualization plots (PNG)

### 5. Visualization

```python
from c3pro_mil.pipeline.visualization import HeatmapGenerator

heatmap = HeatmapGenerator()
heatmap.generate(
    slide_path="/path/to/slide.ndpi",
    cluster_file="/path/to/clusters.csv",
    coordinates_file="/path/to/coordinates.csv",
    output_path="/path/to/heatmap.png"
)
```

**Outputs**:
- Spatial heatmaps (PNG/SVG)
- Representative tile samples (PNG)
- SHAP analysis plots (PNG)

## 🎯 Key Features

### Modular Design
- Independent, reusable components
- Mix-and-match clustering algorithms
- Extensible architecture

### Multiple Clustering Algorithms
- **KNN-Leiden**: Graph-based community detection (per-slide + global)
- **K-means + UMAP**: Dimensionality reduction + K-means
- **HDBSCAN**: Hierarchical density-based clustering with GPU support
- **Cherry-picked**: Curated slide analysis

### Graceful Dependency Handling
- Optional dependencies detected automatically
- Clear warnings for missing packages
- Core functionality always available

### Backward Compatibility
- All original scripts preserved
- Legacy workflows continue working
- Gradual migration path

### Comprehensive Testing
- 21 integration tests
- Unit test framework ready
- Continuous validation

## 📊 Example Results

**Clustering Performance**:
- 100 slides × 100K cells/slide = 10M cells
- Feature extraction: ~2 hours (GPU)
- KNN-Leiden clustering: ~30 minutes
- Total pipeline: ~3-4 hours

**Output Statistics**:
- 30-50 cell clusters identified
- 1536-dimensional feature space
- Spatial enrichment scores per cluster
- Diagnostic associations (p-values)

## 🔬 Citation

If you use C3PRO-MIL in your research, please cite:

```bibtex
@software{c3pro_mil_2024,
  title = {C3PRO-MIL: Computational Pathology Pipeline for Multiple Instance Learning},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/your-repo/C3PRO-MIL}
}
```

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

**Development Setup**:
```bash
# Clone repository
git clone https://github.com/your-repo/C3PRO-MIL.git
cd C3PRO-MIL

# Install development dependencies
pip install -e .[dev]

# Run tests
python run_tests.py

# Format code
black src/ tests/
isort src/ tests/

# Type checking
mypy src/
```

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **QuPath**: For whole slide image analysis framework
- **StarDist**: For cell detection models
- **UNI2**: For pre-trained vision transformer models
- **Leiden**: For graph-based clustering algorithm
- **RAPIDS cuML**: For GPU-accelerated machine learning

## 💬 Support

- **Issues**: [GitHub Issues](https://github.com/your-repo/C3PRO-MIL/issues)
- **Documentation**: [User Guide](docs/USER_GUIDE.md)
- **Email**: support@example.com

## 🗺️ Roadmap

- [ ] Additional clustering algorithms (Louvain, hierarchical)
- [ ] Multi-modal feature extraction (IF, IHC)
- [ ] Interactive visualization dashboard
- [ ] Cloud deployment support (AWS, GCP)
- [ ] Docker containers for reproducibility
- [ ] PyPI package distribution

---

**Version**: 1.0.0  
**Last Updated**: January 2026  
**Status**: Production Ready
