# Changelog

All notable changes to C3PRO-MIL will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-01-30

### 🎉 First Production Release

Complete refactoring of C3PRO-MIL from a collection of scripts to a production-ready, installable Python package. This release represents 15 phases of systematic development to create a robust, well-documented computational pathology pipeline.

---

### Added

#### Package Infrastructure
- **Modular Python package structure** (`src/c3pro_mil/`)
  - Proper namespace organization
  - Clean separation of concerns
  - pip installable with `pip install -e .`
- **Command-line interface (CLI)** with `c3pro-mil` entry point
  - `c3pro-mil run-full`: Run complete pipeline
  - `c3pro-mil run-stage`: Run individual pipeline stages
  - `c3pro-mil --version`, `c3pro-mil --help`
- **setup.py** with dependency groups:
  - `core`: Basic functionality
  - `features`: UNI2 feature extraction
  - `clustering`: Leiden, K-means, HDBSCAN
  - `analysis`: Diagnostics, spatial, survival
  - `visualization`: Heatmaps, UMAP, SHAP
  - `gpu`: RAPIDS cuML acceleration
  - `dev`: Development and testing tools
  - `all`: Complete installation

#### Core Utilities (Phase 3)
- **Config (`c3pro_mil.config`)**
  - YAML configuration loading and validation
  - Schema support with comprehensive defaults
  - Environment variable expansion
  - Path resolution and validation
- **GPU Manager (`c3pro_mil.gpu_manager`)**
  - Automatic device selection (CUDA/CPU)
  - Memory optimization
  - Multi-GPU support with device allocation
- **Logger (`c3pro_mil.logger`)**
  - Structured logging with levels
  - File and console output
  - Timestamp and context tracking

#### Pipeline Modules

**QuPath Integration (Phase 4)**
- `QuPathRunner`: Execute Groovy scripts in QuPath
- 11 refactored Groovy scripts:
  - Project creation and management
  - GeoJSON import for annotations
  - Thumbnail export for QC
  - StarDist cell segmentation (CPU/GPU/shell)
  - Cell tile extraction (224×224 patches)
- Unified pipeline scripts with proper error handling

**Feature Extraction (Phase 5)**
- `UNI2Extractor`: Foundation model feature extraction
  - Hugging Face UNI v2 integration
  - Batch processing with GPU acceleration
  - Automatic normalization and preprocessing
  - NPZ output with metadata CSV
  - Memory-efficient data loading

**Clustering (Phase 6, 10)**
- `KNNLeidenClustering`: Graph-based clustering
  - k-NN graph construction
  - Leiden algorithm with modularity optimization
  - Hierarchical community detection
  - Per-slide and global clustering modes
- `KMeansClustering`: Centroid-based clustering
  - Elbow method for k selection
  - GPU acceleration support
  - Silhouette score validation
- `HDBSCANClustering`: Density-based clustering
  - Hierarchical DBSCAN with GPU
  - Automatic cluster count selection
  - Noise point handling
- `CherryPickedClustering`: Manual cluster selection
  - Interactive cluster merging
  - Domain knowledge integration

**Analysis Modules (Phase 7)**
- `DiagnosticAnalysis`: Cluster-diagnosis associations
  - Chi-square statistical testing
  - Effect size calculation (Cramér's V)
  - Per-cluster diagnosis distributions
  - CSV reports and visualizations
- `SpatialScoring`: Spatial heterogeneity metrics
  - Cluster diversity within slides
  - Shannon entropy calculation
  - Spatial distribution analysis
- `SurvivalAnalysis`: Clinical outcome analysis
  - Kaplan-Meier survival curves
  - Log-rank statistical tests
  - Cox proportional hazards models
  - Hazard ratio calculation

**Visualization Modules (Phase 8)**
- `HeatmapGenerator`: Spatial cluster visualization
  - Overlay clusters on WSI thumbnails
  - Color-coded cluster maps
  - Coordinate transformation
  - Multi-slide batch generation
- `ClusterSampler`: Representative cell selection
  - Diversified sampling algorithms
  - Per-cluster top N selection
  - Balanced representation
- `SHAPAnalysis`: Feature importance
  - SHAP value calculation
  - Global and local explanations
  - Feature ranking
  - XGBoost integration

**Orchestration (Phase 9)**
- `PipelineOrchestrator`: End-to-end workflow
  - Sequential stage execution
  - State management between stages
  - Error recovery and checkpointing
  - Comprehensive logging
  - Status reporting

#### Deployment Automation (Phase 14)
- **install.sh**: Interactive installer
  - OS detection (Linux/macOS/Windows)
  - Python 3.8+ version checking
  - Installation type selection
  - GPU/CUDA detection
  - Verification and validation
- **setup_environment.sh**: Environment configuration
  - Shell detection and RC file updates
  - Environment variables setup
  - Virtual environment creation
  - GPU configuration
- **check_dependencies.py**: Dependency checker
  - 40+ package verification
  - Version reporting
  - CUDA availability checking
  - Installation recommendations
- **quick_start.sh**: Demo pipeline
  - Synthetic data generation
  - Complete workflow example
  - Results visualization
- **batch_process.sh**: Batch processing
  - Multi-project automation
  - Parallel execution support
  - Per-project logging
  - Summary reports

#### Testing Infrastructure (Phase 11)
- **Integration tests** (`tests/integration/`)
  - 21 comprehensive tests
  - Config loading validation
  - QuPath runner tests
  - Feature extraction tests
  - All clustering algorithm tests
  - Analysis module tests
  - Visualization tests
  - Orchestrator tests
  - CLI tests
- **Smoke tests** (`scripts/smoke_test.sh`)
  - Installation validation
  - Import checking
  - CLI verification
  - Dependency validation
  - Project structure validation

#### Documentation (Phase 13)
- **README.md** (450 lines)
  - Project overview with badges
  - Multiple installation methods
  - Quick start guide
  - Workflow diagrams
  - Citation information
- **INSTALL.md** (600 lines)
  - Detailed installation guide
  - Platform-specific instructions
  - QuPath setup
  - GPU acceleration setup
  - Troubleshooting
- **docs/USER_GUIDE.md** (1,200 lines)
  - Step-by-step tutorials
  - Configuration reference
  - Pipeline workflow explanations
  - Module-specific guides
  - Use case examples
  - Performance optimization
  - Best practices
- **docs/API_REFERENCE.md** (2,000+ lines)
  - Complete API documentation
  - All modules and classes
  - Method signatures
  - Usage examples
  - Return types
- **CONTRIBUTING.md** (800 lines)
  - Development setup
  - Code style guidelines
  - Testing procedures
  - Documentation standards
  - Submission process
- **scripts/README.md**
  - Deployment script documentation
  - Usage examples
  - Troubleshooting

#### Configuration
- Example configs in `configs/`
- Comprehensive schema with defaults
- Device selection (CPU/GPU)
- Logging configuration
- Pipeline stage controls

---

### Changed

#### Architecture
- Reorganized from flat script directory to modular package
- Separated concerns into distinct modules
- Standardized interfaces across components
- Unified configuration system
- Centralized logging

#### Dependencies
- Organized into feature-specific groups
- Optional dependencies for GPU, visualization, dev tools
- Updated to compatible versions
- Added development dependencies (pytest, black, mypy)

#### File Organization
```
Before:                          After:
├── *.py (30+ scripts)          ├── src/c3pro_mil/     # Package
├── *.groovy (11 scripts)       │   ├── __init__.py
├── *.sh (10+ scripts)          │   ├── config.py
├── *.txt (requirements)        │   ├── logger.py
└── README.md                   │   ├── gpu_manager.py
                                │   ├── qupath/
                                │   ├── feature_extraction/
                                │   ├── clustering/
                                │   ├── analysis/
                                │   └── visualization/
                                ├── tests/              # Testing
                                ├── configs/            # Configs
                                ├── scripts/            # Automation
                                ├── groovy_scripts/     # QuPath
                                ├── docs/               # Docs
                                ├── setup.py            # Package
                                ├── pyproject.toml
                                └── README.md
```

#### Workflow
- From manual script execution to CLI commands
- From scattered configs to unified YAML
- From ad-hoc logging to structured logging
- From manual dependency management to pip install

---

### Fixed

- **Error handling**: Comprehensive try-catch blocks throughout
- **Path handling**: Absolute paths, proper resolution
- **Resource management**: Context managers for file operations
- **Memory leaks**: Proper cleanup in GPU operations
- **Type safety**: Type hints and validation
- **Logging**: Consistent, structured, configurable

---

### Deprecated

- None (all original scripts preserved for backward compatibility)

---

### Removed

- None (backward compatibility maintained)

---

### Security

- No hardcoded credentials
- Safe file path handling
- Input validation throughout
- Secure temporary file usage

---

## Backward Compatibility

✅ **100% Backward Compatible**

All original scripts preserved in repository root:
- Original Python scripts (30+)
- Original Groovy scripts (11)
- Original shell scripts (10+)
- Original requirements files

Users can continue using the original workflow while migrating to the new package structure.

---

## Migration Guide

### From Original Scripts

**Before:**
```bash
# Manual execution
python 03_uni2_feature_extraction.py
python 04_05_umap_3d_kmeans30.py
python 08_diagnosis_stats.py
```

**After:**
```bash
# CLI execution
c3pro-mil run-full configs/my_config.yaml

# Or stage-by-stage
c3pro-mil run-stage feature_extraction configs/my_config.yaml
c3pro-mil run-stage clustering configs/my_config.yaml
c3pro-mil run-stage analysis configs/my_config.yaml
```

### Configuration

**Before:** Hardcoded paths in scripts

**After:** YAML configuration
```yaml
project:
  name: "my_project"
  root_dir: "/path/to/project"

pipeline:
  device: "cuda"
  
feature_extraction:
  model: "MahmoodLab/UNI"
  batch_size: 32

clustering:
  method: "leiden"
  n_neighbors: 15
```

---

## Installation

### Quick Install
```bash
pip install -e .
```

### With All Features
```bash
pip install -e .[all]
```

### Development Install
```bash
pip install -e .[dev]
```

### Using Deployment Scripts
```bash
./scripts/install.sh
./scripts/setup_environment.sh
./scripts/quick_start.sh
```

---

## Performance Improvements

- **GPU acceleration**: RAPIDS cuML for clustering (up to 50× faster)
- **Batch processing**: Efficient data loading and processing
- **Memory optimization**: Streaming and chunking for large datasets
- **Parallel processing**: Multi-core CPU utilization
- **Caching**: Intermediate results saved for resume capability

---

## Statistics

- **Total commits**: 17 (on refactor/modular-structure branch)
- **Lines of code added**: ~18,000
- **Documentation**: ~5,000 lines
- **Tests**: 21 integration tests
- **Dependencies managed**: 40+ packages
- **Deployment scripts**: 6 automation tools
- **Development time**: 15 phases
- **Backward compatibility**: 100%

---

## Contributors

- GitHub Copilot (AI-assisted development)
- Original C3PRO-MIL pipeline authors

---

## Coming in v1.1.0

Planned features for future releases:
- PyPI distribution
- Docker containerization
- Cloud deployment support
- Additional clustering algorithms
- Enhanced visualization options
- WebUI for interactive analysis

---

## Links

- **Repository**: https://github.com/yourusername/C3PRO-MIL
- **Documentation**: See docs/ directory
- **Issues**: https://github.com/yourusername/C3PRO-MIL/issues
- **Releases**: https://github.com/yourusername/C3PRO-MIL/releases

---

[1.0.0]: https://github.com/yourusername/C3PRO-MIL/releases/tag/v1.0.0
