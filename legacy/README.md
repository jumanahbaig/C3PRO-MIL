# Legacy Scripts - Original C3PRO-MIL Implementation

This directory contains all **original scripts** from the C3PRO-MIL pipeline before the v1.0.0 refactoring. These files are preserved for:

1. **Backward compatibility** - Original workflows still functional
2. **Reference** - Understanding the original implementation
3. **Comparison** - Validating refactored code against originals
4. **Historical documentation** - Preserving development history

---

## ⚠️ Important Note

**These scripts are maintained for compatibility but are NOT recommended for new projects.**

**Use the new modular package instead:**
```bash
# Modern approach (recommended)
c3pro-mil run-full configs/my_config.yaml

# Or programmatically
from c3pro_mil import PipelineOrchestrator
orchestrator = PipelineOrchestrator(config_path)
orchestrator.run_full_pipeline()
```

---

## Contents

### Pipeline Scripts (Numbered Workflow)

**Feature Extraction:**
- `03_uni2_feature_extraction.py` - UNI2 feature extraction (original)
- `03_uni2_feature_extraction_NEW2.py` - Updated version
- `03_uni2_feature_extraction_OPTIMIZED.py` - Optimized version

**Clustering:**
- `04_05_umap_3d_kmeans30.py` - K-means clustering with UMAP
- `05_UMAPKmeans_LL.py` - Alternative K-means implementation
- `05_clustering_analysis_cherry_picked.py` - Manual cluster selection
- `05_clustering_analysis_phase1.py` - Phase 1 clustering
- `06_KNNLeiden_clustering_global.py` - Global Leiden clustering
- `06_KNNLeiden_clustering_per_slide.py` - Per-slide Leiden clustering
- `07_hdbscan_clustering_gpu.py` - HDBSCAN GPU implementation
- `07_project_tiles_to_global_clusters.py` - Cluster projection

**Analysis:**
- `08_diagnosis_stats.py` - Diagnostic statistics
- `09_generate_spatial_scores.py` - Spatial heterogeneity scoring

**Visualization:**
- `10_create_heatmap.py` - Spatial heatmap generation
- `11_diversified_cluster_sampling.py` - Representative sampling
- `12_extract_top_shap_clusters.py` - SHAP feature importance

### QuPath Integration Scripts

**Project Setup:**
- `00_create_project.groovy` - Create QuPath project
- `00a_import_trident_geojson.groovy` - Import GeoJSON annotations
- `00b_export_annotated_thumbnails_qc.groovy` - QC thumbnail export
- `00c_export_cell_detection_qc_thumbnails.groovy` - Cell detection QC

**Cell Segmentation:**
- `01_he_stardist_cell_segmentation.groovy` - Main segmentation
- `01_he_stardist_cell_segmentation_cpu.groovy` - CPU version
- `01_he_stardist_cell_segmentation_gpu.groovy` - GPU version
- `01_he_stardist_cell_segmentation_shell_compatible.groovy` - Shell version

**Tile Extraction:**
- `02_he_wsubfolder_jpg_cell_tile_224x224_qupath.groovy` - Tile extraction
- `02_he_wsubfolder_jpg_cell_tile_224x224_shell_compatible.groovy` - Shell version

### Pipeline Runner Scripts

**QuPath Pipelines:**
- `run_pipeline_00a_import_trident_geojson.sh` - Import annotations
- `run_pipeline_00b_qc_thumbnail_export.sh` - QC thumbnails
- `run_pipeline_01_unified_qc_export.sh` - Unified QC export
- `run_pipeline_01_unified_stardist.sh` - Unified StarDist
- `run_pipeline_02_batch_tiling.sh` - Batch tile extraction

**Feature Extraction:**
- `run_pipeline_03.sh` - UNI2 feature extraction
- `run_pipeline_03_ENHANCED.sh` - Enhanced version

**Batch Processing:**
- `process_all_projects.sh` - Process multiple projects
- `run_sequential_stardist_all_projects.sh` - Sequential StarDist
- `run_sequential_tiling_all_projects.sh` - Sequential tiling

**Clustering Workflows:**
- `run_cherry_picked_clustering.sh` - Cherry-picked clustering
- `run_hierarchical_pipeline.sh` - Hierarchical clustering

### Utility Scripts

**Configuration:**
- `config.py` - Original configuration (replaced by `src/c3pro_mil/utils/config.py`)

**Testing & Debugging:**
- `quick_test.py` - Quick functionality tests
- `test_gpu_config.py` - GPU configuration testing
- `test_gpu_performance_cherry_picked.py` - GPU performance tests
- `test_hierarchical_pipeline.py` - Hierarchical pipeline tests
- `test_model_saving.py` - Model saving tests
- `test_real_structure.py` - Structure validation
- `debug_batch8.py` - Batch 8 debugging
- `debug_model_saving.py` - Model saving debugging
- `check_data_phase1.py` - Phase 1 data validation

**Analysis Tools:**
- `cluster_diagnostic_analysis.py` - Cluster diagnostics
- `survival_clustering_analysis_simplified.py` - Survival analysis
- `interactive_survival_umap_analysis.py` - Interactive survival
- `visualize_features.py` - Feature visualization
- `sample_cluster_tiles.py` - Sample cluster tiles
- `optimize_seeding.py` - Optimization tools

**Data Management:**
- `upload_contours_to_drive.py` - Upload to Google Drive
- `upload_qc_thumbnails_to_drive.py` - Upload QC thumbnails
- `generate_drive_token.py` - Google Drive authentication
- `run_trident_segmentation.py` - Trident segmentation
- `run_with_logging.py` - Execution with logging

**Installation & Setup:**
- `install_gpu_acceleration.sh` - GPU setup (conda)
- `install_gpu_acceleration_pip.sh` - GPU setup (pip)
- `install_hierarchical_pipeline.sh` - Hierarchical pipeline setup
- `setup_gpu_acceleration.sh` - GPU configuration
- `cleanup_stardist_markers.sh` - Clean up StarDist outputs

**Deployment:**
- `upload_to_lambda.sh` - AWS Lambda upload
- `upload_to_lambda_custom.sh` - Custom Lambda upload
- `lambda_setup.sh` - Lambda setup

**Grid Search:**
- `grid_search_clustering.sh` - Hyperparameter search
- `example_generate_cluster_showcases.sh` - Generate showcases

**Validation:**
- `validate_unified_pipeline.sh` - Pipeline validation

### Configuration Files

**Text Notes:**
- `04_05_umap_3d_kmeans30_NEW.txt` - K-means notes
- `04_05_umap_3d_kmeans30_NEW_low_memory.txt` - Low memory version
- `04_05_umap_3d_kmeans30_NEW_plotly.txt` - Plotly visualization

**Requirements (Historical):**
- Various `requirements_*.txt` files preserved in root directory

---

## Migration Guide

### From Legacy to Modern

**Before (Legacy):**
```bash
# Manual step-by-step execution
python 03_uni2_feature_extraction.py
python 04_05_umap_3d_kmeans30.py
python 08_diagnosis_stats.py
```

**After (Modern):**
```bash
# Single command execution
c3pro-mil run-full configs/my_config.yaml

# Or stage-by-stage
c3pro-mil run-stage feature_extraction configs/my_config.yaml
c3pro-mil run-stage clustering configs/my_config.yaml
c3pro-mil run-stage analysis configs/my_config.yaml
```

### Equivalence Table

| Legacy Script | Modern Module | CLI Command |
|---------------|---------------|-------------|
| `03_uni2_feature_extraction.py` | `c3pro_mil.pipeline.features.UNI2Extractor` | `c3pro-mil run-stage feature_extraction` |
| `06_KNNLeiden_clustering_global.py` | `c3pro_mil.pipeline.clustering.KNNLeidenClustering` | `c3pro-mil run-stage clustering` |
| `08_diagnosis_stats.py` | `c3pro_mil.pipeline.analysis.DiagnosticAnalysis` | `c3pro-mil run-stage analysis` |
| `10_create_heatmap.py` | `c3pro_mil.pipeline.visualization.HeatmapGenerator` | `c3pro-mil run-stage visualization` |

---

## Using Legacy Scripts

If you need to use the original scripts:

```bash
# Change to legacy directory
cd legacy/

# Run original script
python 03_uni2_feature_extraction.py

# Or use original shell script
./run_pipeline_03.sh
```

**Note:** You may need to update paths in legacy scripts to account for the new directory structure.

---

## Why Keep Legacy Scripts?

1. **Validation** - Compare outputs between original and refactored code
2. **Debugging** - Reference original implementation for issues
3. **Research** - Understand original methodology and decisions
4. **Reproducibility** - Recreate exact results from original publications
5. **Transition** - Gradual migration for existing workflows

---

## Deprecated Status

**These scripts are considered DEPRECATED** as of C3PRO-MIL v1.0.0.

- ⚠️ **Not maintained** - Bug fixes go to modern codebase only
- ⚠️ **No new features** - Enhancements only in modular package
- ⚠️ **May become incompatible** - Future dependency updates may break legacy code
- ✅ **Still functional** - Should work as-is for existing projects

---

## Questions?

**For new projects:** Use the modern package (`c3pro-mil`)  
**For existing projects:** Consider migrating to modern package  
**For comparison:** Use legacy scripts as reference

See main [README.md](../README.md) for full documentation of the modern package.

---

## Archive Date

**Created:** January 30, 2026 (C3PRO-MIL v1.0.0)  
**Status:** Preserved for backward compatibility  
**Recommendation:** Migrate to modern package when possible
