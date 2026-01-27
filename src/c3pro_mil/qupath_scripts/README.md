# QuPath Groovy Scripts

This directory contains QuPath Groovy scripts for microscopy image analysis.

## Scripts Overview

### Project Setup (00*)

#### `00_create_project.groovy`
Creates a new QuPath project from a directory of images.

- **Usage**: `QuPath script 00_create_project.groovy --args /path/to/images`
- **Output**: Creates `QuPathProject/project.qpproj` in the specified directory
- **Requirements**: QuPath 0.5.0+
- **Python wrapper**: `runner.create_project(image_dir)`

#### `00a_import_trident_geojson.groovy`
Imports Trident GeoJSON annotations into QuPath project.

- **Usage**: `QuPath script 00a_import_trident_geojson.groovy --project project.qpproj`
- **Output**: Annotations imported into project
- **Requirements**: GeoJSON files in expected location
- **Python wrapper**: `runner.import_geojson(project_path)`

#### `00b_export_annotated_thumbnails_qc.groovy`
Exports thumbnails with annotations for quality control.

- **Usage**: `QuPath script 00b_export_annotated_thumbnails_qc.groovy --project project.qpproj`
- **Output**: Thumbnail images with overlaid annotations
- **Purpose**: Visual QC of annotation quality
- **Python wrapper**: `runner.export_qc_thumbnails(project_path, annotated=True)`

#### `00c_export_cell_detection_qc_thumbnails.groovy`
Exports thumbnails with cell detections for quality control.

- **Usage**: `QuPath script 00c_export_cell_detection_qc_thumbnails.groovy --project project.qpproj`
- **Output**: Thumbnail images with detected cells
- **Purpose**: Visual QC of cell detection quality
- **Python wrapper**: `runner.export_qc_thumbnails(project_path, annotated=False)`

### Cell Detection (01*)

#### `01_he_stardist_cell_segmentation.groovy`
Standard StarDist cell detection (interactive mode).

- **Usage**: Run from within QuPath GUI
- **Purpose**: Interactive cell detection with StarDist
- **Requirements**: StarDist extension installed

#### `01_he_stardist_cell_segmentation_cpu.groovy`
CPU-based StarDist cell detection.

- **Usage**: `QuPath script 01_he_stardist_cell_segmentation_cpu.groovy --project project.qpproj --args model.pb`
- **Requirements**: QuPath 0.6.0, StarDist 0.6.0-rc1
- **Performance**: Slower but compatible with all systems
- **Python wrapper**: `runner.detect_cells(project_path, model_path, use_gpu=False)`

#### `01_he_stardist_cell_segmentation_gpu.groovy`
GPU-accelerated StarDist cell detection.

- **Usage**: `QuPath script 01_he_stardist_cell_segmentation_gpu.groovy --project project.qpproj --args model.pb`
- **Requirements**: QuPath 0.5.1, StarDist 0.5.0, CUDA support
- **Performance**: ~10-20x faster than CPU
- **Python wrapper**: `runner.detect_cells(project_path, model_path, use_gpu=True)`

#### `01_he_stardist_cell_segmentation_shell_compatible.groovy`
Shell-compatible version of cell detection.

- **Usage**: Compatible with batch processing scripts
- **Purpose**: Designed for automated pipeline execution
- **Python wrapper**: `runner.detect_cells(project_path, model_path, shell_compatible=True)`

### Tile Export (02*)

#### `02_he_wsubfolder_jpg_cell_tile_224x224_qupath.groovy`
Exports 224×224px JPEG tiles centered on detected cells.

- **Usage**: `QuPath script 02_he_wsubfolder_jpg_cell_tile_224x224_qupath.groovy --project project.qpproj --args output_dir 224`
- **Output**: JPEGs organized in subfolders by slide
- **Purpose**: Create tiles for feature extraction
- **Python wrapper**: `runner.export_tiles(project_path, output_dir)`

#### `02_he_wsubfolder_jpg_cell_tile_224x224_shell_compatible.groovy`
Shell-compatible version of tile export.

- **Usage**: Same as above, optimized for batch processing
- **Python wrapper**: `runner.export_tiles(project_path, output_dir, shell_compatible=True)`

### Testing

#### `test_extensions.groovy`
Tests QuPath extension installation and configuration.

- **Usage**: `QuPath script test_extensions.groovy`
- **Purpose**: Verify StarDist and other extensions are properly installed
- **Output**: Extension status report

## QuPath Versions

### QuPath 0.5.1 (GPU)
- **Purpose**: GPU-accelerated processing
- **Extensions**: qupath-extension-stardist-0.5.0.jar
- **CUDA**: Required for GPU support
- **Performance**: Best for large datasets
- **Limitation**: Older version, some features missing

### QuPath 0.6.0 (CPU)
- **Purpose**: Modern version with latest features
- **Extensions**: qupath-extension-stardist-0.6.0-rc1.jar
- **CUDA**: Not required
- **Performance**: Slower but more compatible
- **Benefit**: Latest QuPath features and bug fixes

## Python Usage

### Basic Usage

```python
from c3pro_mil.pipeline.preprocessing import QuPathRunner

# Initialize runner
runner = QuPathRunner()

# Create project
project_path = runner.create_project(
    image_dir=Path('/data/images')
)

# Detect cells (GPU)
runner.detect_cells(
    project_path=project_path,
    model_path=Path('models/he_heavy_augment.pb'),
    use_gpu=True
)

# Export tiles
runner.export_tiles(
    project_path=project_path,
    output_dir=Path('/data/tiles')
)
```

### Custom QuPath Path

```python
# Specify QuPath executable
runner = QuPathRunner(
    qupath_path=Path('/opt/QuPath-0.5.1/bin/QuPath')
)
```

### Dry Run (No Execution)

```python
# Test commands without executing
runner.detect_cells(
    project_path=project_path,
    model_path=model_path,
    dry_run=True  # Prints command only
)
```

### List Available Scripts

```python
# See all available scripts
scripts = runner.list_scripts()
print(scripts)
# ['00_create_project.groovy', '00a_import_trident_geojson.groovy', ...]
```

## Pipeline Integration

These scripts are executed by the preprocessing pipeline:

1. **Project Creation** → `00_create_project.groovy`
2. **Annotation Import** → `00a_import_trident_geojson.groovy` (optional)
3. **Cell Detection** → `01_he_stardist_cell_segmentation_*.groovy`
4. **QC Export** → `00b_export_annotated_thumbnails_qc.groovy`
5. **Tile Export** → `02_he_wsubfolder_jpg_cell_tile_224x224_*.groovy`

## Requirements

### System
- QuPath 0.5.1 (GPU) or 0.6.0 (CPU)
- Java 11+ (bundled with QuPath)
- CUDA 11.x (for GPU version)

### Extensions
- qupath-extension-stardist-0.5.0.jar (for QuPath 0.5.1)
- qupath-extension-stardist-0.6.0-rc1.jar (for QuPath 0.6.0)

### Models
- StarDist H&E model: `models/he_heavy_augment.pb`

## Troubleshooting

### QuPath Not Found
```bash
# Set environment variable
export QUPATH_PATH=/path/to/QuPath/bin/QuPath

# Or specify in Python
runner = QuPathRunner(qupath_path=Path('/path/to/QuPath/bin/QuPath'))
```

### GPU Not Available
```python
# Fall back to CPU version
runner.detect_cells(
    project_path=project_path,
    model_path=model_path,
    use_gpu=False  # Use CPU instead
)
```

### Extension Not Found
1. Download StarDist extension from QuPath forum
2. Copy to `QuPath/extensions/` directory
3. Restart QuPath
4. Verify with `test_extensions.groovy`

## References

- [QuPath Documentation](https://qupath.readthedocs.io/)
- [StarDist Extension](https://github.com/qupath/qupath-extension-stardist)
- [QuPath Forum](https://forum.image.sc/tag/qupath)

## License

Scripts adapted from QuPath community examples.
See individual script headers for original authors.
