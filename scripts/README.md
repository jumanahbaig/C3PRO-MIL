# C3PRO-MIL Deployment Scripts

Automation scripts for installation, setup, and pipeline execution.

## Available Scripts

### 1. install.sh

Automated installation script with dependency checking.

**Usage:**
```bash
./scripts/install.sh
```

**Features:**
- Checks Python, pip, git installation
- Detects GPU/CUDA availability
- Interactive installation type selection:
  1. Minimal (core only)
  2. Complete (all features)
  3. Development (all + dev tools)
  4. Custom (choose features)
- GPU acceleration setup guidance
- Verification of installation
- QuPath setup instructions
- Example configuration creation

**Requirements:**
- Python 3.8+
- pip
- git (optional)

---

### 2. setup_environment.sh

Environment configuration and setup script.

**Usage:**
```bash
./scripts/setup_environment.sh
```

**Features:**
- Detects shell (bash/zsh)
- Sets up environment variables
- Creates Python virtual environment or conda environment
- Sets up directory structure
- Configures GPU settings
- Creates logging configuration

**Setup Options:**
1. Complete setup (all options)
2. Environment variables only
3. Virtual environment only
4. Directories only
5. Custom

**Environment Variables Set:**
- `C3PRO_ROOT`: Project root directory
- `PYTHONPATH`: Python module search path
- `CUDA_VISIBLE_DEVICES`: GPU selection
- `QUPATH_PATH`: QuPath installation path
- `C3PRO_LOG_LEVEL`: Logging level

---

### 3. check_dependencies.py

Comprehensive dependency checker.

**Usage:**
```bash
python3 scripts/check_dependencies.py
```

**Features:**
- Checks C3PRO-MIL installation
- Verifies all dependency categories:
  - Core dependencies (numpy, pandas, etc.)
  - Feature extraction (torch, timm, etc.)
  - Clustering (scanpy, igraph, etc.)
  - Analysis (xgboost, shap, etc.)
  - Visualization (openslide, opencv)
  - GPU acceleration (cuML, cupy)
  - Development tools (pytest, black, etc.)
- Reports versions for installed packages
- Shows CUDA availability
- Provides installation commands for missing packages
- Prints summary with coverage percentage

**Exit Codes:**
- 0: All required dependencies installed
- 1: Missing required dependencies or C3PRO-MIL not installed

---

### 4. quick_start.sh

Quick start script for running example pipeline.

**Usage:**
```bash
./scripts/quick_start.sh
```

**Features:**
- Checks C3PRO-MIL installation
- Creates example project structure
- Generates synthetic feature data (1000 cells × 1536 dims)
- Creates example configuration file
- Runs K-means clustering on synthetic data
- Shows results and output files
- Optional cleanup

**What it does:**
1. Creates `example_project/` with proper structure
2. Generates synthetic UNI2-like features
3. Runs clustering pipeline
4. Creates visualizations
5. Displays results

**Perfect for:**
- Testing installation
- Learning the pipeline workflow
- Debugging issues

---

### 5. batch_process.sh

Batch processing script for multiple projects.

**Usage:**
```bash
# Sequential processing
./scripts/batch_process.sh --config-dir configs/

# Parallel processing with 4 jobs
./scripts/batch_process.sh --config-dir configs/ --parallel --jobs 4

# Dry run to see what would be executed
./scripts/batch_process.sh --config-dir configs/ --dry-run
```

**Options:**
- `-c, --config-dir DIR`: Directory containing config files
- `-p, --parallel`: Process projects in parallel
- `-j, --jobs N`: Maximum parallel jobs (default: 4)
- `-d, --dry-run`: Show what would be done without executing
- `-l, --log-dir DIR`: Log directory (default: logs/batch_processing)
- `-h, --help`: Show help message

**Features:**
- Processes multiple projects from config files
- Sequential or parallel execution
- Automatic logging for each project
- Progress tracking
- Summary report with:
  - Success/failure status
  - Processing duration
  - Log file locations
- Failed project listing

**Output:**
- Individual log files per project
- CSV summary: `batch_summary_TIMESTAMP.csv`
- Formatted summary report

---

## Quick Reference

### First-Time Setup

```bash
# 1. Install C3PRO-MIL
./scripts/install.sh

# 2. Setup environment
./scripts/setup_environment.sh

# 3. Check dependencies
python3 scripts/check_dependencies.py

# 4. Run quick start example
./scripts/quick_start.sh
```

### Regular Usage

```bash
# Check what's installed
python3 scripts/check_dependencies.py

# Process single project
c3pro-mil run-full configs/my_config.yaml

# Process multiple projects
./scripts/batch_process.sh --config-dir configs/ --parallel
```

### Troubleshooting

```bash
# Check dependencies
python3 scripts/check_dependencies.py

# Verify installation
python3 -c "import c3pro_mil; print(c3pro_mil.__version__)"

# Check GPU
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Re-run environment setup
./scripts/setup_environment.sh
```

---

## Script Outputs

### Logs

All scripts create logs in `logs/` directory:
- `install.sh`: Installation log
- `quick_start.sh`: Quick start execution log
- `batch_process.sh`: Individual logs per project + summary

### Configuration Files

Scripts can create:
- `configs/*.yaml`: Project configuration files
- `logs/logging_config.yaml`: Logging configuration
- Environment RC files: `~/.bashrc` or `~/.zshrc`

### Example Projects

`quick_start.sh` creates:
```
example_project/
├── configs/
│   └── quick_start_config.yaml
├── data/
├── output/
│   ├── features/
│   │   ├── example_features.npz
│   │   └── example_metadata.csv
│   └── clusters/
│       ├── kmeans_clusters.csv
│       ├── umap_embeddings_3d.csv
│       └── *.png/*.html
└── logs/
```

---

## Platform Notes

### macOS

- QuPath path: `/Applications/QuPath.app`
- RC file: `~/.zshrc` (default) or `~/.bashrc`
- Use `brew` for system dependencies

### Linux

- QuPath path: `/usr/local/QuPath`
- RC file: `~/.bashrc`
- Use `apt` or `yum` for system dependencies

### Windows (WSL)

- Run scripts in WSL environment
- QuPath path: `/mnt/c/QuPath` or similar
- Follow Linux instructions

---

## Advanced Usage

### Custom Installation

```bash
# Install specific features only
pip install -e .[features,clustering]

# Install with GPU support
conda install -c rapidsai cuml
pip install -e .[all]
```

### Environment Variables

Add to `~/.bashrc` or `~/.zshrc`:

```bash
# C3PRO-MIL settings
export C3PRO_ROOT="/path/to/C3PRO-MIL"
export PYTHONPATH="${C3PRO_ROOT}/src:${PYTHONPATH}"
export QUPATH_PATH="/Applications/QuPath.app"
export CUDA_VISIBLE_DEVICES=0  # Use first GPU
export C3PRO_LOG_LEVEL="INFO"
```

### Parallel Processing

For large-scale batch processing:

```bash
# Install GNU parallel
brew install parallel  # macOS
sudo apt install parallel  # Linux

# Process with parallel
./scripts/batch_process.sh --config-dir configs/ --parallel --jobs 8
```

---

## Error Handling

All scripts include:
- Color-coded output (success ✓, warning ⚠, error ✗)
- Exit on error (`set -e`)
- Comprehensive error messages
- Rollback/cleanup options

**Common Issues:**

1. **Permission denied**
   ```bash
   chmod +x scripts/*.sh
   ```

2. **Python not found**
   - Install Python 3.8+
   - Check `python3 --version`

3. **Module not found**
   ```bash
   python3 scripts/check_dependencies.py
   pip install -e .[all]
   ```

4. **GPU not detected**
   - Check `nvidia-smi`
   - Verify CUDA installation
   - Use CPU mode: `device: "cpu"` in config

---

## Contributing

When adding new scripts:

1. Follow bash best practices
2. Include help text (`-h, --help`)
3. Use color-coded output
4. Add error handling
5. Document in this README
6. Make executable: `chmod +x script.sh`

---

## See Also

- [Installation Guide](../INSTALL.md)
- [User Guide](../docs/USER_GUIDE.md)
- [Contributing Guide](../CONTRIBUTING.md)
- [API Reference](../docs/API_REFERENCE.md)
