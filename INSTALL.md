# C3PRO-MIL Installation Guide

Complete installation guide for the C3PRO-MIL computational pathology pipeline.

## Quick Start

```bash
# Clone repository
git clone https://github.com/your-repo/C3PRO-MIL.git
cd C3PRO-MIL

# Install in development mode with core dependencies
pip install -e .

# Or install with all features
pip install -e .[all]
```

## Installation Options

### 1. Minimal Installation (Core Only)

Install only core dependencies (numpy, pandas, scikit-learn):

```bash
pip install -e .
```

This provides:
- Basic utilities (config, logging, GPU detection)
- Package structure
- Module imports (with warnings for missing dependencies)

### 2. Feature-Specific Installation

Install only the features you need:

```bash
# Feature extraction only
pip install -e .[features]

# Clustering only
pip install -e .[clustering]

# Analysis only
pip install -e .[analysis]

# Visualization only
pip install -e .[visualization]

# Multiple features
pip install -e .[features,clustering,analysis]
```

### 3. Complete Installation

Install all features:

```bash
pip install -e .[all]
```

Or using requirements file:

```bash
pip install -r requirements_full.txt
```

### 4. Development Installation

For contributors and developers:

```bash
pip install -e .[dev]
```

Or:

```bash
pip install -r requirements_dev.txt
```

This includes:
- pytest (testing)
- black, flake8, mypy (code quality)
- sphinx (documentation)
- jupyter (notebooks)

## Requirements Files

Multiple requirements files for different use cases:

| File | Purpose | Install Command |
|------|---------|-----------------|
| `requirements.txt` | Core dependencies | `pip install -r requirements.txt` |
| `requirements_full.txt` | All features | `pip install -r requirements_full.txt` |
| `requirements_dev.txt` | Development tools | `pip install -r requirements_dev.txt` |
| `requirements_gpu.txt` | GPU acceleration | See GPU section below |

## GPU Acceleration (Optional)

For GPU-accelerated clustering and feature extraction:

### RAPIDS cuML (Recommended)

Install via conda:

```bash
conda create -n c3pro python=3.10
conda activate c3pro
conda install -c rapidsai -c conda-forge cuml=23.12 python=3.10 cudatoolkit=11.8
pip install -e .
```

### PyTorch with CUDA

```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### CuPy

```bash
# CUDA 11.x
pip install cupy-cuda11x

# CUDA 12.x
pip install cupy-cuda12x
```

## System Requirements

### Minimum

- Python 3.8+
- 8 GB RAM
- 10 GB disk space

### Recommended

- Python 3.10+
- 32 GB RAM
- 100 GB disk space
- NVIDIA GPU with CUDA (for GPU acceleration)

### QuPath Requirements

For preprocessing (cell detection and tiling):

- QuPath 0.5.1 or 0.6.0
- Java 11+
- 16 GB RAM recommended

Download: https://qupath.github.io/

## Platform-Specific Instructions

### Linux

```bash
# Update package manager
sudo apt update

# Install system dependencies
sudo apt install -y python3-dev build-essential

# OpenSlide (for WSI visualization)
sudo apt install -y openslide-tools python3-openslide

# Install C3PRO-MIL
pip install -e .[all]
```

### macOS

```bash
# Install Homebrew (if not installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install OpenSlide
brew install openslide

# Install C3PRO-MIL
pip install -e .[all]
```

### Windows

```bash
# Install Windows Subsystem for Linux (WSL2) - recommended
wsl --install

# Or use native Windows installation:

# 1. Install Microsoft C++ Build Tools
# Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/

# 2. Install OpenSlide
# Download from: https://openslide.org/download/

# 3. Install C3PRO-MIL
pip install -e .[all]
```

## Dependency Management

### Conda Environment (Recommended)

```bash
# Create environment
conda create -n c3pro python=3.10
conda activate c3pro

# Install dependencies
conda install -c conda-forge numpy pandas scikit-learn matplotlib
pip install -e .[all]
```

### Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate  # Windows

# Install
pip install -e .[all]
```

## Verification

Test installation:

```bash
# Check version
python -c "import c3pro_mil; print(c3pro_mil.__version__)"

# Run tests
python run_tests.py

# Check CLI
c3pro-mil --help
# or
python main.py --help
```

## Troubleshooting

### Import Errors

**Problem:** `ModuleNotFoundError: No module named 'c3pro_mil'`

**Solution:**
```bash
# Ensure package is installed
pip install -e .

# Or set PYTHONPATH
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"
```

### Dependency Conflicts

**Problem:** Version conflicts between packages

**Solution:**
```bash
# Use conda for better dependency resolution
conda create -n c3pro python=3.10
conda activate c3pro
conda install -c conda-forge <package>
```

### OpenSlide Issues

**Problem:** `OSError: cannot load library 'libopenslide.so.0'`

**Solution (Linux):**
```bash
sudo apt install -y openslide-tools
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
```

**Solution (macOS):**
```bash
brew install openslide
export DYLD_LIBRARY_PATH=/usr/local/lib:$DYLD_LIBRARY_PATH
```

### GPU Not Detected

**Problem:** GPU not being used despite CUDA installation

**Solution:**
```bash
# Check CUDA version
nvcc --version

# Check PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall with correct CUDA version
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Docker Installation (Alternative)

For containerized deployment:

```bash
# Build Docker image
docker build -t c3pro-mil:latest .

# Run container
docker run -it --gpus all -v $(pwd)/data:/data c3pro-mil:latest
```

## Upgrading

```bash
# Update from git
git pull origin main

# Reinstall
pip install -e .[all] --upgrade
```

## Uninstalling

```bash
# Remove package
pip uninstall c3pro-mil

# Remove environment (if using conda)
conda env remove -n c3pro
```

## Support

For installation issues:

1. Check [GitHub Issues](https://github.com/your-repo/C3PRO-MIL/issues)
2. Review [Documentation](https://c3pro-mil.readthedocs.io/)
3. Open new issue with:
   - OS and version
   - Python version
   - Complete error message
   - Output of `pip list`

## Next Steps

After installation:

1. Review [README.md](README.md) for overview
2. Read [tests/TESTING.md](tests/TESTING.md) for testing
3. Check [configs/example_config.yaml](configs/example_config.yaml) for configuration
4. Run example pipeline: `python main.py --help`
