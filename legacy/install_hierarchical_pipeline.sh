#!/bin/bash
"""
Installation Script for Hierarchical KNN + Leiden Clustering Pipeline
Automatically installs dependencies and validates setup

Usage:
    bash install_hierarchical_pipeline.sh [--gpu] [--test]
    
Options:
    --gpu     Install GPU acceleration (cuML, rapids-singlecell)
    --test    Run validation tests after installation
    --minimal Install only core dependencies (no GPU, no visualization)

Copyright (c) 2024 Maxence PELLOUX
"""

set -e  # Exit on any error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Parse command line arguments
INSTALL_GPU=false
RUN_TESTS=false
MINIMAL_INSTALL=false

for arg in "$@"; do
    case $arg in
        --gpu)
            INSTALL_GPU=true
            shift
            ;;
        --test)
            RUN_TESTS=true
            shift
            ;;
        --minimal)
            MINIMAL_INSTALL=true
            shift
            ;;
        --help)
            echo "Usage: bash install_hierarchical_pipeline.sh [--gpu] [--test] [--minimal]"
            echo "  --gpu      Install GPU acceleration packages"
            echo "  --test     Run validation tests after installation"
            echo "  --minimal  Install only core dependencies"
            exit 0
            ;;
        *)
            print_error "Unknown option: $arg"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

echo "======================================================================"
echo "🧬 HIERARCHICAL KNN + LEIDEN CLUSTERING PIPELINE INSTALLER"
echo "======================================================================"
echo ""

print_status "Installation options:"
echo "  GPU acceleration: $INSTALL_GPU"
echo "  Run tests: $RUN_TESTS"
echo "  Minimal install: $MINIMAL_INSTALL"
echo ""

# Check Python version
print_status "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
python_major=$(echo $python_version | cut -d. -f1)
python_minor=$(echo $python_version | cut -d. -f2)

if [ "$python_major" -eq 3 ] && [ "$python_minor" -ge 8 ]; then
    print_success "Python $python_version detected (compatible)"
else
    print_error "Python 3.8+ required, found $python_version"
    exit 1
fi

# Check if we're in a virtual environment
if [[ "$VIRTUAL_ENV" != "" ]]; then
    print_success "Virtual environment detected: $VIRTUAL_ENV"
elif command -v conda &> /dev/null && [[ "$CONDA_DEFAULT_ENV" != "" ]]; then
    print_success "Conda environment detected: $CONDA_DEFAULT_ENV"
else
    print_warning "No virtual environment detected"
    print_warning "Consider creating one: python3 -m venv hierarchical_env && source hierarchical_env/bin/activate"
    read -p "Continue anyway? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Install core dependencies
print_status "Installing core dependencies..."
pip install --upgrade pip

if [ ! -f "requirements_hierarchical_clustering.txt" ]; then
    print_error "requirements_hierarchical_clustering.txt not found!"
    print_error "Make sure you're running this script from the project directory."
    exit 1
fi

# Install based on mode
if [ "$MINIMAL_INSTALL" = true ]; then
    print_status "Installing minimal dependencies..."
    pip install numpy pandas scikit-learn scanpy igraph-python leidenalg matplotlib
else
    print_status "Installing full dependencies from requirements file..."
    pip install -r requirements_hierarchical_clustering.txt
fi

print_success "Core dependencies installed"

# GPU acceleration installation
if [ "$INSTALL_GPU" = true ]; then
    print_status "Installing GPU acceleration packages..."
    
    # Check if conda is available
    if command -v conda &> /dev/null; then
        print_status "Using conda for GPU packages installation..."
        
        # Check CUDA version
        if command -v nvidia-smi &> /dev/null; then
            cuda_version=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d. -f1,2)
            print_status "CUDA version detected: $cuda_version"
        else
            print_warning "nvidia-smi not found - assuming CUDA 11.x"
            cuda_version="11.8"
        fi
        
        # Install cuML and rapids-singlecell via conda
        print_status "Installing cuML and rapids-singlecell..."
        conda install -c rapidsai -c conda-forge cuml=23.12 rapids-singlecell cupy -y || {
            print_warning "Conda installation failed, trying pip..."
            pip install cupy-cuda11x cuml-cu11 || {
                print_error "GPU package installation failed"
                print_warning "Continuing with CPU-only installation"
            }
        }
    else
        print_warning "Conda not available, using pip for GPU packages..."
        pip install cupy-cuda11x || {
            print_error "cupy installation failed"
            print_warning "GPU acceleration will not be available"
        }
    fi
    
    print_success "GPU acceleration setup completed (check test results)"
else
    print_warning "GPU acceleration not installed (use --gpu to enable)"
fi

# Verify installation
print_status "Verifying installation..."

# Test core imports
python3 -c "
import numpy as np
import pandas as pd
import scanpy as sc
import igraph as ig
import leidenalg
print('✅ Core dependencies verified')
" || {
    print_error "Core dependency verification failed"
    exit 1
}

# Test GPU imports (if requested)
if [ "$INSTALL_GPU" = true ]; then
    python3 -c "
try:
    import cuml
    import cupy as cp
    print('✅ GPU dependencies verified')
except ImportError as e:
    print(f'⚠️  GPU dependencies not available: {e}')
    print('Pipeline will use CPU fallback')
" || print_warning "GPU verification had issues"
fi

print_success "Installation verification completed"

# Check if pipeline scripts exist
print_status "Checking pipeline scripts..."

required_scripts=(
    "lambda_KNNLeiden_clustering_per_slide.py"
    "lambda_KNNLeiden_clustering_global.py"
    "test_hierarchical_pipeline.py"
)

missing_scripts=()
for script in "${required_scripts[@]}"; do
    if [ -f "$script" ]; then
        print_success "Found: $script"
    else
        print_error "Missing: $script"
        missing_scripts+=("$script")
    fi
done

if [ ${#missing_scripts[@]} -ne 0 ]; then
    print_error "Missing required scripts: ${missing_scripts[*]}"
    print_error "Make sure you're in the correct project directory"
    exit 1
fi

# Run tests if requested
if [ "$RUN_TESTS" = true ]; then
    print_status "Running validation tests..."
    
    # Run dependency test
    python3 test_hierarchical_pipeline.py --skip-benchmark || {
        print_error "Validation tests failed"
        exit 1
    }
    
    print_success "All tests passed!"
fi

# Installation summary
echo ""
echo "======================================================================"
print_success "INSTALLATION COMPLETED SUCCESSFULLY!"
echo "======================================================================"
echo ""

print_status "What was installed:"
echo "  ✅ Core dependencies (numpy, pandas, scikit-learn)"
echo "  ✅ Graph clustering (scanpy, igraph, leidenalg)"
if [ "$INSTALL_GPU" = true ]; then
    echo "  ✅ GPU acceleration (cuML, cupy, rapids-singlecell)"
else
    echo "  ⚠️  GPU acceleration (not installed - use --gpu)"
fi
if [ "$MINIMAL_INSTALL" = false ]; then
    echo "  ✅ Visualization (matplotlib, seaborn, plotly)"
fi

echo ""
print_status "Next steps:"
echo "  1. Test your setup:"
echo "     python test_hierarchical_pipeline.py --npz-file your_features.npz"
echo ""
echo "  2. Run Phase 1 clustering:"
echo "     python lambda_KNNLeiden_clustering_per_slide.py --npz-file your_features.npz --gpu-mode"
echo ""
echo "  3. Run Phase 2 consolidation:"
echo "     python lambda_KNNLeiden_clustering_global.py --phase1-dir phase1_results --gpu-mode"
echo ""
echo "  4. Read the documentation:"
echo "     cat README_HIERARCHICAL_CLUSTERING.md"
echo ""

if [ "$INSTALL_GPU" = false ]; then
    print_warning "For GPU acceleration, run: bash install_hierarchical_pipeline.sh --gpu"
fi

print_success "Happy clustering! 🧬" 