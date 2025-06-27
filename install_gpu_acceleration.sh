#!/bin/bash

# GPU Acceleration Installation for Clustering Analysis
# Installs RAPIDS cuML for GPU-accelerated K-means

echo "Installing GPU acceleration for clustering analysis..."

# Check if CUDA is available
if command -v nvidia-smi &> /dev/null; then
    echo "✅ CUDA detected"
    nvidia-smi | head -n 1
else
    echo "❌ CUDA not found - GPU acceleration will not be available"
    exit 1
fi

# Check Python version
python_version=$(python -c "import sys; print('.'.join(map(str, sys.version_info[:2])))")
echo "Python version: $python_version"

# Install RAPIDS cuML based on CUDA version
cuda_version=$(nvidia-smi | grep "CUDA Version" | sed 's/.*CUDA Version: \([0-9]\+\.[0-9]\+\).*/\1/')
echo "CUDA version: $cuda_version"

# Install appropriate cuML version
if [[ $cuda_version == "11."* ]]; then
    echo "Installing cuML for CUDA 11..."
    conda install -c rapidsai -c conda-forge -c nvidia cuml=23.12 python=$python_version cudatoolkit=11.8
elif [[ $cuda_version == "12."* ]]; then
    echo "Installing cuML for CUDA 12..."
    conda install -c rapidsai -c conda-forge -c nvidia cuml=23.12 python=$python_version cuda-version=12.0
else
    echo "Installing cuML with pip (fallback)..."
    pip install cuml-cu11 --extra-index-url=https://pypi.nvidia.com
fi

echo "✅ GPU acceleration installation completed!"
echo "Test with: python -c \"from cuml.cluster import KMeans; print('GPU acceleration ready!')\"" 