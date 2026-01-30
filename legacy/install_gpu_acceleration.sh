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
python_major=$(python -c "import sys; print(sys.version_info[0])")
python_minor=$(python -c "import sys; print(sys.version_info[1])")
echo "Python version: $python_version"

# Install RAPIDS cuML based on CUDA version
cuda_version=$(nvidia-smi | grep "CUDA Version" | sed 's/.*CUDA Version: \([0-9]\+\.[0-9]\+\).*/\1/')
echo "CUDA version: $cuda_version"

# Check compatibility
compatible=false

# cuML compatibility matrix
if [[ $python_major -eq 3 ]] && [[ $python_minor -ge 9 ]] && [[ $python_minor -le 11 ]]; then
    if [[ $cuda_version == "11."* ]] || [[ $cuda_version == "12."* ]]; then
        compatible=true
    fi
fi

if [ "$compatible" = true ]; then
    echo "✅ Python $python_version and CUDA $cuda_version are compatible with cuML"
    
    # Try different installation methods
    echo "Attempting cuML installation..."
    
    # Method 1: Conda with specific Python version pinning
    if [[ $cuda_version == "11."* ]]; then
        echo "Method 1: Installing cuML for CUDA 11 via conda..."
        if conda install -y -c rapidsai -c conda-forge -c nvidia cuml=24.02 python=$python_version cudatoolkit=11.8; then
            echo "✅ cuML installation successful via conda (CUDA 11)"
        else
            echo "❌ Conda installation failed, trying pip..."
            # Method 2: Pip fallback
            pip install cuml-cu11 --extra-index-url=https://pypi.nvidia.com
        fi
    elif [[ $cuda_version == "12."* ]]; then
        echo "Method 1: Installing cuML for CUDA 12 via conda..."
        if conda install -y -c rapidsai -c conda-forge -c nvidia cuml=24.02 python=$python_version cuda-version=12.0; then
            echo "✅ cuML installation successful via conda (CUDA 12)"
        else
            echo "❌ Conda installation failed, trying pip..."
            # Method 2: Pip fallback
            pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com
        fi
    fi
else
    echo "⚠️  Python $python_version or CUDA $cuda_version not fully supported by cuML"
    echo "cuML officially supports:"
    echo "  - Python 3.9, 3.10, 3.11"
    echo "  - CUDA 11.x, 12.0-12.2"
    echo ""
    echo "Attempting alternative installation methods..."
    
    # Alternative method: Try latest versions
    echo "Method 1: Trying pip installation with latest cuML..."
    if [[ $cuda_version == "12."* ]]; then
        pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com || echo "pip cuml-cu12 failed"
    else
        pip install cuml-cu11 --extra-index-url=https://pypi.nvidia.com || echo "pip cuml-cu11 failed"
    fi
fi

# Test installation
echo ""
echo "Testing GPU acceleration installation..."
if python -c "from cuml.cluster import KMeans; print('✅ GPU acceleration ready!')" 2>/dev/null; then
    echo "✅ GPU acceleration installation successful!"
    echo ""
    echo "cuML is ready for use. Expected performance:"
    echo "  - 40-100x faster K-means clustering"
    echo "  - 22M cells: 5-15 minutes vs 4-8 hours CPU"
else
    echo "❌ GPU acceleration not available"
    echo ""
    echo "Fallback options available:"
    echo "  1. MiniBatch K-means (CPU optimized): 30-60 minutes"
    echo "  2. Standard K-means (CPU): 4-8 hours"
    echo ""
    echo "The clustering script will automatically use the best available method."
fi

echo ""
echo "Installation completed. You can now run:"
echo "python 05_clustering_analysis_phase1.py" 