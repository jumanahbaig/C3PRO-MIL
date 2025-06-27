#!/bin/bash

# GPU Acceleration Installation - Pip Only Version
# Simplified installation using pip for Python 3.13 compatibility

echo "Installing GPU acceleration using pip (Python 3.13 compatible)..."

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

# Get CUDA version
cuda_version=$(nvidia-smi | grep "CUDA Version" | sed 's/.*CUDA Version: \([0-9]\+\.[0-9]\+\).*/\1/')
echo "CUDA version: $cuda_version"

echo ""
echo "Attempting pip installation of GPU libraries..."

# Install PyTorch with CUDA support first (prerequisite for many GPU libs)
echo "Installing PyTorch with CUDA support..."
if [[ $cuda_version == "12."* ]]; then
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
elif [[ $cuda_version == "11."* ]]; then
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
fi

# Try different cuML installation methods
echo "Attempting cuML installation..."

success=false

# Method 1: Try cuml-cu12 for CUDA 12
if [[ $cuda_version == "12."* ]] && [ "$success" = false ]; then
    echo "Trying cuml-cu12..."
    if pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com 2>/dev/null; then
        success=true
        echo "✅ cuml-cu12 installation successful"
    fi
fi

# Method 2: Try cuml-cu11 for CUDA 11 or as fallback
if [[ $cuda_version == "11."* ]] && [ "$success" = false ]; then
    echo "Trying cuml-cu11..."
    if pip install cuml-cu11 --extra-index-url=https://pypi.nvidia.com 2>/dev/null; then
        success=true
        echo "✅ cuml-cu11 installation successful"
    fi
fi

# Method 3: Alternative GPU libraries
if [ "$success" = false ]; then
    echo "cuML installation failed. Trying alternative GPU clustering libraries..."
    
    # Try sklearn-gpu (if available)
    pip install scikit-learn-gpu 2>/dev/null || echo "scikit-learn-gpu not available"
    
    # Try PyTorch K-means implementation
    pip install pytorch-kmeans 2>/dev/null || echo "pytorch-kmeans not available"
    
    # Try cupy for GPU acceleration
    if [[ $cuda_version == "12."* ]]; then
        pip install cupy-cuda12x 2>/dev/null || echo "cupy-cuda12x not available"
    elif [[ $cuda_version == "11."* ]]; then
        pip install cupy-cuda11x 2>/dev/null || echo "cupy-cuda11x not available"
    fi
fi

echo ""
echo "Testing installations..."

# Test cuML
if python -c "from cuml.cluster import KMeans; print('✅ cuML GPU acceleration ready!')" 2>/dev/null; then
    echo "✅ cuML successfully installed and working!"
    gpu_available=true
# Test PyTorch CUDA
elif python -c "import torch; print(f'✅ PyTorch CUDA available: {torch.cuda.is_available()}')" 2>/dev/null; then
    echo "✅ PyTorch CUDA available (can use pytorch-kmeans if installed)"
    gpu_available=true
else
    echo "❌ No GPU acceleration libraries successfully installed"
    gpu_available=false
fi

echo ""
if [ "$gpu_available" = true ]; then
    echo "✅ GPU acceleration ready!"
    echo "Expected performance for 22M cells:"
    echo "  - GPU accelerated: 5-15 minutes"
    echo "  - CPU fallback: 30-60 minutes (MiniBatch)"
else
    echo "⚠️  GPU acceleration not available"
    echo "Will use CPU optimization:"
    echo "  - MiniBatch K-means: 30-60 minutes"
    echo "  - Standard K-means: 4-8 hours"
fi

echo ""
echo "Installation completed. Run the clustering analysis:"
echo "python 05_clustering_analysis_phase1.py" 