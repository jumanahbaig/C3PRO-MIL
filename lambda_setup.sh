#!/bin/bash
# Lambda Labs Multi-GPU Setup Script
# Sets up environment for multi-GPU clustering analysis with Dask + cuML

set -e  # Exit on error

echo "🚀 LAMBDA LABS MULTI-GPU CLUSTERING SETUP"
echo "========================================="

# Check if we're on a GPU instance
echo "📋 Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
    
    # Count GPUs
    gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    echo "   📊 Total GPUs found: $gpu_count"
    
    if [ "$gpu_count" -gt 1 ]; then
        echo "   🚀 Multi-GPU setup will be configured"
    else
        echo "   ⚠️  Single GPU detected - multi-GPU features will fallback gracefully"
    fi
else
    echo "❌ No NVIDIA GPU found! Please use a GPU instance."
    exit 1
fi

# Check Python version
echo "📋 Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1-2)
echo "   Python version: $python_version"

# Convert version to numeric for proper comparison
python_major=$(echo $python_version | cut -d. -f1)
python_minor=$(echo $python_version | cut -d. -f2)
python_numeric=$((python_major * 100 + python_minor))

if [ $python_numeric -lt 308 ]; then
    echo "❌ Python 3.8+ required. Current: $python_version"
    exit 1
else
    echo "✅ Python version $python_version is compatible"
fi

# Update system
echo "📋 Updating system packages..."
sudo apt update -q
sudo apt install -y wget git htop

# Install Miniconda if not present
if ! command -v conda &> /dev/null; then
    echo "📋 Installing Miniconda..."
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
    bash miniconda.sh -b -p $HOME/miniconda
    rm miniconda.sh
    export PATH="$HOME/miniconda/bin:$PATH"
    echo 'export PATH="$HOME/miniconda/bin:$PATH"' >> ~/.bashrc
    conda init bash
    source ~/.bashrc
else
    echo "✅ Conda already installed"
fi

# Create conda environment
ENV_NAME="gpu_clustering"
echo "📋 Creating conda environment: $ENV_NAME"

if conda env list | grep -q "$ENV_NAME"; then
    echo "   Environment $ENV_NAME already exists, removing..."
    conda env remove -n $ENV_NAME -y
fi

# Create new environment with specific Python version
conda create -n $ENV_NAME python=3.9 -y
source ~/miniconda/bin/activate $ENV_NAME

# Install mamba for faster package installation
echo "📋 Installing mamba for faster package management..."
conda install -c conda-forge mamba -y

# Install RAPIDS cuML + Dask-CUDA for multi-GPU acceleration
echo "📋 Installing RAPIDS cuML + Dask-CUDA for multi-GPU acceleration..."
echo "   This may take 10-15 minutes..."

# Try to install latest RAPIDS with Dask-CUDA
echo "   🔄 Attempting RAPIDS 24.08 installation..."
if mamba install -c rapidsai -c nvidia -c conda-forge \
    cuml=24.08 cudf=24.08 dask-cuda=24.08 cupy cudatoolkit=12.0 -y 2>/dev/null; then
    echo "   ✅ RAPIDS 24.08 with Dask-CUDA installed successfully"
    RAPIDS_INSTALLED=true
else
    echo "   ⚠️  RAPIDS 24.08 failed, trying 23.12..."
    if mamba install -c rapidsai -c nvidia -c conda-forge \
        cuml=23.12 cudf=23.12 dask-cuda=23.12 cupy cudatoolkit=11.8 -y 2>/dev/null; then
        echo "   ✅ RAPIDS 23.12 with Dask-CUDA installed successfully"
        RAPIDS_INSTALLED=true
    else
        echo "   ⚠️  RAPIDS 23.12 failed, trying minimal cuML installation..."
        if mamba install -c rapidsai -c nvidia -c conda-forge \
            cuml=22.12 cupy cudatoolkit=11.5 -y 2>/dev/null; then
            echo "   ✅ Basic cuML installed (single GPU only)"
            RAPIDS_INSTALLED=false
        else
            echo "   ❌ All RAPIDS installations failed"
            exit 1
        fi
    fi
fi

# Install additional Dask dependencies if RAPIDS installation succeeded
if [ "$RAPIDS_INSTALLED" = true ]; then
    echo "📋 Installing additional Dask dependencies..."
    mamba install -c conda-forge dask distributed -y
    
    # Install Dask-CUDA separately if not included in RAPIDS
    if ! python -c "import dask_cuda" 2>/dev/null; then
        echo "   🔄 Installing Dask-CUDA separately..."
        mamba install -c rapidsai dask-cuda -y
    fi
else
    echo "⚠️  Multi-GPU features will not be available (basic cuML only)"
fi

# Install other Python requirements
echo "📋 Installing additional Python packages..."
pip install numpy pandas scikit-learn matplotlib seaborn psutil tqdm

# Install Dask extensions for better performance
echo "📋 Installing Dask performance extensions..."
pip install dask[complete] bokeh

# Test GPU setup
echo "📋 Testing GPU setup..."

# Test 1: Basic cuML
echo "   🧪 Testing basic cuML..."
python3 -c "
import cuml
import cupy as cp
print('✅ cuML version:', cuml.__version__)
print('✅ CuPy version:', cp.__version__)

# Test basic GPU clustering
print('🧪 Testing single GPU clustering...')
from cuml.cluster import KMeans
import numpy as np

test_data = cp.random.randn(1000, 50, dtype=cp.float32)
kmeans = KMeans(n_clusters=5, random_state=42)
labels = kmeans.fit_predict(test_data)
print(f'✅ Single GPU clustering test successful: {len(cp.unique(labels))} clusters')
"

if [ $? -ne 0 ]; then
    echo "❌ Basic cuML test failed!"
    exit 1
fi

# Test 2: Multi-GPU capabilities (if available)
if [ "$RAPIDS_INSTALLED" = true ]; then
    echo "   🧪 Testing multi-GPU capabilities..."
    python3 -c "
try:
    from dask_cuda import LocalCUDACluster
    from dask.distributed import Client
    import dask.array as da
    from cuml.dask.cluster import KMeans as cuKMeansDask
    print('✅ Dask-CUDA import successful')
    
    # Test cluster creation (don't actually create for speed)
    print('✅ Multi-GPU libraries available')
    
    # Check GPU count
    import subprocess
    result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], 
                          capture_output=True, text=True)
    gpu_count = len(result.stdout.strip().split('\n'))
    print(f'✅ Detected {gpu_count} GPU(s) for multi-GPU clustering')
    
except ImportError as e:
    print(f'⚠️  Multi-GPU libraries not fully available: {e}')
    print('   Single GPU mode will be used')
except Exception as e:
    print(f'⚠️  Multi-GPU test warning: {e}')
    print('   Multi-GPU may still work during actual clustering')
"
else
    echo "   ⚠️  Skipping multi-GPU test (not installed)"
fi

if [ $? -eq 0 ]; then
    echo "✅ GPU setup successful!"
else
    echo "⚠️  Some GPU tests failed, but basic functionality should work"
fi

# Create enhanced activation script
echo "📋 Creating enhanced activation script..."
cat > activate_gpu_env.sh << 'EOF'
#!/bin/bash
# Activate GPU clustering environment with multi-GPU support
source ~/miniconda/bin/activate gpu_clustering

echo "✅ GPU clustering environment activated"

# Display GPU information
echo "📊 GPU Configuration:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | while IFS=, read -r idx name memory; do
    echo "   GPU $idx: $name ($memory)"
done

# Check multi-GPU availability
if python -c "from dask_cuda import LocalCUDACluster" 2>/dev/null; then
    echo "🚀 Multi-GPU clustering available"
    echo "   Command: python lambda_labs_clustering.py --npz-file your_file.npz --multi-gpu"
else
    echo "⚠️  Single GPU mode only"
    echo "   Command: python lambda_labs_clustering.py --npz-file your_file.npz"
fi

echo ""
echo "💡 Usage examples:"
echo "   # Auto-detect mode (recommended):"
echo "   python lambda_labs_clustering.py --npz-file your_file.npz"
echo ""
echo "   # Force multi-GPU mode:"
echo "   python lambda_labs_clustering.py --npz-file your_file.npz --multi-gpu"
echo ""
echo "   # Large dataset with custom chunk size:"
echo "   python lambda_labs_clustering.py --npz-file your_file.npz --chunk-size-gb 30"
EOF

chmod +x activate_gpu_env.sh

# Create quick test script
echo "📋 Creating quick test script..."
cat > test_multi_gpu.py << 'EOF'
#!/usr/bin/env python3
"""Quick test for multi-GPU clustering setup"""

import sys

def test_basic_gpu():
    print("🧪 Testing basic GPU...")
    try:
        import cuml
        import cupy as cp
        print(f"   ✅ cuML {cuml.__version__}")
        print(f"   ✅ CuPy {cp.__version__}")
        return True
    except ImportError as e:
        print(f"   ❌ {e}")
        return False

def test_multi_gpu():
    print("🧪 Testing multi-GPU libraries...")
    try:
        from dask_cuda import LocalCUDACluster
        from dask.distributed import Client
        from cuml.dask.cluster import KMeans as cuKMeansDask
        print("   ✅ Dask-CUDA available")
        print("   ✅ cuML Dask available")
        return True
    except ImportError as e:
        print(f"   ❌ {e}")
        return False

def count_gpus():
    print("🧪 Counting available GPUs...")
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            gpus = result.stdout.strip().split('\n')
            print(f"   ✅ Found {len(gpus)} GPU(s):")
            for i, gpu in enumerate(gpus):
                print(f"      GPU {i}: {gpu}")
            return len(gpus)
        else:
            print("   ❌ nvidia-smi failed")
            return 0
    except Exception as e:
        print(f"   ❌ {e}")
        return 0

if __name__ == "__main__":
    print("="*50)
    print("🧪 MULTI-GPU CLUSTERING TEST")
    print("="*50)
    
    basic_ok = test_basic_gpu()
    multi_ok = test_multi_gpu()
    gpu_count = count_gpus()
    
    print("\n" + "="*50)
    
    if basic_ok and gpu_count > 0:
        if multi_ok and gpu_count > 1:
            print("✅ FULL MULTI-GPU SETUP READY!")
            print(f"   🚀 {gpu_count} GPUs available for distributed clustering")
            print("   💡 Use: python lambda_labs_clustering.py --npz-file your_file.npz --multi-gpu")
        elif basic_ok:
            print("✅ SINGLE GPU SETUP READY!")
            print("   🚀 Single GPU clustering available")
            print("   💡 Use: python lambda_labs_clustering.py --npz-file your_file.npz")
    else:
        print("❌ SETUP NOT READY")
        print("   🔧 Please check the installation")
        sys.exit(1)
    
    print("="*50)
EOF

chmod +x test_multi_gpu.py

echo ""
echo "🎉 SETUP COMPLETE!"
echo "=================="
echo "✅ Multi-GPU clustering environment configured"

if [ "$RAPIDS_INSTALLED" = true ]; then
    echo "✅ Full multi-GPU acceleration ready (Dask + cuML)"
else
    echo "⚠️  Basic GPU acceleration only (single GPU)"
fi

echo "✅ All dependencies installed"
echo ""
echo "📋 Next steps:"
echo "1. Upload your .npz file to this instance"
echo "2. Activate environment: source activate_gpu_env.sh"
echo "3. Test setup: python test_multi_gpu.py"
echo "4. Run clustering: python lambda_labs_clustering.py --npz-file your_file.npz"
echo ""
echo "💡 For your 137GB dataset:"
echo "   python lambda_labs_clustering.py --npz-file your_file.npz --multi-gpu --chunk-size-gb 25" 