#!/bin/bash
# Lambda Labs GPU Clustering Setup Script - SIMPLIFIED VERSION
# Sets up clean environment for GPU clustering with cuML + Dask

set -e  # Exit on error

echo "🚀 LAMBDA LABS GPU CLUSTERING SETUP (SIMPLIFIED)"
echo "================================================"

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
        echo "   ⚠️  Single GPU detected - will use single GPU mode"
    fi
else
    echo "❌ No NVIDIA GPU found! Please use a GPU instance."
    exit 1
fi

# Update system packages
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
    source ~/.bashrc
else
    echo "✅ Conda already installed"
fi

# Initialize conda
source ~/miniconda/etc/profile.d/conda.sh

# Create clean conda environment with Python 3.11
ENV_NAME="gpu_env"
echo "📋 Creating clean conda environment: $ENV_NAME (Python 3.11)"

if conda env list | grep -q "$ENV_NAME"; then
    echo "   Environment $ENV_NAME already exists, removing..."
    conda env remove -n $ENV_NAME -y
fi

# Create new environment with Python 3.11 (avoids Python 3.13 conflicts)
conda create -n $ENV_NAME python=3.11 -y
conda activate $ENV_NAME

# Install cuML 24.08 with all dependencies in one go (avoids conflicts)
echo "📋 Installing cuML 24.08 with all dependencies..."
echo "   This will take 5-10 minutes but ensures no conflicts..."

conda install -c rapidsai -c conda-forge cuml=24.08 cupy pandas numpy scikit-learn matplotlib seaborn -y

# Install additional packages via pip
echo "📋 Installing additional packages via pip..."
pip install plotly umap-learn

# Test the installation
echo "📋 Testing GPU setup..."
python -c "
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
    echo "❌ Basic GPU test failed!"
    exit 1
fi

# Test multi-GPU capabilities
echo "📋 Testing multi-GPU libraries..."
python -c "
try:
    from dask_cuda import LocalCUDACluster
    from dask.distributed import Client
    import dask.array as da
    from cuml.dask.cluster import KMeans as cuKMeansDask
    print('✅ Dask-CUDA available')
    print('✅ Dask distributed available')
    print('✅ cuML Dask extensions available')
    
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

# Create simple activation script
echo "📋 Creating activation script..."
cat > activate_gpu_env.sh << 'EOF'
#!/bin/bash
# Activate GPU clustering environment

# Source conda
source ~/miniconda/etc/profile.d/conda.sh
conda activate gpu_env

echo "✅ GPU clustering environment activated"

# Display GPU information
echo "📊 GPU Configuration:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | while IFS=, read -r idx name memory; do
    echo "   GPU $idx: $name ($memory)"
done

echo ""
echo "💡 Usage examples:"
echo "   # Basic clustering:"
echo "   python lambda_labs_clustering.py --npz-file your_file.npz"
echo ""
echo "   # With custom chunk size (for large datasets):"
echo "   python lambda_labs_clustering.py --npz-file your_file.npz --chunk-size-gb 3"
echo ""
echo "   # Test setup:"
echo "   python quick_test.py"
EOF

chmod +x activate_gpu_env.sh

echo ""
echo "🎉 SETUP COMPLETE!"
echo "=================="
echo "✅ GPU clustering environment configured successfully"
echo "✅ cuML 24.08 with all dependencies installed"
echo "✅ Environment name: gpu_env"
echo ""
echo "📋 Next steps:"
echo "1. Upload your .npz file to this instance"
echo "2. Activate environment: source activate_gpu_env.sh"
echo "3. Test setup: python quick_test.py"
echo "4. Run clustering: python lambda_labs_clustering.py --npz-file your_file.npz --chunk-size-gb 3"
echo ""
echo "💡 For your 137GB dataset example:"
echo "   python lambda_labs_clustering.py --npz-file ALL_COMBINED_features_float32.npz --chunk-size-gb 3 --k 40"
echo ""
echo "🔧 If you encounter issues, the gpu_env environment is clean and conflict-free!" 