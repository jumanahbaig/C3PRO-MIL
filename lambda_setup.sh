#!/bin/bash
# Lambda Labs GPU Setup Script
# Sets up environment for GPU clustering analysis

set -e  # Exit on error

echo "🚀 LAMBDA LABS GPU CLUSTERING SETUP"
echo "===================================="

# Check if we're on a GPU instance
echo "📋 Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "❌ No NVIDIA GPU found! Please use a GPU instance."
    exit 1
fi

# Check Python version
echo "📋 Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1-2)
echo "   Python version: $python_version"

if [[ "$python_version" < "3.8" ]]; then
    echo "❌ Python 3.8+ required. Current: $python_version"
    exit 1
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

# Install RAPIDS cuML (GPU acceleration)
echo "📋 Installing RAPIDS cuML for GPU acceleration..."
echo "   This may take 5-10 minutes..."

# Use mamba for faster installation
conda install -c conda-forge mamba -y

# Install RAPIDS with specific CUDA version
mamba install -c rapidsai -c nvidia -c conda-forge \
    cuml=22.12 cupy cudatoolkit=11.5 -y

# Install other requirements
echo "📋 Installing Python packages..."
pip install numpy pandas scikit-learn matplotlib seaborn psutil tqdm

# Test GPU setup
echo "📋 Testing GPU setup..."
python3 -c "
import cuml
import cupy as cp
print('✅ cuML version:', cuml.__version__)
print('✅ CuPy version:', cp.__version__)

# Test GPU clustering
print('🧪 Testing GPU clustering...')
from cuml.cluster import KMeans
import numpy as np

# Create test data
test_data = cp.random.randn(1000, 50, dtype=cp.float32)
kmeans = KMeans(n_clusters=5, random_state=42)
labels = kmeans.fit_predict(test_data)
print(f'✅ GPU clustering test successful: {len(cp.unique(labels))} clusters')
"

if [ $? -eq 0 ]; then
    echo "✅ GPU setup successful!"
else
    echo "❌ GPU setup failed!"
    exit 1
fi

# Create activation script
echo "📋 Creating activation script..."
cat > activate_gpu_env.sh << 'EOF'
#!/bin/bash
# Activate GPU clustering environment
source ~/miniconda/bin/activate gpu_clustering
echo "✅ GPU clustering environment activated"
echo "🚀 Ready to run: python lambda_labs_clustering.py --npz-file your_file.npz"
EOF

chmod +x activate_gpu_env.sh

echo ""
echo "🎉 SETUP COMPLETE!"
echo "=================="
echo "✅ GPU environment configured successfully"
echo "✅ cuML GPU acceleration ready"
echo "✅ All dependencies installed"
echo ""
echo "📋 Next steps:"
echo "1. Upload your .npz file to this instance"
echo "2. Activate environment: source activate_gpu_env.sh"
echo "3. Run clustering: python lambda_labs_clustering.py --npz-file your_file.npz"
echo ""
echo "💡 Quick test:"
echo "   source activate_gpu_env.sh"
echo "   python -c 'import cuml; print(\"GPU ready!\")'"" 