#!/bin/bash
# GPU Setup Script for Diagnosis Statistics Analysis
# This script helps set up GPU acceleration for XGBoost and cuDF

echo "🔧 GPU Setup Script for Diagnosis Statistics Analysis"
echo "=================================================="

# Check if conda is available
if command -v conda &> /dev/null; then
    echo "✅ Conda detected"
    USE_CONDA=true
else
    echo "⚠️  Conda not detected, will use pip"
    USE_CONDA=false
fi

# Check NVIDIA GPU
echo ""
echo "🔍 Checking NVIDIA GPU..."
if command -v nvidia-smi &> /dev/null; then
    echo "✅ nvidia-smi available"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
else
    echo "❌ nvidia-smi not found"
    echo "💡 Please install NVIDIA drivers first"
    exit 1
fi

# Check CUDA
echo ""
echo "🔍 Checking CUDA..."
if command -v nvcc &> /dev/null; then
    echo "✅ CUDA compiler available"
    nvcc --version | grep "release"
else
    echo "⚠️  CUDA compiler not found"
    echo "💡 CUDA toolkit installation recommended for optimal performance"
fi

# Install XGBoost with GPU support
echo ""
echo "📦 Installing XGBoost with GPU support..."
if [ "$USE_CONDA" = true ]; then
    echo "Using conda to install XGBoost GPU..."
    conda install -c conda-forge py-xgboost-gpu -y
else
    echo "Using pip to install XGBoost..."
    pip uninstall xgboost -y
    pip install xgboost
fi

# Install cuDF (optional but recommended)
echo ""
echo "📦 Installing cuDF for GPU data preparation..."
if [ "$USE_CONDA" = true ]; then
    echo "Using conda to install cuDF..."
    conda install -c conda-forge cudf -y
else
    echo "Using pip to install cuDF..."
    # Try to detect CUDA version
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release \([0-9]*\.[0-9]*\).*/\1/')
    if [[ $CUDA_VERSION == 11.* ]]; then
        pip install cudf-cu11
    elif [[ $CUDA_VERSION == 12.* ]]; then
        pip install cudf-cu12
    else
        echo "⚠️  CUDA version not detected, trying default cuDF installation"
        pip install cudf
    fi
fi

# Install other required packages
echo ""
echo "📦 Installing other required packages..."
if [ "$USE_CONDA" = true ]; then
    conda install -c conda-forge shap scikit-learn pandas numpy matplotlib seaborn openpyxl -y
else
    pip install shap scikit-learn pandas numpy matplotlib seaborn openpyxl
fi

# Test installation
echo ""
echo "🧪 Testing GPU installation..."
python3 -c "
import sys
print('Python version:', sys.version)

# Test XGBoost GPU with modern syntax
try:
    import xgboost as xgb
    print('✅ XGBoost version:', xgb.__version__)
    
    # Test GPU support with modern syntax
    import numpy as np
    X = np.random.rand(100, 10)
    y = np.random.randint(0, 2, 100)
    
    try:
        model = xgb.XGBClassifier(tree_method='hist', device='cuda', n_estimators=10)
        model.fit(X, y)
        print('✅ XGBoost GPU support working (modern syntax)!')
    except Exception as e:
        print('❌ XGBoost GPU support failed:', str(e))
        print('💡 Try: conda install -c conda-forge py-xgboost-gpu')
        
except ImportError as e:
    print('❌ XGBoost import failed:', str(e))

# Test cuDF
try:
    import cudf
    print('✅ cuDF available')
    
    # Test cuDF functionality
    df = cudf.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    result = df.sum()
    print('✅ cuDF functionality working!')
except ImportError as e:
    print('❌ cuDF not available:', str(e))
    print('💡 Try: conda install -c conda-forge cudf')

# Test SHAP
try:
    import shap
    print('✅ SHAP version:', shap.__version__)
except ImportError as e:
    print('❌ SHAP not available:', str(e))
"

echo ""
echo "🎉 GPU setup complete!"
echo ""
echo "Next steps:"
echo "1. Run: python test_gpu_config.py"
echo "2. Run your analysis with GPU acceleration"
echo ""
echo "Expected performance improvements:"
echo "• XGBoost training: 10x-50x faster"
echo "• Data preparation: 2x-5x faster (with cuDF)"
echo "• End-to-end pipeline: 5x-20x faster"
echo ""
echo "🚀 Modern XGBoost GPU syntax:"
echo "   tree_method='hist' + device='cuda'"
echo "   (No more tree_method='gpu_hist')"
