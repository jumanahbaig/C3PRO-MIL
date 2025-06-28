#!/bin/bash

# =============================================================================
# PANK Thesis Project - GPU MANDATORY Clustering Analysis (k=40 Fixed)
# Copyright (c) 2024 Maxence PELLOUX
# All rights reserved.
#
# ⚠️  GPU ACCELERATION REQUIRED - SCRIPT WILL EXIT IF NO GPU AVAILABLE ⚠️
#
# This script validates GPU setup and runs clustering analysis ONLY if
# all GPU requirements are satisfied. For 240+ slides, CPU is impractical.
# =============================================================================

set -e  # Exit on any error

# =============================================================================
# Help Function
# =============================================================================
show_help() {
    echo -e "\033[1;35mUsage: $0 [OPTIONS]\033[0m"
    echo
    echo "🚨 GPU MANDATORY Clustering Analysis Pipeline (k=40 Fixed)"
    echo "⚠️  Requires NVIDIA GPU + CUDA + cuML for execution"
    echo
    echo "Options:"
    echo "  -s, --setup-only     Only setup GPU environment, don't run analysis"
    echo "  -r, --run-only       Only run analysis (assume GPU environment exists)"
    echo "  -f, --force-reinstall Force reinstall environment even if exists"
    echo "  -t, --test-gpu       Test GPU setup and exit"
    echo "  -v, --validate-only  Validate GPU without installation"
    echo "  -h, --help           Show this help message"
    echo
    echo "Examples:"
    echo "  $0 --validate-only   # Check if GPU requirements are met"
    echo "  $0 --test-gpu        # Full GPU setup test"
    echo "  $0 --setup-only      # Install GPU environment"
    echo "  $0 --run-only        # Run analysis (GPU must be ready)"
    echo
    echo "⚡ Expected Performance (GPU):"
    echo "  • 240 slides: 30-45 minutes total"
    echo "  • Memory usage: 50-150 GB"
    echo
    echo "🐌 CPU Performance (NOT SUPPORTED):"
    echo "  • 240 slides: 6+ hours (BLOCKED by this script)"
    echo
    exit 1
}

# =============================================================================
# Logging Configuration
# =============================================================================
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/gpu_mandatory_clustering_${TIMESTAMP}.log"

mkdir -p "$LOG_DIR"

# Function to log messages
log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;32m$1\033[0m" | tee -a "$LOG_FILE"
}

error_log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;31mERROR: $1\033[0m" | tee -a "$LOG_FILE"
}

critical_error() {
    echo -e "\033[1;41m\033[1;37m CRITICAL ERROR \033[0m \033[1;31m$1\033[0m" | tee -a "$LOG_FILE"
    echo -e "\033[1;31m🚨 GPU REQUIREMENTS NOT MET - EXECUTION STOPPED\033[0m"
    exit 1
}

# =============================================================================
# Configuration
# =============================================================================
ENV_NAME="gpu_mandatory_k40"
PYTHON_VERSION="3.10"
SETUP_ONLY=false
RUN_ONLY=false
FORCE_REINSTALL=false
TEST_GPU=false
VALIDATE_ONLY=false

# =============================================================================
# Command Line Argument Parsing
# =============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        -s|--setup-only)
            SETUP_ONLY=true
            shift
            ;;
        -r|--run-only)
            RUN_ONLY=true
            shift
            ;;
        -f|--force-reinstall)
            FORCE_REINSTALL=true
            shift
            ;;
        -t|--test-gpu)
            TEST_GPU=true
            shift
            ;;
        -v|--validate-only)
            VALIDATE_ONLY=true
            shift
            ;;
        -h|--help)
            show_help
            ;;
        *)
            error_log "Unknown option: $1"
            show_help
            ;;
    esac
done

# =============================================================================
# MANDATORY GPU VALIDATION FUNCTIONS
# =============================================================================

validate_nvidia_gpu() {
    log "🔍 Validating NVIDIA GPU..."
    
    if ! command -v nvidia-smi &> /dev/null; then
        critical_error "nvidia-smi command not found. Install NVIDIA drivers first."
    fi
    
    # Get GPU info
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)
    if [ $? -ne 0 ] || [ -z "$GPU_INFO" ]; then
        critical_error "No NVIDIA GPU detected or drivers not working."
    fi
    
    log "✅ NVIDIA GPU detected: $GPU_INFO"
    
    # Check GPU memory (minimum 8GB for large datasets)
    GPU_MEMORY=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    if [ "$GPU_MEMORY" -lt 8000 ]; then
        critical_error "GPU memory too low: ${GPU_MEMORY}MB < 8GB required for 240 slides"
    fi
    
    log "✅ GPU memory sufficient: ${GPU_MEMORY}MB"
    return 0
}

validate_cuda_toolkit() {
    log "🔍 Validating CUDA toolkit..."
    
    # Check CUDA version
    if command -v nvcc &> /dev/null; then
        CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}' | cut -d',' -f1)
        log "✅ CUDA toolkit found: $CUDA_VERSION"
    else
        log "⚠️  nvcc not in PATH - checking runtime CUDA..."
    fi
    
    # Check CUDA runtime through nvidia-smi
    DRIVER_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    CUDA_RUNTIME=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
    
    if [ -n "$CUDA_RUNTIME" ]; then
        log "✅ CUDA runtime available: $CUDA_RUNTIME"
        return 0
    else
        critical_error "CUDA runtime not detected. Install CUDA toolkit."
    fi
}

validate_conda_environment() {
    log "🔍 Validating conda environment: $ENV_NAME..."
    
    if ! command -v conda &> /dev/null; then
        critical_error "conda not found. Install Anaconda/Miniconda first."
    fi
    
    if ! conda env list | grep -q "^${ENV_NAME} "; then
        log "❌ Environment $ENV_NAME not found"
        return 1
    fi
    
    log "✅ Environment $ENV_NAME exists"
    return 0
}

validate_cuml_gpu() {
    log "🔍 Validating cuML GPU acceleration..."
    
    if ! validate_conda_environment; then
        critical_error "Cannot test cuML - environment not found. Run --setup-only first."
    fi
    
    eval "$(conda shell.bash hook)"
    conda activate ${ENV_NAME}
    
    # Test cuML import
    if ! python -c "from cuml.cluster import KMeans; print('cuML import: OK')" 2>/dev/null; then
        critical_error "cuML not available in environment. Run --force-reinstall."
    fi
    
    # Test GPU clustering
    log "🧪 Testing GPU clustering performance..."
    GPU_TEST_RESULT=$(python -c "
import time
import numpy as np
from cuml.cluster import KMeans
np.random.seed(42)
data = np.random.randn(5000, 1024).astype(np.float32)
start = time.time()
kmeans = KMeans(n_clusters=10, random_state=42)
labels = kmeans.fit_predict(data)
gpu_time = time.time() - start
print(f'{gpu_time:.3f}')
" 2>/dev/null)
    
    if [ $? -eq 0 ] && [ -n "$GPU_TEST_RESULT" ]; then
        log "✅ cuML GPU clustering working: ${GPU_TEST_RESULT}s for 5K samples"
        
        # Performance check - should be under 1 second for 5K samples
        if (( $(echo "$GPU_TEST_RESULT < 1.0" | bc -l) )); then
            log "✅ GPU performance excellent (< 1s)"
        else
            log "⚠️  GPU performance slower than expected (${GPU_TEST_RESULT}s)"
        fi
    else
        critical_error "cuML GPU clustering test failed. Check RAPIDS installation."
    fi
    
    conda deactivate
    return 0
}

run_full_gpu_validation() {
    log "🚨 RUNNING MANDATORY GPU VALIDATION FOR 240 SLIDES"
    echo "="*70
    
    # Step 1: NVIDIA GPU
    validate_nvidia_gpu
    
    # Step 2: CUDA
    validate_cuda_toolkit
    
    # Step 3: Conda environment (only if not setup-only)
    if [ "$SETUP_ONLY" = false ]; then
        validate_conda_environment || {
            log "Environment not found - will create during setup"
        }
        
        # Step 4: cuML GPU (only if environment exists)
        if conda env list | grep -q "^${ENV_NAME} "; then
            validate_cuml_gpu
        fi
    fi
    
    echo "="*70
    log "✅ ALL GPU VALIDATIONS PASSED"
    log "🚀 Ready for GPU-accelerated clustering (240 slides: ~30-45 min)"
    return 0
}

# =============================================================================
# Pipeline Initialization
# =============================================================================
clear
echo -e "\033[1;35m===============================================\033[0m"
echo -e "\033[1;35m🚨 GPU MANDATORY CLUSTERING ANALYSIS (k=40)  \033[0m"
echo -e "\033[1;35m===============================================\033[0m"
echo

log "Starting GPU mandatory clustering analysis pipeline"
log "Environment: $ENV_NAME"
log "Python version: $PYTHON_VERSION"
log "Fixed k clusters: 40"
log "Setup only: $SETUP_ONLY"
log "Run only: $RUN_ONLY"
log "Force reinstall: $FORCE_REINSTALL"
log "Validate only: $VALIDATE_ONLY"

# Validate GPU immediately (unless setup-only)
if [ "$VALIDATE_ONLY" = true ]; then
    run_full_gpu_validation
    exit 0
fi

if [ "$SETUP_ONLY" = false ]; then
    run_full_gpu_validation
fi

# =============================================================================
# Environment Setup Function  
# =============================================================================
setup_gpu_environment() {
    log "🛠️  Setting up MANDATORY GPU environment..."
    
    # Validate hardware first
    validate_nvidia_gpu
    validate_cuda_toolkit
    
    # Check if environment already exists
    if conda env list | grep -q "^${ENV_NAME} " && [ "$FORCE_REINSTALL" = false ]; then
        log "Environment $ENV_NAME already exists. Use --force-reinstall to recreate."
        return 0
    fi
    
    # Remove existing environment if force reinstall
    if conda env list | grep -q "^${ENV_NAME} " && [ "$FORCE_REINSTALL" = true ]; then
        log "Removing existing environment: ${ENV_NAME}"
        conda env remove -n ${ENV_NAME} -y
    fi
    
    # Create new environment
    log "Creating conda environment: ${ENV_NAME} with Python ${PYTHON_VERSION}"
    conda create -n ${ENV_NAME} python=${PYTHON_VERSION} -y
    
    # Initialize conda for bash
    eval "$(conda shell.bash hook)"
    conda activate ${ENV_NAME}
    
    # Install core scientific packages first
    log "Installing core scientific computing packages..."
    conda install -c conda-forge numpy pandas matplotlib seaborn scikit-learn -y
    
    # Install cuML GPU acceleration (MANDATORY)
    log "🚀 Installing cuML GPU acceleration (RAPIDS) - MANDATORY"
    
    # Try different RAPIDS versions for maximum compatibility
    CUML_INSTALLED=false
    
    # Try latest stable first
    if conda install -c rapidsai -c conda-forge -c nvidia cuml=24.08 cuda-version=12.0 -y 2>/dev/null; then
        log "✅ cuML 24.08 (CUDA 12.0) installed successfully"
        CUML_INSTALLED=true
    elif conda install -c rapidsai -c conda-forge -c nvidia cuml=24.06 cuda-version=11.8 -y 2>/dev/null; then
        log "✅ cuML 24.06 (CUDA 11.8) installed successfully"
        CUML_INSTALLED=true
    elif conda install -c rapidsai -c conda-forge -c nvidia cuml=23.12 -y 2>/dev/null; then
        log "✅ cuML 23.12 installed successfully"
        CUML_INSTALLED=true
    else
        critical_error "Failed to install cuML RAPIDS. GPU acceleration required for 240 slides."
    fi
    
    # Install additional packages via pip
    log "Installing additional packages via pip..."
    pip install umap-learn tqdm psutil
    
    # Install PyTorch with CUDA support (MANDATORY)
    log "Installing PyTorch with CUDA support..."
    if ! pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121; then
        critical_error "Failed to install PyTorch with CUDA support"
    fi
    
    # MANDATORY GPU validation test
    log "🧪 MANDATORY: Testing GPU acceleration setup..."
    validate_cuml_gpu
    
    conda deactivate
    
    log "✅ GPU environment setup completed successfully!"
    log "🚀 Environment ready for 240+ slides analysis"
}

# =============================================================================
# Analysis Execution Function
# =============================================================================
run_gpu_analysis() {
    log "🚀 Starting GPU-accelerated clustering analysis (k=40)..."
    
    # Final GPU validation before execution
    log "🔍 Final GPU validation before analysis..."
    run_full_gpu_validation
    
    # Check if clustering script exists
    if [ ! -f "05_clustering_analysis_phase1.py" ]; then
        critical_error "Clustering script not found: 05_clustering_analysis_phase1.py"
    fi
    
    log "Activating GPU environment and running analysis..."
    log "🚀 Expected performance with GPU:"
    log "  • Loading features: 5-10 minutes"
    log "  • UMAP (2M samples): 10-15 minutes"
    log "  • GPU K-means (k=40): 2-5 minutes"
    log "  • Total estimated time: 20-30 minutes"
    
    # Initialize conda for bash
    eval "$(conda shell.bash hook)"
    conda activate ${ENV_NAME}
    
    # Force Python to use unbuffered output for real-time display
    log "🚀 Launching GPU-accelerated clustering analysis..."
    PYTHONUNBUFFERED=1 python -u 05_clustering_analysis_phase1.py 2>&1 | tee -a "$LOG_FILE"
    
    # Check exit status
    if [ ${PIPESTATUS[0]} -eq 0 ]; then
        log "✅ GPU analysis completed successfully!"
    else
        error_log "GPU analysis failed! Check logs for details."
        exit 1
    fi
    
    conda deactivate
}

# =============================================================================
# Enhanced GPU Test Function
# =============================================================================
comprehensive_gpu_test() {
    log "🔬 Running comprehensive GPU test suite..."
    
    echo -e "\n\033[1;33m🔬 GPU COMPREHENSIVE TEST RESULTS\033[0m"
    echo "=" * 60
    
    # Test 1: Hardware
    echo -n "1. NVIDIA GPU Hardware: "
    if validate_nvidia_gpu &>/dev/null; then
        echo -e "\033[1;32m[PASS]\033[0m"
    else
        echo -e "\033[1;31m[FAIL]\033[0m"
        return 1
    fi
    
    # Test 2: CUDA
    echo -n "2. CUDA Toolkit: "
    if validate_cuda_toolkit &>/dev/null; then
        echo -e "\033[1;32m[PASS]\033[0m"
    else
        echo -e "\033[1;31m[FAIL]\033[0m"
        return 1
    fi
    
    # Test 3: Environment
    echo -n "3. Conda Environment: "
    if validate_conda_environment &>/dev/null; then
        echo -e "\033[1;32m[PASS]\033[0m"
    else
        echo -e "\033[1;31m[FAIL]\033[0m - Run --setup-only first"
        return 1
    fi
    
    # Test 4: cuML
    echo -n "4. cuML GPU Clustering: "
    if validate_cuml_gpu &>/dev/null; then
        echo -e "\033[1;32m[PASS]\033[0m"
    else
        echo -e "\033[1;31m[FAIL]\033[0m"
        return 1
    fi
    
    echo "=" * 60
    echo -e "\033[1;32m✅ ALL GPU TESTS PASSED - READY FOR 240 SLIDES\033[0m"
    return 0
}

# =============================================================================
# Main Pipeline Execution
# =============================================================================

# Handle different execution modes
if [ "$VALIDATE_ONLY" = true ]; then
    # Already handled above
    exit 0
elif [ "$TEST_GPU" = true ]; then
    comprehensive_gpu_test
    exit $?
elif [ "$SETUP_ONLY" = true ]; then
    setup_gpu_environment
elif [ "$RUN_ONLY" = true ]; then
    run_gpu_analysis
else
    # Full pipeline: setup + run
    setup_gpu_environment
    run_gpu_analysis
fi

# =============================================================================
# Pipeline Completion
# =============================================================================
echo
echo -e "\033[1;32m===============================================\033[0m"
echo -e "\033[1;32m🚀        GPU PIPELINE EXECUTION COMPLETE    \033[0m"
echo -e "\033[1;32m===============================================\033[0m"

if [ "$SETUP_ONLY" = true ]; then
    log "✅ GPU environment setup completed!"
    log "Next steps:"
    log "  1. Test GPU: $0 --test-gpu"
    log "  2. Run analysis: $0 --run-only"
    log "  3. Full pipeline: $0"
elif [ "$RUN_ONLY" = true ]; then
    log "✅ GPU analysis execution completed!"
    log "Results directory: output/clustering_results_phase1/"
else
    log "✅ Complete GPU pipeline executed successfully!"
    log "Results directory: output/clustering_results_phase1/"
fi

log "Check $LOG_FILE for detailed logs"

# Performance summary
echo
log "🚀 GPU Performance Summary:"
log "  • Hardware: NVIDIA GPU with cuML acceleration"
log "  • Fixed k=40: No elbow method computation needed"
log "  • Smart sampling: 2M cells for UMAP optimization"
log "  • Expected total time: 20-30 minutes for 240 slides"
log "  • Memory usage: 50-150 GB during peak processing"
log ""
log "🎯 Generated Results:"
log "  • final_results.csv - Complete cell cluster assignments"
log "  • umap_3d_clusters.png - 3D visualization"
log "  • cluster_distribution.png - Cluster analysis" 