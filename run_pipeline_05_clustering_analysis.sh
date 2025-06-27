#!/bin/bash

# =============================================================================
# PANK Thesis Project - Pipeline Step 5: GPU-Accelerated Clustering Analysis
# Copyright (c) 2024 Maxence PELLOUX
# All rights reserved.
#
# This script automatically sets up the GPU clustering environment and runs 
# the Phase 1 clustering analysis on the complete dataset.
# =============================================================================

set -e  # Exit on any error

# =============================================================================
# Help Function
# =============================================================================
show_help() {
    echo -e "\033[1;35mUsage: $0 [OPTIONS]\033[0m"
    echo
    echo "Phase 1 Clustering Analysis Pipeline"
    echo "Automatically sets up GPU environment and runs clustering analysis"
    echo
    echo "Options:"
    echo "  -s, --setup-only     Only setup environment, don't run analysis"
    echo "  -r, --run-only       Only run analysis (assume environment exists)"
    echo "  -f, --force-reinstall Force reinstall environment even if exists"
    echo "  --screen             Run analysis in screen session (default)"
    echo "  --foreground         Run analysis in foreground"
    echo "  -h, --help           Show this help message"
    echo
    echo "Examples:"
    echo "  $0                   # Full setup + run in screen"
    echo "  $0 --setup-only      # Only setup environment"
    echo "  $0 --run-only        # Only run analysis"
    echo "  $0 --foreground      # Run in foreground instead of screen"
    echo
    exit 1
}

# =============================================================================
# Logging Configuration
# =============================================================================
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/clustering_pipeline_${TIMESTAMP}.log"

mkdir -p "$LOG_DIR"

# Function to log messages
log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;32m$1\033[0m" | tee -a "$LOG_FILE"
}

error_log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;31mERROR: $1\033[0m" | tee -a "$LOG_FILE"
}

# =============================================================================
# Configuration
# =============================================================================
ENV_NAME="gpu_clustering"
PYTHON_VERSION="3.10"
SETUP_ONLY=false
RUN_ONLY=false
FORCE_REINSTALL=false
USE_SCREEN=true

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
        --screen)
            USE_SCREEN=true
            shift
            ;;
        --foreground)
            USE_SCREEN=false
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
# Pipeline Initialization
# =============================================================================
clear
echo -e "\033[1;35m===============================================\033[0m"
echo -e "\033[1;35m    PANK Thesis - Phase 1 Clustering Analysis \033[0m"
echo -e "\033[1;35m===============================================\033[0m"
echo

log "Starting Phase 1 clustering analysis pipeline"
log "Environment: $ENV_NAME"
log "Python version: $PYTHON_VERSION"
log "Setup only: $SETUP_ONLY"
log "Run only: $RUN_ONLY"
log "Use screen: $USE_SCREEN"

# =============================================================================
# Environment Setup Function
# =============================================================================
setup_environment() {
    log "Setting up GPU clustering environment..."
    
    # Check if conda is available
    if ! command -v conda &> /dev/null; then
        error_log "conda not found. Please install Anaconda/Miniconda first."
        exit 1
    fi
    
    log "conda found: $(conda --version)"
    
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
    
    # Install cuML and GPU dependencies
    log "Installing cuML GPU acceleration..."
    conda run -n ${ENV_NAME} conda install -c rapidsai -c conda-forge -c nvidia cuml=24.06 cuda-version=12.0 -y
    
    # Install scientific computing packages
    log "Installing scientific computing packages..."
    conda run -n ${ENV_NAME} conda install -c conda-forge numpy pandas matplotlib seaborn scikit-learn -y
    
    # Install additional packages via pip
    log "Installing additional packages via pip..."
    conda run -n ${ENV_NAME} pip install umap-learn tqdm psutil
    
    # Test GPU acceleration
    log "Testing GPU acceleration..."
    if conda run -n ${ENV_NAME} python -c "from cuml.cluster import KMeans; print('✅ cuML GPU working!')" 2>/dev/null; then
        log "✅ GPU acceleration test passed!"
        GPU_SUCCESS=true
    else
        log "❌ GPU acceleration test failed - will use CPU optimization"
        GPU_SUCCESS=false
    fi
    
    # Install PyTorch as backup
    log "Installing PyTorch CUDA support..."
    conda run -n ${ENV_NAME} pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    
    # Summary
    log "Environment setup completed!"
    log "cuML GPU: $([ "$GPU_SUCCESS" = true ] && echo "Working" || echo "Failed - using CPU")"
}

# =============================================================================
# Analysis Execution Function
# =============================================================================
run_analysis() {
    log "Starting clustering analysis..."
    
    # Check if environment exists
    if ! conda env list | grep -q "^${ENV_NAME} "; then
        error_log "Environment $ENV_NAME not found. Run with --setup-only first."
        exit 1
    fi
    
    # Check if clustering script exists
    if [ ! -f "05_clustering_analysis_phase1.py" ]; then
        error_log "Clustering script not found: 05_clustering_analysis_phase1.py"
        exit 1
    fi
    
    if [ "$USE_SCREEN" = true ]; then
        log "Starting analysis in screen session: clustering_analysis"
        
        # Create screen session
        screen -S clustering_analysis -d -m bash -c "
            source ~/.bashrc
            conda activate $ENV_NAME
            echo '✅ Environment activated in screen'
            echo '🚀 Starting Phase 1 clustering analysis...'
            echo 'Dataset: ~22M cells from 64 feature files'
            echo 'Expected time: 5-30 minutes depending on GPU acceleration'
            echo '=================================================='
            python 05_clustering_analysis_phase1.py
            echo '=================================================='
            echo '✅ Clustering analysis completed!'
            echo 'Results saved to: output/clustering_results_phase1/'
            echo 'Press any key to exit screen session...'
            read
        "
        
        log "✅ Screen session 'clustering_analysis' started!"
        log "Monitor progress: screen -r clustering_analysis"
        log "Detach from screen: Ctrl+A then D"
        log "List all screens: screen -ls"
        
    else
        log "Running analysis in foreground..."
        conda run -n ${ENV_NAME} python 05_clustering_analysis_phase1.py
        log "✅ Analysis completed!"
    fi
}

# =============================================================================
# Main Pipeline Execution
# =============================================================================

# Environment validation
if [ "$RUN_ONLY" = false ]; then
    setup_environment
fi

if [ "$SETUP_ONLY" = false ]; then
    run_analysis
fi

# =============================================================================
# Pipeline Completion
# =============================================================================
echo
echo -e "\033[1;32m===============================================\033[0m"
echo -e "\033[1;32m          Pipeline Execution Complete         \033[0m"
echo -e "\033[1;32m===============================================\033[0m"

if [ "$SETUP_ONLY" = true ]; then
    log "Environment setup completed!"
    log "Next steps:"
    log "  1. Activate environment: conda activate $ENV_NAME"
    log "  2. Run analysis: python 05_clustering_analysis_phase1.py"
    log "  3. Or run full pipeline: $0 --run-only"
elif [ "$RUN_ONLY" = true ]; then
    log "Analysis execution completed!"
    if [ "$USE_SCREEN" = true ]; then
        log "Check results: screen -r clustering_analysis"
    fi
    log "Results directory: output/clustering_results_phase1/"
else
    log "Complete pipeline executed successfully!"
    if [ "$USE_SCREEN" = true ]; then
        log "Monitor analysis: screen -r clustering_analysis"
    fi
    log "Results will be in: output/clustering_results_phase1/"
fi

log "Check $LOG_FILE for detailed logs"

# Performance summary
echo
log "Expected Results:"
log "  • Optimal k value for clustering"
log "  • 3D UMAP visualization" 
log "  • Cell cluster assignments (~22M cells)"
log "  • Comprehensive analysis plots"
log ""
log "Next steps for Vincent:"
log "  1. Review elbow_analysis.png for k validation"
log "  2. Examine umap_3d_clusters.png"  
log "  3. Analyze final_results.csv for cluster assignments" 