#!/bin/bash

# =============================================================================
# Cherry-Picked Slides Clustering Analysis
# Copyright (c) 2024 Maxence PELLOUX
# 
# This script runs clustering analysis on 16 manually selected slides
# from the PDAC100 dataset for focused analysis.
# =============================================================================

set -e  # Exit on any error

# =============================================================================
# Configuration
# =============================================================================
ENV_NAME="gpu_clustering"
SCRIPT_NAME="05_clustering_analysis_cherry_picked.py"
LOG_DIR="logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/cherry_picked_clustering_${TIMESTAMP}.log"

mkdir -p "$LOG_DIR"

# =============================================================================
# Logging Functions
# =============================================================================
log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;32m$1\033[0m" | tee -a "$LOG_FILE"
}

error_log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;31mERROR: $1\033[0m" | tee -a "$LOG_FILE"
}

# =============================================================================
# Help Function
# =============================================================================
show_help() {
    echo -e "\033[1;35mUsage: $0 [OPTIONS]\033[0m"
    echo
    echo "Cherry-Picked Slides Clustering Analysis"
    echo "Runs clustering on 16 manually selected slides from PDAC100"
    echo
    echo "Options:"
    echo "  -h, --help           Show this help message"
    echo
    echo "Cherry-picked slides (16 total):"
    echo "  22HI056326-1-A01-7, 22HI055605-1-A02-1, 22HI054435-1-A01-2"
    echo "  22HI055607-1-A01-1, 22HI054597-1-A02-9, 22HI054896-1-A01-4"
    echo "  22HI056822-1-A01-1, 22HI056822-1-A02-1, 22HI055972-1-A02-1"
    echo "  22HI056639-1-A02-6, 22HI055972-1-A01-9, 22HI056821-1-A01-6"
    echo "  22HI054954-1-A02-4, 22HI055808-1-A01-13, 22HI055422-2-B01-1"
    echo "  22HI055423-1-A01-1"
    echo
    echo "Expected processing time: 5-15 minutes"
    echo
    exit 1
}

# =============================================================================
# Command Line Argument Parsing
# =============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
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
echo -e "\033[1;35m========================================================\033[0m"
echo -e "\033[1;35m    Cherry-Picked Slides Clustering Analysis (16 slides)\033[0m"
echo -e "\033[1;35m========================================================\033[0m"
echo

log "Starting cherry-picked clustering analysis"
log "Target slides: 16 manually selected from PDAC100"
log "Environment: $ENV_NAME"

# =============================================================================
# Environment Check
# =============================================================================
check_environment() {
    log "Checking environment setup..."
    
    # Check if conda environment exists
    if ! conda env list | grep -q "^${ENV_NAME} "; then
        error_log "Environment $ENV_NAME not found!"
        echo "Please run the main pipeline setup first:"
        echo "  ./run_pipeline_05_clustering_analysis.sh --setup-only"
        exit 1
    fi
    
    log "Environment $ENV_NAME found"
    
    # Check if clustering script exists
    if [ ! -f "$SCRIPT_NAME" ]; then
        error_log "Clustering script not found: $SCRIPT_NAME"
        exit 1
    fi
    
    log "Script $SCRIPT_NAME found"
    
    # Check if features directory exists
    FEATURES_DIR="/u/trinhvq/Documents/maxencepelloux/HE/THESIS_PANK_DEV/output/features/QuPath_MP_PDAC100"
    if [ ! -d "$FEATURES_DIR" ]; then
        error_log "Features directory not found: $FEATURES_DIR"
        echo "Please ensure the PDAC100 features have been extracted first"
        exit 1
    fi
    
    log "Features directory found: $FEATURES_DIR"
}

# =============================================================================
# Analysis Execution
# =============================================================================
run_cherry_picked_analysis() {
    log "Starting cherry-picked clustering analysis..."
    log "Real-time output will be visible..."
    
    # Initialize conda for bash
    eval "$(conda shell.bash hook)"
    
    # Activate environment and run Python script
    conda activate ${ENV_NAME}
    
    # Force Python to use unbuffered output for real-time display
    PYTHONUNBUFFERED=1 python -u "$SCRIPT_NAME" 2>&1 | tee -a "$LOG_FILE"
    
    # Check exit status
    if [ ${PIPESTATUS[0]} -eq 0 ]; then
        log "Cherry-picked analysis completed successfully!"
    else
        error_log "Analysis failed! Check logs for details."
        exit 1
    fi
    
    # Deactivate environment
    conda deactivate
}

# =============================================================================
# Main Execution
# =============================================================================
check_environment
run_cherry_picked_analysis

# =============================================================================
# Completion Summary
# =============================================================================
echo
echo -e "\033[1;32m========================================================\033[0m"
echo -e "\033[1;32m          Cherry-Picked Analysis Complete            \033[0m"
echo -e "\033[1;32m========================================================\033[0m"

log "Cherry-picked clustering analysis completed!"
log "Results directory: output/clustering_results_cherry_picked/"
log "Check $LOG_FILE for detailed logs"

echo
log "Generated outputs:"
log "  • elbow_analysis.png - Optimal k determination"
log "  • umap_3d_clusters.png - 3D cluster visualization"
log "  • per_slide_analysis.png - Per-slide distributions"
log "  • final_results.csv - Complete cell assignments"
log "  • analysis_summary.json - Execution summary"

echo
log "Next steps:"
log "  1. Review elbow_analysis.png for k validation"
log "  2. Examine umap_3d_clusters.png for cluster visualization"
log "  3. Check per_slide_analysis.png for slide-specific patterns"
log "  4. Analyze final_results.csv for detailed assignments" 