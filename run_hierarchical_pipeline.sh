#!/bin/bash
"""
Quick Launch Script for Hierarchical KNN + Leiden Clustering Pipeline
Runs both Phase 1 and Phase 2 with sensible defaults

Usage:
    bash run_hierarchical_pipeline.sh --npz-file features.npz [OPTIONS]
    
Examples:
    # Basic run with GPU acceleration
    bash run_hierarchical_pipeline.sh --npz-file combined_features.npz --gpu
    
    # Test run on 3 slides only
    bash run_hierarchical_pipeline.sh --npz-file data.npz --test-slides slide_001 slide_002 slide_003
    
    # High-resolution clustering
    bash run_hierarchical_pipeline.sh --npz-file data.npz --k1 50 --k2 60 --resolution 1.5

Copyright (c) 2024 Maxence PELLOUX
"""

set -e  # Exit on any error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

# Print colored output
print_header() {
    echo -e "${PURPLE}[PIPELINE]${NC} $1"
}

print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Default parameters
NPZ_FILE=""
OUTPUT_DIR="hierarchical_clustering_results"
K_NEIGHBORS_P1=30
K_NEIGHBORS_P2=40
LEIDEN_RESOLUTION=1.0
SAMPLES_PER_CLUSTER=50
GPU_MODE=false
TEST_SLIDES=""
SKIP_PHASE1=false
SKIP_PHASE2=false
CHUNK_SIZE_GB=8

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --npz-file)
            NPZ_FILE="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --k1|--k-neighbors-p1)
            K_NEIGHBORS_P1="$2"
            shift 2
            ;;
        --k2|--k-neighbors-p2)
            K_NEIGHBORS_P2="$2"
            shift 2
            ;;
        --resolution|--leiden-resolution)
            LEIDEN_RESOLUTION="$2"
            shift 2
            ;;
        --samples-per-cluster)
            SAMPLES_PER_CLUSTER="$2"
            shift 2
            ;;
        --chunk-size-gb)
            CHUNK_SIZE_GB="$2"
            shift 2
            ;;
        --gpu)
            GPU_MODE=true
            shift
            ;;
        --test-slides)
            # Read multiple slide names
            TEST_SLIDES=""
            shift
            while [[ $# -gt 0 ]] && [[ $1 != --* ]]; do
                TEST_SLIDES="$TEST_SLIDES $1"
                shift
            done
            ;;
        --skip-phase1)
            SKIP_PHASE1=true
            shift
            ;;
        --skip-phase2)
            SKIP_PHASE2=true
            shift
            ;;
        --help)
            echo "Hierarchical KNN + Leiden Clustering Pipeline Runner"
            echo ""
            echo "Usage: bash run_hierarchical_pipeline.sh --npz-file FILE [OPTIONS]"
            echo ""
            echo "Required:"
            echo "  --npz-file FILE              Input NPZ features file"
            echo ""
            echo "Optional:"
            echo "  --output-dir DIR             Output directory (default: hierarchical_clustering_results)"
            echo "  --k1, --k-neighbors-p1 N     Phase 1 KNN neighbors (default: 30)"
            echo "  --k2, --k-neighbors-p2 N     Phase 2 KNN neighbors (default: 40)"
            echo "  --resolution FLOAT           Leiden resolution (default: 1.0)"
            echo "  --samples-per-cluster N      Tiles per cluster (default: 50)"
            echo "  --chunk-size-gb FLOAT        Memory chunk size (default: 8)"
            echo "  --gpu                        Enable GPU acceleration"
            echo "  --test-slides SLIDE1 SLIDE2  Process only specific slides"
            echo "  --skip-phase1                Skip Phase 1 (use existing results)"
            echo "  --skip-phase2                Skip Phase 2 (Phase 1 only)"
            echo ""
            echo "Examples:"
            echo "  bash run_hierarchical_pipeline.sh --npz-file data.npz --gpu"
            echo "  bash run_hierarchical_pipeline.sh --npz-file data.npz --test-slides slide_001 slide_002"
            echo "  bash run_hierarchical_pipeline.sh --npz-file data.npz --k1 50 --resolution 1.5"
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Validation
if [ -z "$NPZ_FILE" ]; then
    print_error "NPZ file is required. Use --npz-file FILE"
    exit 1
fi

if [ ! -f "$NPZ_FILE" ]; then
    print_error "NPZ file not found: $NPZ_FILE"
    exit 1
fi

# Header
echo "======================================================================"
print_header "HIERARCHICAL KNN + LEIDEN CLUSTERING PIPELINE"
echo "======================================================================"
echo ""

print_status "Configuration:"
echo "  📂 NPZ file: $NPZ_FILE"
echo "  📁 Output directory: $OUTPUT_DIR"
echo "  🔗 Phase 1 K-neighbors: $K_NEIGHBORS_P1"
echo "  🔗 Phase 2 K-neighbors: $K_NEIGHBORS_P2"
echo "  🎯 Leiden resolution: $LEIDEN_RESOLUTION"
echo "  🎲 Samples per cluster: $SAMPLES_PER_CLUSTER"
echo "  💾 Chunk size: ${CHUNK_SIZE_GB}GB"
echo "  🚀 GPU mode: $GPU_MODE"
if [ -n "$TEST_SLIDES" ]; then
    echo "  🧪 Test slides:$TEST_SLIDES"
fi
echo ""

# Check if scripts exist
required_scripts=(
    "lambda_KNNLeiden_clustering_per_slide.py"
    "lambda_KNNLeiden_clustering_global.py"
)

for script in "${required_scripts[@]}"; do
    if [ ! -f "$script" ]; then
        print_error "Required script not found: $script"
        print_error "Make sure you're in the correct project directory"
        exit 1
    fi
done

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Phase 1: Per-slide clustering
if [ "$SKIP_PHASE1" = false ]; then
    print_header "PHASE 1: PER-SLIDE CLUSTERING"
    echo "======================================================================"
    
    phase1_cmd="python lambda_KNNLeiden_clustering_per_slide.py \
        --npz-file $NPZ_FILE \
        --k-neighbors $K_NEIGHBORS_P1 \
        --leiden-resolution $LEIDEN_RESOLUTION \
        --samples-per-cluster $SAMPLES_PER_CLUSTER \
        --output-dir ${OUTPUT_DIR}/phase1_results \
        --chunk-size-gb $CHUNK_SIZE_GB"
    
    if [ "$GPU_MODE" = true ]; then
        phase1_cmd="$phase1_cmd --gpu-mode"
    fi
    
    if [ -n "$TEST_SLIDES" ]; then
        phase1_cmd="$phase1_cmd --slides-subset$TEST_SLIDES"
    fi
    
    print_status "Running Phase 1 command:"
    echo "  $phase1_cmd"
    echo ""
    
    # Run Phase 1
    eval $phase1_cmd
    
    if [ $? -eq 0 ]; then
        print_success "Phase 1 completed successfully!"
    else
        print_error "Phase 1 failed!"
        exit 1
    fi
    
else
    print_warning "Skipping Phase 1 (using existing results)"
fi

# Check if Phase 1 results exist
phase1_dir="${OUTPUT_DIR}/phase1_results"
if [ ! -d "$phase1_dir" ]; then
    print_error "Phase 1 results not found: $phase1_dir"
    print_error "Run Phase 1 first or check the output directory"
    exit 1
fi

# Phase 2: Global consolidation
if [ "$SKIP_PHASE2" = false ]; then
    echo ""
    print_header "PHASE 2: GLOBAL CONSOLIDATION"
    echo "======================================================================"
    
    phase2_cmd="python lambda_KNNLeiden_clustering_global.py \
        --phase1-dir $phase1_dir \
        --k-neighbors $K_NEIGHBORS_P2 \
        --leiden-resolution $LEIDEN_RESOLUTION \
        --output-dir ${OUTPUT_DIR}/phase2_results \
        --create-map-structure"
    
    if [ "$GPU_MODE" = true ]; then
        phase2_cmd="$phase2_cmd --gpu-mode"
    fi
    
    print_status "Running Phase 2 command:"
    echo "  $phase2_cmd"
    echo ""
    
    # Run Phase 2
    eval $phase2_cmd
    
    if [ $? -eq 0 ]; then
        print_success "Phase 2 completed successfully!"
    else
        print_error "Phase 2 failed!"
        exit 1
    fi
    
else
    print_warning "Skipping Phase 2 (Phase 1 only)"
fi

# Final summary
echo ""
echo "======================================================================"
print_success "HIERARCHICAL CLUSTERING PIPELINE COMPLETED!"
echo "======================================================================"
echo ""

# Check results
phase1_metadata="${OUTPUT_DIR}/phase1_results/phase1_metadata.json"
phase2_results="${OUTPUT_DIR}/phase2_results/final_clusters.csv"

if [ -f "$phase1_metadata" ]; then
    # Extract Phase 1 statistics using Python
    python3 -c "
import json
try:
    with open('$phase1_metadata', 'r') as f:
        meta = json.load(f)
    print('📊 Phase 1 Results:')
    print(f'   • Slides processed: {meta[\"results_summary\"][\"successful_slides\"]}')
    print(f'   • Total local clusters: {meta[\"results_summary\"][\"total_clusters_found\"]:,}')
    print(f'   • Sampled tiles: {meta[\"results_summary\"][\"total_sampled_tiles\"]:,}')
    print(f'   • Processing time: {meta[\"total_processing_time\"]/60:.1f} minutes')
except Exception as e:
    print(f'⚠️  Could not read Phase 1 metadata: {e}')
"
fi

if [ -f "$phase2_results" ]; then
    # Extract Phase 2 statistics
    python3 -c "
import pandas as pd
try:
    df = pd.read_csv('$phase2_results')
    n_global_clusters = df['global_cluster_id'].nunique()
    n_tiles = len(df)
    n_slides = df['slide_name'].nunique()
    print('📊 Phase 2 Results:')
    print(f'   • Global clusters: {n_global_clusters:,}')
    print(f'   • Total tiles: {n_tiles:,}')
    print(f'   • Slides represented: {n_slides}')
    print(f'   • Granularity improvement: {n_global_clusters/40:.1f}x vs K=40')
except Exception as e:
    print(f'⚠️  Could not read Phase 2 results: {e}')
"
fi

echo ""
print_status "Output structure:"
echo "  📁 ${OUTPUT_DIR}/"
echo "     ├── phase1_results/              # Per-slide clustering results"
echo "     │   ├── slide_*/                 # Individual slide results"
echo "     │   ├── phase1_metadata.json     # Phase 1 statistics"
echo "     │   └── sampled_tiles_index.csv  # All sampled tiles"
if [ "$SKIP_PHASE2" = false ]; then
    echo "     └── phase2_results/              # Global consolidation results"
    echo "         ├── final_clusters.csv       # 🎯 MAIN RESULT"
    echo "         ├── cluster_mapping.csv      # Local → global mapping"
    echo "         ├── global_cluster_centers.csv"
    echo "         ├── map_structure.json       # David Knapp integration"
    echo "         └── visualizations/"
fi

echo ""
print_status "Next steps:"
if [ "$SKIP_PHASE2" = false ]; then
    echo "  1. Analyze results: ${OUTPUT_DIR}/phase2_results/final_clusters.csv"
    echo "  2. Run diagnostic analysis:"
    echo "     python cluster_diagnostic_analysis.py --clustering-results ${OUTPUT_DIR}/phase2_results/final_clusters.csv"
    echo "  3. Run survival analysis:"
    echo "     python survival_clustering_analysis_simplified.py --clustering-results ${OUTPUT_DIR}/phase2_results/final_clusters.csv"
else
    echo "  1. Run Phase 2: bash run_hierarchical_pipeline.sh --npz-file $NPZ_FILE --skip-phase1"
    echo "  2. Analyze Phase 1 results in: ${OUTPUT_DIR}/phase1_results/"
fi

echo ""
print_success "Hierarchical clustering completed! 🧬" 