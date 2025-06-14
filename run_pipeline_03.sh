#!/bin/bash

# =============================================================================
# PANK Thesis Project - Feature Extraction Pipeline
# Copyright (c) 2024 Maxence PELLOUX
# All rights reserved.
#
# This script automates the feature extraction pipeline using the UNI2-h model
# from HuggingFace for processing image tiles.
# =============================================================================

# =============================================================================
# Help Function
# =============================================================================
show_help() {
    echo -e "\033[1;35mUsage: $0 [OPTIONS]\033[0m"
    echo
    echo "Processing Modes:"
    echo "  Mode 1: Directory-based processing (original)"
    echo "  Mode 2: QuPath project-based processing (new)"
    echo
    echo "Mode 1 Options (Directory-based):"
    echo "  -i, --images PATH     Directory containing image tiles"
    echo "  -o, --output PATH     Output CSV file path (default: output_embeddings.csv)"
    echo
    echo "Mode 2 Options (QuPath project-based):"
    echo "  -p, --project PATH    Path to QuPath project directory"
    echo "  -o, --output PATH     Output directory for feature files"
    echo "  --per-slide           Create one file per slide (default)"
    echo "  --per-project         Create one file per project"
    echo
    echo "Common Options:"
    echo "  -t, --token TOKEN     HuggingFace API token"
    echo "  -b, --batch SIZE      Batch size for processing (default: 32)"
    echo "  -w, --workers NUM     Number of worker processes (default: 4)"
    echo "  -h, --help           Show this help message"
    echo
    echo "Examples:"
    echo "  # Directory mode (original)"
    echo "  $0 -i /path/to/images -o embeddings.csv -t your_hf_token"
    echo
    echo "  # QuPath project mode (per-slide files)"
    echo "  $0 -p QuPath_MP_PDAC100 -o features_output -t your_hf_token"
    echo
    echo "  # QuPath project mode (single project file)"
    echo "  $0 -p QuPath_MP_PDAC100 -o features_output -t your_hf_token --per-project"
    echo
    echo "Note: Either image directory (-i) OR project path (-p) is required, along with HuggingFace token."
    exit 1
}

# =============================================================================
# Logging Configuration
# =============================================================================
# Create timestamp for unique log files
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/feature_extraction_${TIMESTAMP}.log"
ERROR_LOG="${LOG_DIR}/feature_extraction_${TIMESTAMP}_error.log"

# Create logs directory if it doesn't exist
mkdir -p "$LOG_DIR"

# =============================================================================
# Logging Functions
# =============================================================================
# Function to log normal messages with timestamp and terminal output
log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;32m$1\033[0m" | tee -a "$LOG_FILE"
}

# Function to log error messages with timestamp and terminal output
error_log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;31mERROR: $1\033[0m" | tee -a "$LOG_FILE" "$ERROR_LOG"
}

# Function to log warning messages with timestamp and terminal output
warn_log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;33mWARNING: $1\033[0m" | tee -a "$LOG_FILE"
}

# =============================================================================
# QuPath Project Functions
# =============================================================================
# Function to extract slide names from QuPath project
extract_slides_from_qupath_project() {
    local project_path="$1"
    local data_dir="${project_path}/data"
    
    if [ ! -d "$data_dir" ]; then
        error_log "QuPath project data directory not found: $data_dir"
        return 1
    fi
    
    local slides=()
    
    # Iterate through numbered subdirectories
    for subdir in "$data_dir"/*; do
        if [ -d "$subdir" ] && [[ $(basename "$subdir") =~ ^[0-9]+$ ]]; then
            local server_json="$subdir/server.json"
            
            if [ -f "$server_json" ]; then
                # Extract image name from server.json
                local image_name=$(python3 -c "
import json, sys
from pathlib import Path
from urllib.parse import urlparse

try:
    with open('$server_json', 'r') as f:
        data = json.load(f)
    
    uri = data.get('builder', {}).get('uri', '')
    if uri.startswith('file:'):
        parsed_uri = urlparse(uri)
        file_path = Path(parsed_uri.path)
        slide_name = file_path.stem
        print(slide_name)
    else:
        print('')
except Exception as e:
    print('', file=sys.stderr)
" 2>/dev/null)
                
                if [ -n "$image_name" ]; then
                    slides+=("$image_name")
                    log "Found slide: $image_name"
                fi
            fi
        fi
    done
    
    printf '%s\n' "${slides[@]}"
}

# Function to find tiles for a specific slide
find_slide_tiles() {
    local tiles_dir="$1"
    local slide_name="$2"
    local temp_dir="$3"
    
    log "Looking for tiles matching slide: $slide_name"
    
    # Create temporary directory for this slide's tiles
    local slide_tiles_dir="$temp_dir/$slide_name"
    mkdir -p "$slide_tiles_dir"
    
    local tile_count=0
    
    # Find all tile directories that might belong to this slide
    for tile_dir in "$tiles_dir"/*; do
        if [ -d "$tile_dir" ]; then
            local dir_name=$(basename "$tile_dir")
            
            # Check if directory name contains slide identifier
            if [[ "$dir_name" == *"$slide_name"* ]] || [[ "$slide_name" == *"${dir_name#*-}"* ]]; then
                log "  Found matching tile directory: $dir_name"
                
                # Create symlinks to all tiles in this directory
                for tile_file in "$tile_dir"/*.{jpg,jpeg,png} 2>/dev/null; do
                    if [ -f "$tile_file" ]; then
                        local tile_basename=$(basename "$tile_file")
                        ln -sf "$(realpath "$tile_file")" "$slide_tiles_dir/$tile_basename"
                        ((tile_count++))
                    fi
                done
            fi
        fi
    done
    
    log "  Found $tile_count tiles for slide $slide_name"
    echo "$slide_tiles_dir"
}

# Redirect all output to log files while maintaining terminal output
exec 1> >(tee -a "$LOG_FILE")
exec 2> >(tee -a "$LOG_FILE" "$ERROR_LOG" >&2)

# =============================================================================
# Command Line Argument Parsing
# =============================================================================
# Initialize variables with defaults
IMAGE_DIR=""
PROJECT_PATH=""
OUTPUT_PATH="output_embeddings.csv"
HF_TOKEN=""
BATCH_SIZE=32
NUM_WORKERS=4
PER_SLIDE=true  # Default to per-slide for project mode

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -i|--images)
            IMAGE_DIR="$2"
            shift 2
            ;;
        -p|--project)
            PROJECT_PATH="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_PATH="$2"
            shift 2
            ;;
        -t|--token)
            HF_TOKEN="$2"
            shift 2
            ;;
        -b|--batch)
            BATCH_SIZE="$2"
            shift 2
            ;;
        -w|--workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --per-slide)
            PER_SLIDE=true
            shift
            ;;
        --per-project)
            PER_SLIDE=false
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

# Validate required arguments
if [ -z "$HF_TOKEN" ]; then
    error_log "HuggingFace token is required"
    show_help
fi

# Check that exactly one processing mode is specified
mode_count=0
[ -n "$IMAGE_DIR" ] && ((mode_count++))
[ -n "$PROJECT_PATH" ] && ((mode_count++))

if [ "$mode_count" -ne 1 ]; then
    error_log "Please specify exactly one processing mode: --images OR --project"
    show_help
fi

# Determine processing mode
if [ -n "$IMAGE_DIR" ]; then
    PROCESSING_MODE="directory"
else
    PROCESSING_MODE="project"
fi

# =============================================================================
# Pipeline Initialization
# =============================================================================
# Clear screen and show welcome message
clear
echo -e "\033[1;35m===============================================\033[0m"
echo -e "\033[1;35m     PANK Thesis Project - Feature Extraction  \033[0m"
echo -e "\033[1;35m===============================================\033[0m"
echo

# Log start of pipeline with configuration details
log "Starting feature extraction pipeline"
log "Processing mode: $PROCESSING_MODE"

if [ "$PROCESSING_MODE" = "directory" ]; then
    log "Image directory: $IMAGE_DIR"
    log "Output file: $OUTPUT_PATH"
else
    log "QuPath project: $PROJECT_PATH"
    log "Output directory: $OUTPUT_PATH"
    if [ "$PER_SLIDE" = true ]; then
        log "Output mode: One file per slide"
    else
        log "Output mode: One file per project"
    fi
fi

log "Batch size: $BATCH_SIZE"
log "Number of workers: $NUM_WORKERS"
echo

# =============================================================================
# Environment Validation
# =============================================================================
# Check if Python environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    warn_log "No virtual environment detected. Make sure you have all required packages installed."
fi

# Check if CUDA is available
if command -v nvidia-smi &> /dev/null; then
    log "CUDA is available on this system"
    nvidia-smi | grep "NVIDIA" | head -n 1
else
    warn_log "CUDA not detected. The script will run on CPU which may be slow."
fi

# =============================================================================
# Mode-Specific Processing
# =============================================================================

if [ "$PROCESSING_MODE" = "directory" ]; then
    # =============================================================================
    # Directory Mode (Original Logic)
    # =============================================================================
    
    # Check if image directory exists and contains files
    if [ ! -d "$IMAGE_DIR" ]; then
        error_log "Image directory not found: $IMAGE_DIR"
        exit 1
    fi

    image_count=$(find "$IMAGE_DIR" -type f \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) | wc -l)
    if [ "$image_count" -eq 0 ]; then
        error_log "No image files found in $IMAGE_DIR"
        exit 1
    fi

    log "Found $image_count images to process"
    echo

    # Main Pipeline Execution
    log "Starting feature extraction..."
    if python 03_uni2_feature_extraction_NEW2.py \
        --image_dir "$IMAGE_DIR" \
        --output_csv "$OUTPUT_PATH" \
        --batch_size "$BATCH_SIZE" \
        --num_workers "$NUM_WORKERS" \
        --hf_token "$HF_TOKEN"; then
        
        log "Feature extraction completed successfully"
        log "Output saved to: $OUTPUT_PATH"
    else
        error_log "Feature extraction failed"
        exit 1
    fi

else
    # =============================================================================
    # QuPath Project Mode (New Logic)
    # =============================================================================
    
    # Normalize project path
    if [ -d "$PROJECT_PATH" ]; then
        if [ -f "$PROJECT_PATH/project.qpproj" ]; then
            PROJECT_PATH="$PROJECT_PATH"
        else
            error_log "QuPath project file not found in: $PROJECT_PATH"
            exit 1
        fi
    elif [[ "$PROJECT_PATH" == *.qpproj ]]; then
        PROJECT_PATH=$(dirname "$PROJECT_PATH")
    else
        error_log "Invalid project path: $PROJECT_PATH"
        exit 1
    fi

    # Create output directory
    mkdir -p "$OUTPUT_PATH"

    # Extract slides from QuPath project
    log "Extracting slide information from QuPath project..."
    slides=($(extract_slides_from_qupath_project "$PROJECT_PATH"))

    if [ ${#slides[@]} -eq 0 ]; then
        error_log "No slides found in QuPath project"
        exit 1
    fi

    log "Found ${#slides[@]} slides in project:"
    for slide in "${slides[@]}"; do
        log "  - $slide"
    done

    # Create temporary directory for processing
    TEMP_DIR=$(mktemp -d)
    trap "rm -rf $TEMP_DIR" EXIT

    # Determine tiles directory
    TILES_DIR="output/tiles"
    if [ ! -d "$TILES_DIR" ]; then
        error_log "Tiles directory not found: $TILES_DIR"
        exit 1
    fi

    project_name=$(basename "$PROJECT_PATH")

    if [ "$PER_SLIDE" = false ]; then
        # Process all slides together into one file
        log "Processing all slides into single project file..."
        
        all_tiles_dir="$TEMP_DIR/all_slides"
        mkdir -p "$all_tiles_dir"
        
        for slide in "${slides[@]}"; do
            slide_tiles_dir=$(find_slide_tiles "$TILES_DIR" "$slide" "$TEMP_DIR")
            
            # Copy symlinks to combined directory
            if [ -d "$slide_tiles_dir" ] && [ "$(ls -A "$slide_tiles_dir" 2>/dev/null)" ]; then
                cp -rs "$slide_tiles_dir"/* "$all_tiles_dir/" 2>/dev/null || true
            fi
        done
        
        output_file="$OUTPUT_PATH/${project_name}_features.csv"
        
        log "Running feature extraction for entire project..."
        if python 03_uni2_feature_extraction_NEW2.py \
            --image_dir "$all_tiles_dir" \
            --output_csv "$output_file" \
            --batch_size "$BATCH_SIZE" \
            --num_workers "$NUM_WORKERS" \
            --hf_token "$HF_TOKEN"; then
            
            log "Project features saved to: $output_file"
        else
            error_log "Feature extraction failed for project"
            exit 1
        fi
        
    else
        # Process each slide separately
        log "Processing slides individually..."
        
        successful_slides=0
        failed_slides=0
        
        for slide in "${slides[@]}"; do
            log "Processing slide: $slide"
            
            # Find tiles for this slide
            slide_tiles_dir=$(find_slide_tiles "$TILES_DIR" "$slide" "$TEMP_DIR")
            
            # Check if we found any tiles
            if [ ! -d "$slide_tiles_dir" ] || [ -z "$(ls -A "$slide_tiles_dir" 2>/dev/null)" ]; then
                error_log "No tiles found for slide: $slide"
                ((failed_slides++))
                continue
            fi
            
            # Count tiles
            tile_count=$(find "$slide_tiles_dir" -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" | wc -l)
            log "  Processing $tile_count tiles"
            
            # Run feature extraction
            output_file="$OUTPUT_PATH/${project_name}_${slide}_features.csv"
            
            if python 03_uni2_feature_extraction_NEW2.py \
                --image_dir "$slide_tiles_dir" \
                --output_csv "$output_file" \
                --batch_size "$BATCH_SIZE" \
                --num_workers "$NUM_WORKERS" \
                --hf_token "$HF_TOKEN"; then
                
                log "  Slide features saved to: $output_file"
                ((successful_slides++))
            else
                error_log "  Feature extraction failed for slide: $slide"
                ((failed_slides++))
            fi
            
            # Clean up slide temp directory
            rm -rf "$slide_tiles_dir"
        done
        
        log "=== PROCESSING SUMMARY ==="
        log "Successful slides: $successful_slides"
        log "Failed slides: $failed_slides"
    fi
fi

# =============================================================================
# Pipeline Completion
# =============================================================================
echo
echo -e "\033[1;32m===============================================\033[0m"
echo -e "\033[1;32m           Pipeline Execution Complete         \033[0m"
echo -e "\033[1;32m===============================================\033[0m"
log "Pipeline execution completed"
log "Check $LOG_FILE for detailed logs"
log "Check $ERROR_LOG for error logs" 