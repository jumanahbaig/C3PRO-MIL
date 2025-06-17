#!/bin/bash

# =============================================================================
# PANK Thesis Project - Feature Extraction Pipeline (FIXED VERSION)
# Copyright (c) 2024 Maxence PELLOUX
# All rights reserved.
#
# This script automates the feature extraction pipeline using the UNI2-h model
# with PROPER slide-to-project isolation to prevent cross-contamination.
# =============================================================================

# =============================================================================
# Help Function
# =============================================================================
show_help() {
    echo -e "\033[1;35mUsage: $0 [OPTIONS]\033[0m"
    echo
    echo "FIXED Feature Extraction Pipeline with Project Isolation"
    echo
    echo "Mode Options:"
    echo "  -p, --project PATH    Path to QuPath project directory"
    echo "  -o, --output PATH     Output directory for feature files (default: output/features)"
    echo "  -t, --token TOKEN     HuggingFace API token"
    echo "  -b, --batch SIZE      Batch size for processing (default: 128)"
    echo "  --optimized          Use RTX 6000 Ada optimized script"
    echo "  --force              Process all slides, skip existing checks"
    echo "  -h, --help           Show this help message"
    echo
    echo "Example:"
    echo "  $0 -p ../QuPath_MP_PDAC100 -t your_hf_token"
    echo
    echo "KEY IMPROVEMENTS:"
    echo "  ✓ Perfect project isolation - no cross-contamination"
    echo "  ✓ Exact slide name matching from server.json files"
    echo "  ✓ Automatic detection of already processed slides"
    exit 1
}

# =============================================================================
# Logging Configuration
# =============================================================================
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/feature_extraction_FIXED_${TIMESTAMP}.log"
ERROR_LOG="${LOG_DIR}/feature_extraction_FIXED_${TIMESTAMP}_error.log"

mkdir -p "$LOG_DIR"

# =============================================================================
# Logging Functions
# =============================================================================
log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;32m$1\033[0m" | tee -a "$LOG_FILE"
}

error_log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;31mERROR: $1\033[0m" | tee -a "$LOG_FILE" "$ERROR_LOG"
}

warn_log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;33mWARNING: $1\033[0m" | tee -a "$LOG_FILE"
}

# =============================================================================
# QuPath Project Functions (FIXED)
# =============================================================================

# Extract slide names from QuPath project with EXACT matching
extract_slides_from_qupath_project() {
    local project_path="$1"
    local data_dir="${project_path}/data"
    
    if [ ! -d "$data_dir" ]; then
        error_log "QuPath project data directory not found: $data_dir"
        return 1
    fi
    
    local slides=()
    
    for subdir in "$data_dir"/*; do
        if [ -d "$subdir" ] && [[ $(basename "$subdir") =~ ^[0-9]+$ ]]; then
            local server_json="$subdir/server.json"
            
            if [ -f "$server_json" ]; then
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
                
                if [ -n "$image_name" ] && [[ "$image_name" =~ ^[0-9A-Za-z_-]+$ ]]; then
                    slides+=("$image_name")
                fi
            fi
        fi
    done
    
    printf '%s\n' "${slides[@]}"
}

# Find tiles for specific slide with EXACT matching (prevents cross-contamination)
find_slide_tiles_exact() {
    local tiles_dir="$1"
    local slide_name="$2"
    local temp_dir="$3"
    
    local slide_tiles_list="$temp_dir/${slide_name}_tiles.txt"
    > "$slide_tiles_list"
    
    local tile_count=0
    local matched_dirs=0
    
    # CRITICAL: Use EXACT matching only - directory name must exactly equal slide name
    for tile_dir in "$tiles_dir"/*; do
        if [ -d "$tile_dir" ]; then
            local dir_name=$(basename "$tile_dir")
            
            # EXACT MATCH ONLY - prevents cross-contamination
            if [[ "$dir_name" == "$slide_name" ]]; then
                ((matched_dirs++))
                
                for search_dir in "$tile_dir" "$tile_dir/all_cells"; do
                    if [ -d "$search_dir" ]; then
                        while IFS= read -r -d '' tile_file; do
                            if [ -f "$tile_file" ]; then
                                echo "$tile_file" >> "$slide_tiles_list"
                                ((tile_count++))
                            fi
                        done < <(find "$search_dir" -maxdepth 1 \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) -print0 2>/dev/null)
                    fi
                done
            fi
        fi
    done
    
    echo "$slide_tiles_list:$tile_count:$matched_dirs"
}

# Check if slide already processed
check_slide_processed() {
    local slide_name="$1"
    local project_name="$2"
    
    local feature_file="output/features/${project_name}/${slide_name}_features.csv"
    
    if [ -f "$feature_file" ]; then
        return 0  # Already processed
    else
        return 1  # Not processed
    fi
}

# =============================================================================
# Command Line Argument Parsing
# =============================================================================
PROJECT_PATH=""
OUTPUT_PATH="output/features"
HF_TOKEN=""
BATCH_SIZE=128
OPTIMIZED=false
FORCE=false

while [[ $# -gt 0 ]]; do
    case $1 in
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
        --optimized)
            OPTIMIZED=true
            shift
            ;;
        --force)
            FORCE=true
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

# Validate arguments
if [ -z "$HF_TOKEN" ] || [ -z "$PROJECT_PATH" ]; then
    error_log "Both HuggingFace token and project path are required"
    show_help
fi

# Main processing
clear
echo -e "\033[1;35m===============================================\033[0m"
echo -e "\033[1;35m   FIXED Feature Extraction Pipeline (v2.0)   \033[0m"
echo -e "\033[1;35m===============================================\033[0m"
echo

project_name=$(basename "$PROJECT_PATH")
log "Processing project: $project_name"

# Extract slides from QuPath project
log "Extracting slide information from QuPath project..."
mapfile -t slides < <(extract_slides_from_qupath_project "$PROJECT_PATH")

if [ ${#slides[@]} -eq 0 ]; then
    error_log "No slides found in QuPath project"
    exit 1
fi

log "Found ${#slides[@]} slides in project"

# Setup
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

TILES_DIR="output/tiles"
if [ ! -d "$TILES_DIR" ]; then
    error_log "Tiles directory not found: $TILES_DIR"
    exit 1
fi

PROJECT_OUTPUT_DIR="$OUTPUT_PATH/$project_name"
mkdir -p "$PROJECT_OUTPUT_DIR"
log "Output directory: $PROJECT_OUTPUT_DIR"

# Process slides with EXACT matching
log "Processing slides with EXACT matching (prevents cross-contamination)..."

successful_slides=0
failed_slides=0
missing_slides=0
skipped_slides=0

for slide in "${slides[@]}"; do
    log "Processing slide: $slide"
    
    # Check if already processed
    if [ "$FORCE" = false ] && check_slide_processed "$slide" "$project_name"; then
        log "  SKIPPED: Already processed"
        ((skipped_slides++))
        continue
    fi
    
    # Find tiles using EXACT matching
    slide_info=$(find_slide_tiles_exact "$TILES_DIR" "$slide" "$TEMP_DIR")
    IFS=':' read -r slide_tiles_list tile_count matched_dirs <<< "$slide_info"
    
    # Validate numbers
    if [[ ! "$tile_count" =~ ^[0-9]+$ ]]; then tile_count=0; fi
    if [[ ! "$matched_dirs" =~ ^[0-9]+$ ]]; then matched_dirs=0; fi
    
    log "  Found $matched_dirs directories with $tile_count tiles"
    
    if [ "$tile_count" -eq 0 ]; then
        log "  MISSING: No tiles found for this slide"
        ((missing_slides++))
        continue
    fi
    
    # Process the slide
    output_file="$PROJECT_OUTPUT_DIR/${slide}_features.csv"
    
    # Select script
    if [ "$OPTIMIZED" = true ]; then
        PYTHON_SCRIPT="03_uni2_feature_extraction_OPTIMIZED.py"
    else
        PYTHON_SCRIPT="03_uni2_feature_extraction_NEW2.py"
    fi
    
    if python "$PYTHON_SCRIPT" \
        --image_list "$slide_tiles_list" \
        --output_csv "$output_file" \
        --batch_size "$BATCH_SIZE" \
        --num_workers 8 \
        --hf_token "$HF_TOKEN"; then
        
        log "  ✅ SUCCESS: Feature extraction completed"
        ((successful_slides++))
    else
        error_log "  ❌ FAILED: Feature extraction failed"
        ((failed_slides++))
    fi
    
    rm -f "$slide_tiles_list"
done

# Summary
echo
log "=== PROCESSING SUMMARY ==="
log "Project: $project_name"
log "Total slides: ${#slides[@]}"
log "Successfully processed: $successful_slides"
log "Already processed (skipped): $skipped_slides"
log "Missing from tiling: $missing_slides"
log "Processing failures: $failed_slides"

completion_rate=$(( (successful_slides * 100) / ${#slides[@]} ))
log "Completion rate: $completion_rate%"

echo
echo -e "\033[1;32m===============================================\033[0m"
echo -e "\033[1;32m      FIXED Pipeline Execution Complete       \033[0m"
echo -e "\033[1;32m===============================================\033[0m"
log "Pipeline completed successfully"
log "Output directory: $PROJECT_OUTPUT_DIR" 