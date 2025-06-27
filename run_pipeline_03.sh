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
    echo "  -b, --batch SIZE      Batch size for processing (default: 128, optimized for RTX 6000)"
    echo "  -w, --workers NUM     Number of worker processes (default: 8, optimized for server)"
    echo "  --optimized          Use RTX 6000 Ada optimized script (recommended for high-end GPUs)"
    echo "  -h, --help           Show this help message"
    echo
    echo "Examples:"
    echo "  # Directory mode (original)"
    echo "  $0 -i /path/to/images -o embeddings.csv -t your_hf_token"
    echo
    echo "  # QuPath project mode (per-slide files)"
    echo "  $0 -p QuPath_MP_PDAC100 -o features_output -t your_hf_token"
    echo "  # Creates: output/features/QuPath_MP_PDAC100/slide1_features.csv"
    echo "  #          output/features/QuPath_MP_PDAC100/slide2_features.csv"
    echo
    echo "  # QuPath project mode (single project file)"
    echo "  $0 -p QuPath_MP_PDAC100 -o features_output -t your_hf_token --per-project"
    echo "  # Creates: output/features/QuPath_MP_PDAC100/features.csv"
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
# Function to check if a slide already has features extracted
check_slide_processed() {
    local slide_name="$1"
    local project_name="$2"
    
    # Check if feature file exists for this slide in the correct project directory
    local feature_file="output/features/${project_name}/${slide_name}_features.csv"
    
    if [ -f "$feature_file" ]; then
        return 0  # Already processed
    else
        return 1  # Not processed
    fi
}

# Function to extract slide names from QuPath project
extract_slides_from_qupath_project() {
    local project_path="$1"
    local data_dir="${project_path}/data"
    
    if [ ! -d "$data_dir" ]; then
        echo "ERROR: QuPath project data directory not found: $data_dir" >&2
        return 1
    fi
    
    local slides=()
    
    # Iterate through numbered subdirectories
    for subdir in "$data_dir"/*; do
        if [ -d "$subdir" ] && [[ $(basename "$subdir") =~ ^[0-9]+$ ]]; then
            local server_json="$subdir/server.json"
            
            if [ -f "$server_json" ]; then
                # Extract image name from server.json - output only the slide name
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
                
                # Only add valid slide names (no empty strings, no log fragments)
                if [ -n "$image_name" ] && [[ "$image_name" =~ ^[0-9A-Za-z_-]+$ ]]; then
                    slides+=("$image_name")
                    echo "Found slide: $image_name" >&2
                fi
            fi
        fi
    done
    
    # Output only the slide names, one per line
    printf '%s\n' "${slides[@]}"
}

# Function to find tiles for a specific slide
find_slide_tiles() {
    local tiles_dir="$1"
    local slide_name="$2"
    local temp_dir="$3"
    
    # Create temporary file list for this slide's tiles
    local slide_tiles_list="$temp_dir/${slide_name}_tiles.txt"
    > "$slide_tiles_list"  # Clear the file
    
    local tile_count=0
    local matched_dirs=0
    
    # Find all tile directories that might belong to this slide
    for tile_dir in "$tiles_dir"/*; do
        if [ -d "$tile_dir" ]; then
            local dir_name=$(basename "$tile_dir")
            
            # Use EXACT matching only - directory name must exactly match slide name
            # This prevents cross-project contamination
            if [[ "$dir_name" == "$slide_name" ]]; then
                ((matched_dirs++))
                
                # Add file paths directly to list instead of creating symlinks
                # Check both root directory and all_cells subdirectory
                for search_dir in "$tile_dir" "$tile_dir/all_cells"; do
                    if [ -d "$search_dir" ]; then
                        # Use find for better performance on large directories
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
    
    # Return file list path and counts
    echo "$slide_tiles_list:$tile_count:$matched_dirs"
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
BATCH_SIZE=128  # Optimized for RTX 6000 Ada (49GB VRAM)
NUM_WORKERS=8   # Optimized for high-end server CPU
PER_SLIDE=true  # Default to per-slide for project mode
OPTIMIZED=false # Use optimized script for RTX 6000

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
        --optimized)
            OPTIMIZED=true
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
    
    # Select the appropriate Python script
    if [ "$OPTIMIZED" = true ]; then
        PYTHON_SCRIPT="03_uni2_feature_extraction_OPTIMIZED.py"
        log "Using RTX 6000 Ada optimized script"
    else
        PYTHON_SCRIPT="03_uni2_feature_extraction_NEW2.py"
        log "Using standard script"
    fi
    
    if python "$PYTHON_SCRIPT" \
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
    
    # Capture slides cleanly without log pollution
    mapfile -t slides < <(extract_slides_from_qupath_project "$PROJECT_PATH")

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
    
    # Create project-specific output directory inside main output directory
    PROJECT_OUTPUT_DIR="output/features/$project_name"
    mkdir -p "$PROJECT_OUTPUT_DIR"
    log "Created project output directory: $PROJECT_OUTPUT_DIR"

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
        
        output_file="$PROJECT_OUTPUT_DIR/features.csv"
        
        log "Running feature extraction for entire project..."
        
        # Select the appropriate Python script
        if [ "$OPTIMIZED" = true ]; then
            PYTHON_SCRIPT="03_uni2_feature_extraction_OPTIMIZED.py"
            log "Using RTX 6000 Ada optimized script"
        else
            PYTHON_SCRIPT="03_uni2_feature_extraction_NEW2.py"
            log "Using standard script"
        fi
        
        if python "$PYTHON_SCRIPT" \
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
        missing_slides=0
        empty_slides=0
        skipped_slides=0
        
        # Arrays to track different categories
        declare -a successful_list=()
        declare -a failed_list=()
        declare -a missing_list=()
        declare -a empty_list=()
        declare -a skipped_list=()
        
        for slide in "${slides[@]}"; do
            log "Processing slide: $slide"
            
            # Check if slide already has features extracted
            if check_slide_processed "$slide" "$project_name"; then
                log "SKIPPED: Slide already processed: $slide"
                skipped_list+=("$slide")
                ((skipped_slides++))
                continue
            fi
            
            # Find tiles for this slide (returns file_list_path:tile_count:matched_dirs)
            slide_info=$(find_slide_tiles "$TILES_DIR" "$slide" "$TEMP_DIR")
            
            # Parse the returned information cleanly
            IFS=':' read -r slide_tiles_list tile_count matched_dirs <<< "$slide_info"
            
            # Validate numeric values
            if [[ ! "$tile_count" =~ ^[0-9]+$ ]]; then
                tile_count=0
            fi
            if [[ ! "$matched_dirs" =~ ^[0-9]+$ ]]; then
                matched_dirs=0
            fi
            
            log "  Found $matched_dirs tile directories with $tile_count total tiles"
            
            # Categorize the slide based on what we found
            if [ "$matched_dirs" -eq 0 ]; then
                # No tile directories found - slide missing from tiling process
                warn_log "MISSING: No tile directories found for slide: $slide"
                warn_log "  This slide was likely skipped during tiling due to corruption/compatibility issues"
                missing_list+=("$slide")
                ((missing_slides++))
                continue
                
            elif [ "$tile_count" -eq 0 ]; then
                # Tile directories found but no actual image files
                warn_log "EMPTY: Found $matched_dirs tile directories but no image files for slide: $slide"
                empty_list+=("$slide")
                ((empty_slides++))
                continue
                
            else
                # Found tiles - proceed with processing
                log "  Processing $tile_count tiles from $matched_dirs directories"
                
                # Run feature extraction using file list
                output_file="$PROJECT_OUTPUT_DIR/${slide}_features.csv"
                
                # Select the appropriate Python script
                if [ "$OPTIMIZED" = true ]; then
                    PYTHON_SCRIPT="03_uni2_feature_extraction_OPTIMIZED.py"
                else
                    PYTHON_SCRIPT="03_uni2_feature_extraction_NEW2.py"
                fi
                
                if python "$PYTHON_SCRIPT" \
                    --image_list "$slide_tiles_list" \
                    --output_csv "$output_file" \
                    --batch_size "$BATCH_SIZE" \
                    --num_workers "$NUM_WORKERS" \
                    --hf_token "$HF_TOKEN"; then
                    
                    log "  ✅ Slide features saved to: $output_file"
                    successful_list+=("$slide")
                    ((successful_slides++))
                    
                    # Clean up slide temp files after successful processing
                    rm -f "$slide_tiles_list"
                else
                    error_log "  ❌ Feature extraction failed for slide: $slide"
                    failed_list+=("$slide")
                    ((failed_slides++))
                    
                    # Clean up slide temp files after failed processing
                    rm -f "$slide_tiles_list"
                fi
            fi
        done
        
        # Detailed processing summary
        echo
        log "=== DETAILED PROCESSING SUMMARY ==="
        log "Total slides in QuPath project: ${#slides[@]}"
        log "Successfully processed: $successful_slides"
        log "Already processed (skipped): $skipped_slides"
        log "Processing failures: $failed_slides"
        log "Missing from tiling: $missing_slides"
        log "Empty tile directories: $empty_slides"
        echo
        
        # Show lists if there are issues
        if [ "$skipped_slides" -gt 0 ]; then
            log "SKIPPED SLIDES (already processed):"
            for slide in "${skipped_list[@]}"; do
                log "  - $slide"
            done
            echo
        fi
        
        if [ "$missing_slides" -gt 0 ]; then
            warn_log "MISSING SLIDES (not tiled, likely due to corruption/compatibility):"
            for slide in "${missing_list[@]}"; do
                warn_log "  - $slide"
            done
            echo
        fi
        
        if [ "$empty_slides" -gt 0 ]; then
            warn_log "EMPTY SLIDES (tile directories exist but no images):"
            for slide in "${empty_list[@]}"; do
                warn_log "  - $slide"
            done
            echo
        fi
        
        if [ "$failed_slides" -gt 0 ]; then
            error_log "FAILED SLIDES (processing errors):"
            for slide in "${failed_list[@]}"; do
                error_log "  - $slide"
            done
            echo
        fi
        
        if [ "$successful_slides" -gt 0 ]; then
            log "SUCCESSFUL SLIDES:"
            for slide in "${successful_list[@]}"; do
                log "  - $slide"
            done
            echo
        fi
        
        # Calculate success rate based on available slides
        available_slides=$((successful_slides + failed_slides))
        if [ "$available_slides" -gt 0 ]; then
            success_rate=$(( (successful_slides * 100) / available_slides ))
            log "Success rate for available slides: $success_rate% ($successful_slides/$available_slides)"
        fi
        
        # Overall completion rate
        total_completion_rate=$(( (successful_slides * 100) / ${#slides[@]} ))
        log "Overall completion rate: $total_completion_rate% ($successful_slides/${#slides[@]})"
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