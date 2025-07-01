#!/bin/bash

# =============================================================================
# PANK Thesis Project - Simplified Feature Extraction Pipeline
# Copyright (c) 2024 Maxence PELLOUX
# All rights reserved.
#
# This script automates feature extraction using the UNI2-h model
# by processing tiles directly from the tiles directory structure.
# =============================================================================

# =============================================================================
# Help Function
# =============================================================================
show_help() {
    echo -e "\033[1;35mUsage: $0 [OPTIONS]\033[0m"
    echo
    echo "Simplified Feature Extraction Pipeline"
    echo
    echo "Options:"
    echo "  -n, --project-name NAME   Project name (looks in output/tiles/NAME/)"
    echo "  -d, --tiles-dir PATH      Direct path to project tiles directory"
    echo "  -t, --token TOKEN         HuggingFace API token"
    echo "  -b, --batch SIZE          Batch size for processing (default: 128)"
    echo "  --optimized              Use RTX 6000 Ada optimized script"
    echo "  --force                  Process all slides, skip existing checks"
    echo "  -h, --help               Show this help message"
    echo
    echo "Examples:"
    echo "  $0 -n Cancer100 -t your_hf_token                    # finds output/tiles_Cancer100/"
    echo "  $0 -n tiles_Cancer100 -t your_hf_token              # finds output/tiles_Cancer100/"
    echo "  $0 -d output/tiles_Cancer100 -t your_hf_token --batch 64"
    echo
    echo "Expected structure:"
    echo "  output/tiles_Cancer100/[slide_name]/all_cells/*.jpg"
    echo "  → output/features/Cancer100/[slide_name].csv"
    exit 1
}

# =============================================================================
# Logging Functions
# =============================================================================
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/feature_extraction_${TIMESTAMP}.log"
mkdir -p "$LOG_DIR"

log() {
    echo -e "\033[1;34m[$(date '+%H:%M:%S')]\033[0m \033[1;32m$1\033[0m" | tee -a "$LOG_FILE"
}

error_log() {
    echo -e "\033[1;34m[$(date '+%H:%M:%S')]\033[0m \033[1;31mERROR: $1\033[0m" | tee -a "$LOG_FILE"
}

success_log() {
    echo -e "\033[1;34m[$(date '+%H:%M:%S')]\033[0m \033[1;42m SUCCESS \033[0m \033[1;32m$1\033[0m" | tee -a "$LOG_FILE"
}

# =============================================================================
# Progress Bar Functions
# =============================================================================
show_progress() {
    local current=$1
    local total=$2
    local width=50
    local percentage=$((current * 100 / total))
    local completed=$((current * width / total))
    local remaining=$((width - completed))
    
    printf "\r\033[1;36m["
    printf "%*s" $completed | tr ' ' '█'
    printf "%*s" $remaining | tr ' ' '░'
    printf "] %d%% (%d/%d)\033[0m" $percentage $current $total
}

# =============================================================================
# Core Functions
# =============================================================================

# Discover slides from tiles directory (optimized for large directories)
discover_slides() {
    local tiles_dir="$1"
    
    if [ ! -d "$tiles_dir" ]; then
        error_log "Tiles directory not found: $tiles_dir"
        return 1
    fi
    
    # Find all slide directories - only check directory existence, no file counting
    local slides=()
    for slide_dir in "$tiles_dir"/*; do
        if [ -d "$slide_dir" ]; then
            local slide_name=$(basename "$slide_dir")
            # Only check if all_cells directory exists (fast check)
            local tiles_path="$slide_dir/all_cells"
            if [ -d "$tiles_path" ]; then
                # Quick check: does directory have ANY jpg files? (stop at first match)
                if find "$tiles_path" -maxdepth 1 -name "*.jpg" -print -quit 2>/dev/null | head -1 | grep -q .; then
                    slides+=("$slide_name")
                fi
            fi
        fi
    done
    
    printf '%s\n' "${slides[@]}"
}

# Check if slide already processed
is_slide_processed() {
    local slide_name="$1"
    local output_dir="$2"
    local force="$3"
    
    if [ "$force" = true ]; then
        return 1  # Force reprocessing
    fi
    
    local feature_file="$output_dir/${slide_name}.csv"
    if [ -f "$feature_file" ] && [ -s "$feature_file" ]; then
        return 0  # Already processed
    else
        return 1  # Not processed
    fi
}

# Create tiles list for processing (optimized for 200k+ files)
create_tiles_list() {
    local tiles_dir="$1"
    local slide_name="$2"
    local temp_dir="$3"
    
    local tiles_path="$tiles_dir/$slide_name/all_cells"
    local tiles_list="$temp_dir/${slide_name}_tiles.txt"
    
    # Optimized find: use -type f for better performance, single pattern match
    # Use maxdepth 1 to avoid recursive search, output directly to file
    find "$tiles_path" -maxdepth 1 -type f \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) > "$tiles_list" 2>/dev/null
    
    # Fast line count without loading entire file into memory
    local tile_count=$(wc -l < "$tiles_list" 2>/dev/null || echo 0)
    echo "$tiles_list:$tile_count"
}

# =============================================================================
# Command Line Argument Parsing
# =============================================================================
PROJECT_NAME=""
TILES_DIR=""
HF_TOKEN=""
BATCH_SIZE=128
OPTIMIZED=false
FORCE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        -n|--project-name)
            PROJECT_NAME="$2"
            shift 2
            ;;
        -d|--tiles-dir)
            TILES_DIR="$2"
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

# =============================================================================
# Validation and Setup
# =============================================================================

# Validate arguments
if [ -z "$HF_TOKEN" ]; then
    error_log "HuggingFace token is required"
    show_help
fi

# Determine tiles directory
if [ -n "$TILES_DIR" ]; then
    # Direct path provided
    if [ ! -d "$TILES_DIR" ]; then
        error_log "Tiles directory not found: $TILES_DIR"
        exit 1
    fi
    PROJECT_NAME=$(basename "$TILES_DIR")
    FINAL_TILES_DIR="$TILES_DIR"
elif [ -n "$PROJECT_NAME" ]; then
    # Project name provided - check multiple possible locations
    FINAL_TILES_DIR=""
    
    # Check if it's already a full directory name (like tiles_Cancer100)
    if [ -d "output/$PROJECT_NAME" ]; then
        FINAL_TILES_DIR="output/$PROJECT_NAME"
    # Check old structure format (output/tiles/PROJECT_NAME)
    elif [ -d "output/tiles/$PROJECT_NAME" ]; then
        FINAL_TILES_DIR="output/tiles/$PROJECT_NAME"
    # Check with tiles_ prefix
    elif [ -d "output/tiles_$PROJECT_NAME" ]; then
        FINAL_TILES_DIR="output/tiles_$PROJECT_NAME"
    fi
    
    if [ -z "$FINAL_TILES_DIR" ]; then
        error_log "Project tiles directory not found. Tried:"
        error_log "  - output/$PROJECT_NAME"
        error_log "  - output/tiles/$PROJECT_NAME" 
        error_log "  - output/tiles_$PROJECT_NAME"
        exit 1
    fi
else
    error_log "Either --project-name or --tiles-dir is required"
    show_help
fi

# =============================================================================
# Main Processing
# =============================================================================

clear
echo -e "\033[1;35m===============================================\033[0m"
echo -e "\033[1;35m    Simplified Feature Extraction Pipeline    \033[0m"
echo -e "\033[1;35m===============================================\033[0m"
echo

# Extract clean project name for output directory
CLEAN_PROJECT_NAME="$PROJECT_NAME"
if [[ "$PROJECT_NAME" == tiles_* ]]; then
    CLEAN_PROJECT_NAME="${PROJECT_NAME#tiles_}"
fi

log "Project: $CLEAN_PROJECT_NAME (tiles: $(basename "$FINAL_TILES_DIR"))"
log "Tiles directory: $FINAL_TILES_DIR"
log "Output directory: output/features/$CLEAN_PROJECT_NAME"
echo

# Setup
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

OUTPUT_DIR="output/features/$CLEAN_PROJECT_NAME"
mkdir -p "$OUTPUT_DIR"

# Discover slides
echo -e "\033[1;36m🔍 Discovering slides...\033[0m"
echo -e "\033[1;90m   (Quick scan for directories with tiles - optimized for large folders)\033[0m"
mapfile -t all_slides < <(discover_slides "$FINAL_TILES_DIR")

if [ ${#all_slides[@]} -eq 0 ]; then
    error_log "No slides with tiles found in $FINAL_TILES_DIR"
    exit 1
fi

log "Found ${#all_slides[@]} slides with tiles"

# Filter slides that need processing
slides_to_process=()
slides_already_done=()

for slide in "${all_slides[@]}"; do
    if is_slide_processed "$slide" "$OUTPUT_DIR" "$FORCE"; then
        slides_already_done+=("$slide")
    else
        slides_to_process+=("$slide")
    fi
done

echo
echo -e "\033[1;37m📊 Processing Summary:\033[0m"
echo -e "  Total slides found: \033[1;32m${#all_slides[@]}\033[0m"
echo -e "  Already processed: \033[1;33m${#slides_already_done[@]}\033[0m"
echo -e "  To process: \033[1;36m${#slides_to_process[@]}\033[0m"
echo

if [ ${#slides_to_process[@]} -eq 0 ]; then
    success_log "All slides already processed! Nothing to do."
    exit 0
fi

# Select Python script
if [ "$OPTIMIZED" = true ]; then
    PYTHON_SCRIPT="03_uni2_feature_extraction_OPTIMIZED.py"
    log "Using optimized script for RTX 6000 Ada"
else
    PYTHON_SCRIPT="03_uni2_feature_extraction_NEW2.py"
    log "Using standard script"
fi

echo
echo -e "\033[1;32m🚀 Starting feature extraction...\033[0m"
echo

# Process slides
successful_slides=0
failed_slides=0

for i in "${!slides_to_process[@]}"; do
    slide="${slides_to_process[$i]}"
    current_slide=$((i + 1))
    
         echo -e "\033[1;34m┌─ Slide ${current_slide}/${#slides_to_process[@]}: \033[1;37m$slide\033[0m"
     
     # Create tiles list with timing for large directories
     echo -e "\033[1;34m├─ \033[1;90m⏳ Scanning tiles directory...\033[0m"
     local start_time=$(date +%s.%N)
     slide_info=$(create_tiles_list "$FINAL_TILES_DIR" "$slide" "$TEMP_DIR")
     local end_time=$(date +%s.%N)
     local scan_time=$(echo "$end_time - $start_time" | bc -l 2>/dev/null || echo "0")
     
     IFS=':' read -r tiles_list tile_count <<< "$slide_info"
     
     echo -e "\033[1;34m├─ \033[1;36mTiles found: $tile_count\033[0m \033[1;90m(scanned in ${scan_time}s)\033[0m"
    
    if [ "$tile_count" -eq 0 ]; then
        echo -e "\033[1;34m└─ \033[1;31m❌ No tiles found - skipping\033[0m"
        ((failed_slides++))
        continue
    fi
    
    # Process the slide
    output_file="$OUTPUT_DIR/${slide}.csv"
    echo -e "\033[1;34m├─ \033[1;37m🔄 Processing...\033[0m"
    
    # Show progress indicator
    echo -e "\033[1;34m├─ \033[0m"
    
    if python "$PYTHON_SCRIPT" \
        --image_list "$tiles_list" \
        --output_csv "$output_file" \
        --batch_size "$BATCH_SIZE" \
        --num_workers 8 \
        --hf_token "$HF_TOKEN" 2>/dev/null; then
        
        # Verify output
        if [ -f "$output_file" ] && [ -s "$output_file" ]; then
            echo -e "\033[1;34m└─ \033[1;32m✅ SUCCESS: $(basename "$output_file")\033[0m"
            ((successful_slides++))
        else
            echo -e "\033[1;34m└─ \033[1;31m❌ FAILED: Output file not created\033[0m"
            ((failed_slides++))
        fi
    else
        echo -e "\033[1;34m└─ \033[1;31m❌ FAILED: Processing error\033[0m"
        ((failed_slides++))
    fi
    
    # Clean up
    rm -f "$tiles_list"
    echo
done

# =============================================================================
# Final Summary
# =============================================================================
echo -e "\033[1;36m===============================================\033[0m"
echo -e "\033[1;36m         PROCESSING COMPLETED!          \033[0m"
echo -e "\033[1;36m===============================================\033[0m"

echo -e "\033[1;37mProject:\033[0m $CLEAN_PROJECT_NAME"
echo -e "\033[1;37mTotal slides:\033[0m ${#all_slides[@]}"
echo -e "\033[1;37mAlready processed:\033[0m ${#slides_already_done[@]}"
echo -e "\033[1;37mProcessed now:\033[0m $successful_slides"
echo -e "\033[1;37mFailed:\033[0m $failed_slides"

if [ ${#slides_to_process[@]} -gt 0 ]; then
    success_rate=$(( (successful_slides * 100) / ${#slides_to_process[@]} ))
    echo -e "\033[1;37mSuccess rate:\033[0m $success_rate%"
fi

echo -e "\033[1;37mOutput directory:\033[0m $OUTPUT_DIR"
echo

if [ "$successful_slides" -eq "${#slides_to_process[@]}" ] && [ "$failed_slides" -eq 0 ]; then
    echo -e "\033[1;32m🎉 ALL SLIDES PROCESSED SUCCESSFULLY! 🎉\033[0m"
else
    echo -e "\033[1;33m⚠️  PROCESSING COMPLETED WITH SOME ISSUES ⚠️\033[0m"
fi

echo
echo -e "\033[1;90mFull log: $LOG_FILE\033[0m" 