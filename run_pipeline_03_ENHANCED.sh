#!/bin/bash

# =============================================================================
# PANK Thesis Project - Feature Extraction Pipeline (ENHANCED VALIDATION)
# Copyright (c) 2024 Maxence PELLOUX
# All rights reserved.
#
# This script automates the feature extraction pipeline using the UNI2-h model
# with COMPREHENSIVE validation and safety mechanisms to guarantee:
# - Perfect project isolation (no cross-contamination)
# - Only slides with actual tiles are processed
# - Detailed validation reports before processing
# =============================================================================

# =============================================================================
# Help Function
# =============================================================================
show_help() {
    echo -e "\033[1;35mUsage: $0 [OPTIONS]\033[0m"
    echo
    echo "ENHANCED Feature Extraction Pipeline with Comprehensive Validation"
    echo
    echo "Mode Options:"
    echo "  -p, --project PATH    Path to QuPath project directory"
    echo "  -o, --output PATH     Output directory for feature files (default: output/features)"
    echo "  -t, --token TOKEN     HuggingFace API token"
    echo "  -b, --batch SIZE      Batch size for processing (default: 128)"
    echo "  --optimized          Use RTX 6000 Ada optimized script"
    echo "  --force              Process all slides, skip existing checks"
    echo "  --validate-only      Only run validation, don't process"
    echo "  --min-tiles COUNT    Minimum tiles required per slide (default: 10)"
    echo "  -h, --help           Show this help message"
    echo
    echo "Example:"
    echo "  $0 -p ../QuPath_MP_PDAC100 -t your_hf_token --validate-only"
    echo "  $0 -p ../QuPath_MP_PDAC100 -t your_hf_token --min-tiles 50"
    echo
    echo "KEY ENHANCEMENTS:"
    echo "  ✓ Comprehensive pre-processing validation"
    echo "  ✓ Super fast tile validation (early termination)"
    echo "  ✓ Minimum tile threshold enforcement"
    echo "  ✓ Cross-contamination prevention"
    echo "  ✓ Validation-only mode for safety checks"
    echo "  ✓ Per-project tile organization support"
    echo ""
    echo "Expected tile structure:"
    echo "  output/tiles/[PROJECT_NAME]/[SLIDE_NAME]/all_cells/*.jpg"
    exit 1
}

# =============================================================================
# Logging Configuration
# =============================================================================
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs"
VALIDATION_LOG="${LOG_DIR}/validation_${TIMESTAMP}.log"
LOG_FILE="${LOG_DIR}/feature_extraction_ENHANCED_${TIMESTAMP}.log"
ERROR_LOG="${LOG_DIR}/feature_extraction_ENHANCED_${TIMESTAMP}_error.log"

mkdir -p "$LOG_DIR"

# =============================================================================
# Enhanced Logging Functions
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

validation_log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;36mVALIDATION: $1\033[0m" >> "$LOG_FILE"
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;36mVALIDATION: $1\033[0m" >> "$VALIDATION_LOG"
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;36mVALIDATION: $1\033[0m" >&2
}

success_log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;42m SUCCESS \033[0m \033[1;32m$1\033[0m" | tee -a "$LOG_FILE"
}

fail_log() {
    echo -e "\033[1;34m[$(date '+%Y-%m-%d %H:%M:%S')]\033[0m \033[1;41m FAILED \033[0m \033[1;31m$1\033[0m" | tee -a "$LOG_FILE" "$ERROR_LOG"
}

# =============================================================================
# Enhanced Validation Functions
# =============================================================================

# Validate project structure and extract slides with detailed reporting
validate_and_extract_slides() {
    local project_path="$1"
    local data_dir="${project_path}/data"
    
    validation_log "=== PROJECT STRUCTURE VALIDATION ==="
    validation_log "Project path: $project_path"
    validation_log "Data directory: $data_dir"
    
    if [ ! -d "$project_path" ]; then
        fail_log "QuPath project directory not found: $project_path"
        return 1
    fi
    
    if [ ! -d "$data_dir" ]; then
        fail_log "QuPath project data directory not found: $data_dir"
        return 1
    fi
    
    # Count subdirectories
    local subdir_count=$(find "$data_dir" -maxdepth 1 -type d -name '[0-9]*' | wc -l)
    validation_log "Found $subdir_count numbered subdirectories in data folder"
    
    local slides=()
    local valid_server_files=0
    local invalid_server_files=0
    local missing_server_files=0
    
    for subdir in "$data_dir"/*; do
        if [ -d "$subdir" ] && [[ $(basename "$subdir") =~ ^[0-9]+$ ]]; then
            local server_json="$subdir/server.json"
            local subdir_name=$(basename "$subdir")
            
            if [ -f "$server_json" ]; then
                validation_log "Processing subdirectory $subdir_name..."
                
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
                    validation_log "  ✓ Valid slide name: $image_name"
                    ((valid_server_files++))
                else
                    validation_log "  ✗ Invalid slide name extracted from $server_json"
                    ((invalid_server_files++))
                fi
            else
                validation_log "  ✗ Missing server.json in subdirectory $subdir_name"
                ((missing_server_files++))
            fi
        fi
    done
    
    validation_log "=== SLIDE EXTRACTION SUMMARY ==="
    validation_log "Valid slides extracted: ${#slides[@]}"
    validation_log "Valid server.json files: $valid_server_files"
    validation_log "Invalid server.json files: $invalid_server_files"
    validation_log "Missing server.json files: $missing_server_files"
    
    if [ ${#slides[@]} -eq 0 ]; then
        fail_log "No valid slides found in QuPath project"
        return 1
    fi
    
    # ONLY output slide names to stdout, everything else goes to stderr
    printf '%s\n' "${slides[@]}"
}

# Super fast tile validation with early termination for performance
validate_slide_tiles() {
    local tiles_dir="$1"
    local slide_name="$2"
    local temp_dir="$3"
    local min_tiles="$4"
    
    local slide_tiles_list="$temp_dir/${slide_name}_tiles.txt"
    > "$slide_tiles_list"
    
    local tile_count=0
    local matched_dirs=0
    local validation_threshold=$((min_tiles + 50))  # Stop counting after min + buffer
    
    validation_log "  Validating tiles for slide: $slide_name in $tiles_dir"
    
    # CRITICAL: Use EXACT matching only - directory name must exactly equal slide name
    for tile_dir in "$tiles_dir"/*; do
        if [ -d "$tile_dir" ]; then
            local dir_name=$(basename "$tile_dir")
            
            # EXACT MATCH ONLY - prevents cross-contamination
            if [[ "$dir_name" == "$slide_name" ]]; then
                ((matched_dirs++))
                validation_log "  ✓ Found exact match directory: $dir_name"
                
                for search_dir in "$tile_dir" "$tile_dir/all_cells"; do
                    if [ -d "$search_dir" ]; then
                        validation_log "    Checking: $search_dir"
                        
                        # SUPER FAST CHECK: Use find with head to limit results
                        local quick_count=$(find "$search_dir" -maxdepth 1 \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) -type f 2>/dev/null | head -n "$validation_threshold" | wc -l)
                        
                        if [ "$quick_count" -gt 0 ]; then
                            validation_log "    Found $quick_count+ tiles in $search_dir"
                            
                            # Only create detailed list if we have enough tiles
                            if [ "$quick_count" -ge "$min_tiles" ]; then
                                # Create the actual tile list for processing (limited to validation_threshold)
                                find "$search_dir" -maxdepth 1 \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \) -type f 2>/dev/null | head -n "$validation_threshold" >> "$slide_tiles_list"
                                tile_count=$((tile_count + quick_count))
                                validation_log "    ⚡ SUPER FAST VALIDATION: Found sufficient tiles - stopping count"
                                break 2  # Break out of both loops
                            else
                                tile_count=$((tile_count + quick_count))
                            fi
                        else
                            validation_log "    No tiles found in $search_dir"
                        fi
                    fi
                done
            fi
        fi
    done
    
    validation_log "  TILE VALIDATION RESULTS:"
    validation_log "    Matched directories: $matched_dirs"
    if [ "$tile_count" -ge "$validation_threshold" ]; then
        validation_log "    Total tiles found: $tile_count+ (fast count stopped)"
    else
        validation_log "    Total tiles found: $tile_count"
    fi
    validation_log "    Minimum required: $min_tiles"
    
    if [ "$tile_count" -lt "$min_tiles" ]; then
        validation_log "    ✗ INSUFFICIENT TILES (found: $tile_count, required: $min_tiles)"
        return 1
    else
        validation_log "    ✓ SUFFICIENT TILES"
    fi
    
    echo "$slide_tiles_list:$tile_count:$matched_dirs"
}

# Comprehensive pre-processing validation
run_comprehensive_validation() {
    local project_path="$1"
    local tiles_dir="$2"
    local min_tiles="$3"
    local temp_dir="$4"
    
    validation_log "==============================================="
    validation_log "COMPREHENSIVE VALIDATION STARTING"
    validation_log "==============================================="
    
    # 1. Validate project and extract slides
    validation_log "Step 1: Validating project structure and extracting slides..."
    mapfile -t slides < <(validate_and_extract_slides "$project_path")
    
    if [ ${#slides[@]} -eq 0 ]; then
        fail_log "Project validation failed - no valid slides found"
        return 1
    fi
    
    success_log "Project validation passed - found ${#slides[@]} slides"
    
    # 2. Validate project-specific tiles directory
    validation_log "Step 2: Validating project-specific tiles directory..."
    if [ ! -d "$tiles_dir" ]; then
        fail_log "Project tiles directory not found: $tiles_dir"
        warn_log "Expected structure: output/tiles/$(basename "$project_path")/[slide_name]/all_cells/"
        return 1
    fi
    
    local total_tile_dirs=$(find "$tiles_dir" -maxdepth 1 -type d | wc -l)
    validation_log "Found $total_tile_dirs slide directories in project tiles folder"
    
    # 3. Check existing feature files
    validation_log "Step 3: Checking for existing feature files..."
    local output_dir="$tiles_dir/../features/$(basename "$project_path")"
    validation_log "Feature output directory: $output_dir"
    
    local existing_valid_features=0
    local existing_invalid_features=0
    declare -A slide_feature_status
    
    for slide in "${slides[@]}"; do
        local feature_file="$output_dir/${slide}.csv"
        
        if [ -f "$feature_file" ]; then
            if [ -s "$feature_file" ] && head -1 "$feature_file" 2>/dev/null | grep -q ","; then
                slide_feature_status["$slide"]="PROCESSED"
                ((existing_valid_features++))
                validation_log "  ✓ ALREADY PROCESSED: $slide (valid feature file exists)"
            else
                slide_feature_status["$slide"]="INVALID"
                ((existing_invalid_features++))
                validation_log "  ⚠ INVALID FEATURE FILE: $slide (file exists but invalid)"
            fi
        else
            slide_feature_status["$slide"]="NOT_PROCESSED"
            validation_log "  ○ NOT PROCESSED: $slide (no feature file)"
        fi
    done
    
    validation_log "Existing valid feature files: $existing_valid_features"
    validation_log "Existing invalid feature files: $existing_invalid_features"
    validation_log "Not yet processed: $((${#slides[@]} - existing_valid_features - existing_invalid_features))"
    
    # 4. Cross-validate slides with tiles
    validation_log "Step 4: Cross-validating slides with available tiles..."
    
    local slides_with_tiles=0
    local slides_without_tiles=0
    local slides_insufficient_tiles=0
    local total_tiles=0
    
    declare -A slide_tile_counts
    declare -A slide_validation_status
    
    for slide in "${slides[@]}"; do
        validation_log "Validating slide: $slide"
        
        if slide_info=$(validate_slide_tiles "$tiles_dir" "$slide" "$temp_dir" "$min_tiles"); then
            IFS=':' read -r slide_tiles_list tile_count matched_dirs <<< "$slide_info"
            
            if [[ "$tile_count" =~ ^[0-9]+$ ]] && [ "$tile_count" -ge "$min_tiles" ]; then
                ((slides_with_tiles++))
                total_tiles=$((total_tiles + tile_count))
                slide_tile_counts["$slide"]="$tile_count"
                slide_validation_status["$slide"]="VALID"
                validation_log "  ✓ VALID: $tile_count tiles (>= $min_tiles required)"
            else
                ((slides_insufficient_tiles++))
                slide_tile_counts["$slide"]="$tile_count"
                slide_validation_status["$slide"]="INSUFFICIENT"
                validation_log "  ✗ INSUFFICIENT: $tile_count tiles (< $min_tiles required)"
            fi
        else
            ((slides_without_tiles++))
            slide_tile_counts["$slide"]="0"
            slide_validation_status["$slide"]="MISSING"
            validation_log "  ✗ MISSING: No tiles found"
        fi
        
        # Clean up temporary files
        rm -f "$temp_dir/${slide}_tiles.txt" 2>/dev/null
    done
    
    # 5. Generate comprehensive validation report
    validation_log "==============================================="
    validation_log "COMPREHENSIVE VALIDATION REPORT"
    validation_log "==============================================="
    validation_log "Project: $(basename "$project_path")"
    validation_log "Total slides in project: ${#slides[@]}"
    validation_log ""
    validation_log "FEATURE FILE STATUS:"
    validation_log "  Already processed (valid): $existing_valid_features"
    validation_log "  Invalid feature files: $existing_invalid_features"
    validation_log "  Not yet processed: $((${#slides[@]} - existing_valid_features - existing_invalid_features))"
    validation_log ""
    validation_log "TILE AVAILABILITY:"
    validation_log "  Slides with sufficient tiles: $slides_with_tiles"
    validation_log "  Slides with insufficient tiles: $slides_insufficient_tiles"
    validation_log "  Slides without tiles: $slides_without_tiles"
    validation_log "  Total tiles for valid slides: $total_tiles"
    validation_log "  Minimum tiles threshold: $min_tiles"
    
    if [ "$slides_with_tiles" -eq 0 ]; then
        fail_log "VALIDATION FAILED: No slides meet the minimum tile requirement"
        return 1
    fi
    
    validation_log "==============================================="
    validation_log "DETAILED SLIDE STATUS"
    validation_log "==============================================="
    validation_log "$(printf "%-40s %-12s %-15s %s" "SLIDE NAME" "FEATURES" "TILES" "STATUS")"
    validation_log "$(printf "%-40s %-12s %-15s %s" "----------" "--------" "-----" "------")"
    for slide in "${slides[@]}"; do
        local tile_status="${slide_validation_status[$slide]}"
        local tile_count="${slide_tile_counts[$slide]}"
        local feature_status="${slide_feature_status[$slide]}"
        
        # Determine overall status
        local overall_status
        if [[ "$feature_status" == "PROCESSED" ]]; then
            overall_status="COMPLETE"
        elif [[ "$tile_status" == "VALID" ]]; then
            overall_status="READY"
        elif [[ "$tile_status" == "INSUFFICIENT" ]]; then
            overall_status="INSUFFICIENT_TILES"
        else
            overall_status="NO_TILES"
        fi
        
        validation_log "$(printf "%-40s %-12s %-15s %s" "$slide" "$feature_status" "$tile_status ($tile_count tiles)" "$overall_status")"
    done
    
    success_log "VALIDATION PASSED: $slides_with_tiles slides ready for processing"
    
    # Store validation results for processing
    printf '%s\n' "${slides[@]}" > "$temp_dir/all_slides.txt"
    for slide in "${slides[@]}"; do
        if [[ "${slide_validation_status[$slide]}" == "VALID" ]]; then
            echo "$slide" >> "$temp_dir/valid_slides.txt"
        fi
    done
    
    return 0
}

# Check if slide already processed
check_slide_processed() {
    local slide_name="$1"
    local project_name="$2"
    local output_path="$3"
    
    local feature_file="$output_path/${project_name}/${slide_name}.csv"
    
    if [ -f "$feature_file" ]; then
        # Additional check: verify file is not empty and has valid content
        if [ -s "$feature_file" ] && head -1 "$feature_file" | grep -q ","; then
            return 0  # Already processed and valid
        else
            warn_log "Feature file exists but appears invalid: $feature_file"
            return 1  # File exists but invalid
        fi
    else
        return 1  # Not processed
    fi
}

# Find tiles for specific slide with EXACT matching (for processing)
# Note: This version counts ALL tiles since we need the complete list for processing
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

# =============================================================================
# Command Line Argument Parsing
# =============================================================================
PROJECT_PATH=""
OUTPUT_PATH="output/features"
HF_TOKEN=""
BATCH_SIZE=128
OPTIMIZED=false
FORCE=false
VALIDATE_ONLY=false
MIN_TILES=10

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
        --validate-only)
            VALIDATE_ONLY=true
            shift
            ;;
        --min-tiles)
            MIN_TILES="$2"
            shift 2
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
if [ -z "$PROJECT_PATH" ]; then
    error_log "Project path is required"
    show_help
fi

if [ "$VALIDATE_ONLY" = false ] && [ -z "$HF_TOKEN" ]; then
    error_log "HuggingFace token is required for processing (not needed for --validate-only)"
    show_help
fi

# Validate minimum tiles is a positive number
if ! [[ "$MIN_TILES" =~ ^[0-9]+$ ]] || [ "$MIN_TILES" -lt 1 ]; then
    error_log "Minimum tiles must be a positive integer"
    show_help
fi

# Main processing
clear
echo -e "\033[1;35m===============================================\033[0m"
echo -e "\033[1;35m  ENHANCED Feature Extraction Pipeline (v3.0)  \033[0m"
echo -e "\033[1;35m===============================================\033[0m"
echo

project_name=$(basename "$PROJECT_PATH")
log "Processing project: $project_name"
log "Minimum tiles required per slide: $MIN_TILES"
log "Expected tile structure: output/tiles/$project_name/[slide_name]/all_cells/*.jpg"
log "Output structure: output/features/$project_name/[slide_name].csv"

if [ "$VALIDATE_ONLY" = true ]; then
    log "VALIDATION-ONLY MODE: Will not process features"
fi

# Setup temporary directory
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

# Update tiles directory to include project name for per-project organization
TILES_DIR="output/tiles/$project_name"

# Run comprehensive validation
if [ "$VALIDATE_ONLY" = true ]; then
    log "Starting comprehensive validation..."
    if ! run_comprehensive_validation "$PROJECT_PATH" "$TILES_DIR" "$MIN_TILES" "$TEMP_DIR"; then
        fail_log "Comprehensive validation failed. Aborting."
        exit 1
    fi
else
    echo -e "\033[1;36m🔍 Validating project and tiles...\033[0m"
    if ! run_comprehensive_validation "$PROJECT_PATH" "$TILES_DIR" "$MIN_TILES" "$TEMP_DIR" >/dev/null 2>&1; then
        fail_log "Validation failed. Aborting."
        exit 1
    fi
    echo -e "\033[1;32m✅ Validation completed successfully!\033[0m"
fi

# If validation-only mode, exit here
if [ "$VALIDATE_ONLY" = true ]; then
    success_log "Validation completed successfully. Use without --validate-only to process."
    echo
    echo -e "\033[1;32m===============================================\033[0m"
    echo -e "\033[1;32m     VALIDATION COMPLETED SUCCESSFULLY        \033[0m"
    echo -e "\033[1;32m===============================================\033[0m"
    echo "Validation log: $VALIDATION_LOG"
    exit 0
fi

# Load validated slides for processing
if [ ! -f "$TEMP_DIR/valid_slides.txt" ]; then
    fail_log "No valid slides file found. This should not happen."
    exit 1
fi

mapfile -t valid_slides < "$TEMP_DIR/valid_slides.txt"
mapfile -t all_slides < "$TEMP_DIR/all_slides.txt"

PROJECT_OUTPUT_DIR="$OUTPUT_PATH/$project_name"
mkdir -p "$PROJECT_OUTPUT_DIR"

# Determine which slides actually need processing (not already done)
slides_to_process=()
for slide in "${valid_slides[@]}"; do
    if [ "$FORCE" = true ] || ! check_slide_processed "$slide" "$project_name" "$OUTPUT_PATH"; then
        slides_to_process+=("$slide")
    fi
done

echo
echo -e "\033[1;36m===============================================\033[0m"
echo -e "\033[1;36m  FEATURE EXTRACTION - PROJECT SUMMARY  \033[0m"
echo -e "\033[1;36m===============================================\033[0m"
echo -e "\033[1;37mProject:\033[0m $project_name"
echo -e "\033[1;37mTotal slides in project:\033[0m ${#all_slides[@]}"
echo -e "\033[1;37mSlides with sufficient tiles:\033[0m ${#valid_slides[@]}"
echo -e "\033[1;37mAlready processed:\033[0m $((${#valid_slides[@]} - ${#slides_to_process[@]}))"
echo -e "\033[1;32mSlides to process:\033[0m ${#slides_to_process[@]}"
echo -e "\033[1;37mOutput directory:\033[0m $PROJECT_OUTPUT_DIR"
echo -e "\033[1;36m===============================================\033[0m"
echo

if [ ${#slides_to_process[@]} -eq 0 ]; then
    echo -e "\033[1;32m🎉 All slides already processed! Nothing to do.\033[0m"
    echo
    exit 0
fi

# Process slides that need processing
successful_slides=0
failed_slides=0
current_slide=0

for slide in "${slides_to_process[@]}"; do
    ((current_slide++))
    
    echo -e "\033[1;34m[${current_slide}/${#slides_to_process[@]}]\033[0m Processing: \033[1;37m$slide\033[0m"
    
    # Find tiles using EXACT matching (we know they exist from validation)
    slide_info=$(find_slide_tiles_exact "$TILES_DIR" "$slide" "$TEMP_DIR")
    IFS=':' read -r slide_tiles_list tile_count matched_dirs <<< "$slide_info"
    
    # Validate numbers (defensive programming)
    if [[ ! "$tile_count" =~ ^[0-9]+$ ]]; then tile_count=0; fi
    if [[ ! "$matched_dirs" =~ ^[0-9]+$ ]]; then matched_dirs=0; fi
    
    if [ "$tile_count" -lt "$MIN_TILES" ]; then
        echo -e "  \033[1;31m❌ ERROR:\033[0m Tile count ($tile_count) below minimum ($MIN_TILES)"
        ((failed_slides++))
        continue
    fi
    
    # Process the slide
    output_file="$PROJECT_OUTPUT_DIR/${slide}.csv"
    
    # Select script
    if [ "$OPTIMIZED" = true ]; then
        PYTHON_SCRIPT="03_uni2_feature_extraction_OPTIMIZED.py"
    else
        PYTHON_SCRIPT="03_uni2_feature_extraction_NEW2.py"
    fi
    
    echo -e "  \033[1;37m📊 Extracting features from $tile_count tiles...\033[0m"
    
    if python "$PYTHON_SCRIPT" \
        --image_list "$slide_tiles_list" \
        --output_csv "$output_file" \
        --batch_size "$BATCH_SIZE" \
        --num_workers 8 \
        --hf_token "$HF_TOKEN"; then
        
        # Verify output file was created and is valid
        if [ -f "$output_file" ] && [ -s "$output_file" ]; then
            echo -e "  \033[1;32m✅ SUCCESS:\033[0m Features saved to $(basename "$output_file")"
            ((successful_slides++))
        else
            echo -e "  \033[1;31m❌ FAILED:\033[0m Output file not created or empty"
            ((failed_slides++))
        fi
    else
        echo -e "  \033[1;31m❌ FAILED:\033[0m Feature extraction process failed"
        ((failed_slides++))
    fi
    
    rm -f "$slide_tiles_list"
    echo
done

# Final Summary
echo -e "\033[1;36m===============================================\033[0m"
echo -e "\033[1;36m         PROCESSING COMPLETED!          \033[0m"
echo -e "\033[1;36m===============================================\033[0m"
echo -e "\033[1;37mProject:\033[0m $project_name"
echo -e "\033[1;37mSlides processed:\033[0m $successful_slides/${#slides_to_process[@]}"
echo -e "\033[1;37mProcessing failures:\033[0m $failed_slides"

if [ ${#slides_to_process[@]} -gt 0 ]; then
    completion_rate=$(( (successful_slides * 100) / ${#slides_to_process[@]} ))
    echo -e "\033[1;37mSuccess rate:\033[0m $completion_rate%"
fi

echo -e "\033[1;37mOutput directory:\033[0m $PROJECT_OUTPUT_DIR"
echo

if [ "$successful_slides" -eq "${#slides_to_process[@]}" ] && [ "$failed_slides" -eq 0 ]; then
    echo -e "\033[1;32m🎉 ALL SLIDES PROCESSED SUCCESSFULLY! 🎉\033[0m"
    log "Pipeline completed with 100% success rate for $project_name"
else
    echo -e "\033[1;33m⚠️  PROCESSING COMPLETED WITH SOME ISSUES ⚠️\033[0m"
    log "Pipeline completed with $successful_slides/$((successful_slides + failed_slides)) success rate for $project_name"
fi

echo
echo -e "\033[1;90mValidation log: $VALIDATION_LOG\033[0m"
echo -e "\033[1;90mFull log: $LOG_FILE\033[0m" 