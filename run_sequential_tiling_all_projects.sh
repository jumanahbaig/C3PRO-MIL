#!/bin/bash

# Sequential Tile Extraction for All Projects - Ultra Simple Version
# Uses symbolic links to redirect output - no temporary scripts needed

set -e  # Exit on any error

# Define colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')] ✓${NC} $1"
}

print_error() {
    echo -e "${RED}[$(date '+%Y-%m-%d %H:%M:%S')] ✗${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[$(date '+%Y-%m-%d %H:%M:%S')] ⚠${NC} $1"
}

# Create log file
LOG_FILE="tiling_sequential_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE")
exec 2>&1

print_status "Starting sequential tile extraction for all projects"
print_status "Log file: $LOG_FILE"

# Base directory and script path
BASE_DIR="/u/trinhvq/Documents/maxencepelloux/STUDY1"
BATCH_SCRIPT="./run_pipeline_02_batch_tiling.sh"

# Check if script exists
if [[ ! -f "$BATCH_SCRIPT" ]]; then
    print_error "Batch tiling script not found: $BATCH_SCRIPT"
    exit 1
fi

# Define projects to process in explicit order
PROJECT_DIRS=("QuPathCancer100" "QuPathCancer200" "QuPathCancer300" "QuPathNoCancer100" "QuPathNoCancer200")
declare -A PROJECT_DISPLAY_NAMES
PROJECT_DISPLAY_NAMES["QuPathCancer100"]="Cancer100"
PROJECT_DISPLAY_NAMES["QuPathCancer200"]="Cancer200"
PROJECT_DISPLAY_NAMES["QuPathCancer300"]="Cancer300"
PROJECT_DISPLAY_NAMES["QuPathNoCancer100"]="NoCancer100"
PROJECT_DISPLAY_NAMES["QuPathNoCancer200"]="NoCancer200"

print_status "Projects to process (in order): ${PROJECT_DIRS[*]}"
print_status "Using symbolic link redirection for project-specific output"

# Initialize counters
TOTAL_PROJECTS=${#PROJECT_DIRS[@]}
COMPLETED_PROJECTS=0
FAILED_PROJECTS=0
START_TIME=$(date +%s)

print_status "Starting processing of $TOTAL_PROJECTS projects..."
echo "======================================================================="

# Function to setup output redirection for project
setup_output_redirection() {
    local project_display_name="$1"
    
    # Create project-specific directory
    mkdir -p "output/tiles_${project_display_name}"
    
    # Remove existing tiles directory if it exists
    if [[ -e "output/tiles" ]]; then
        rm -rf "output/tiles"
    fi
    
    # Create symbolic link to redirect output
    ln -s "tiles_${project_display_name}" "output/tiles"
    
    print_status "Output redirected to: output/tiles_${project_display_name}"
}

# Function to cleanup redirection
cleanup_redirection() {
    if [[ -L "output/tiles" ]]; then
        rm "output/tiles"
    fi
}

# Function to finalize project output
finalize_project_output() {
    local project_display_name="$1"
    
    # Remove the symbolic link
    cleanup_redirection
    
    # Rename to final directory name
    if [[ -d "output/tiles_${project_display_name}" ]]; then
        mv "output/tiles_${project_display_name}" "output/tiles_final_${project_display_name}"
    fi
}

# Function to handle interruption
handle_interruption() {
    echo ""
    print_warning "Process interrupted by user (Ctrl+C)"
    cleanup_redirection
    print_warning "Log saved to: $LOG_FILE"
    print_status "Partial results may be available in output/"
    exit 130
}

# Set trap to handle interruption
trap handle_interruption INT

# Process each project sequentially
PROJECT_NUMBER=0
for PROJECT_DIR in "${PROJECT_DIRS[@]}"; do
    PROJECT_DISPLAY_NAME="${PROJECT_DISPLAY_NAMES[$PROJECT_DIR]}"
    PROJECT_NUMBER=$((PROJECT_NUMBER + 1))
    PROJECT_PATH="${BASE_DIR}/${PROJECT_DIR}/project.qpproj"
    
    echo ""
    print_status "Processing project $PROJECT_NUMBER/$TOTAL_PROJECTS: $PROJECT_DISPLAY_NAME"
    print_status "Project path: $PROJECT_PATH"
    
    # Check if project exists
    if [[ ! -f "$PROJECT_PATH" ]]; then
        print_error "Project file not found: $PROJECT_PATH"
        FAILED_PROJECTS=$((FAILED_PROJECTS + 1))
        continue
    fi
    
    # Setup output redirection for this project
    setup_output_redirection "$PROJECT_DISPLAY_NAME"
    
    # Record start time for this project
    PROJECT_START_TIME=$(date +%s)
    
    # Run tile extraction using batch script with -p option
    print_status "Starting tile extraction for $PROJECT_DISPLAY_NAME..."
    print_status "Command: $BATCH_SCRIPT -p $PROJECT_PATH"
    echo ""
    
    if "$BATCH_SCRIPT" -p "$PROJECT_PATH"; then
        # Calculate processing time
        PROJECT_END_TIME=$(date +%s)
        PROJECT_DURATION=$((PROJECT_END_TIME - PROJECT_START_TIME))
        
        echo ""
        print_success "Successfully completed $PROJECT_DISPLAY_NAME ($PROJECT_DIR) in ${PROJECT_DURATION}s"
        COMPLETED_PROJECTS=$((COMPLETED_PROJECTS + 1))
        
        # Finalize project output
        finalize_project_output "$PROJECT_DISPLAY_NAME"
        
        # Show some stats about extracted tiles
        if [[ -d "output/tiles_final_$PROJECT_DISPLAY_NAME" ]]; then
            TILE_COUNT=$(find "output/tiles_final_$PROJECT_DISPLAY_NAME" -name "*.jpg" 2>/dev/null | wc -l)
            print_success "Final count: $TILE_COUNT tiles extracted for $PROJECT_DISPLAY_NAME"
        fi
    else
        print_error "Failed to process $PROJECT_DISPLAY_NAME ($PROJECT_DIR)"
        FAILED_PROJECTS=$((FAILED_PROJECTS + 1))
        cleanup_redirection
        print_warning "Continuing with next project..."
    fi
    
    # Show progress
    REMAINING_PROJECTS=$((TOTAL_PROJECTS - PROJECT_NUMBER))
    if [[ $REMAINING_PROJECTS -gt 0 ]]; then
        print_status "Progress: $PROJECT_NUMBER/$TOTAL_PROJECTS completed, $REMAINING_PROJECTS remaining"
    fi
    
    echo "----------------------------------------------------------------------"
done

# Final cleanup
cleanup_redirection

# Organize final output directories
print_status "Organizing final output structure..."
mkdir -p "output/tiles"
for PROJECT_DIR in "${PROJECT_DIRS[@]}"; do
    PROJECT_DISPLAY_NAME="${PROJECT_DISPLAY_NAMES[$PROJECT_DIR]}"
    if [[ -d "output/tiles_final_$PROJECT_DISPLAY_NAME" ]]; then
        mv "output/tiles_final_$PROJECT_DISPLAY_NAME" "output/tiles/$PROJECT_DISPLAY_NAME"
    fi
done

# Calculate total processing time
END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))
HOURS=$((TOTAL_DURATION / 3600))
MINUTES=$(((TOTAL_DURATION % 3600) / 60))
SECONDS=$((TOTAL_DURATION % 60))

echo ""
echo "======================================================================="
print_status "SEQUENTIAL TILING COMPLETED"
print_status "OUTPUT ORGANIZATION BY PROJECT"
echo "======================================================================="

print_status "Final Summary:"
echo "  • Total projects: $TOTAL_PROJECTS"
echo "  • Successfully completed: $COMPLETED_PROJECTS"
echo "  • Failed: $FAILED_PROJECTS"
echo "  • Total processing time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "  • Log file: $LOG_FILE"

# Show output directory structure
print_status "Output Directory Structure:"
if [[ -d "output/tiles" ]]; then
    echo "output/tiles/"
    for PROJECT_DIR in "${PROJECT_DIRS[@]}"; do
        PROJECT_DISPLAY_NAME="${PROJECT_DISPLAY_NAMES[$PROJECT_DIR]}"
        if [[ -d "output/tiles/$PROJECT_DISPLAY_NAME" ]]; then
            TILE_COUNT=$(find "output/tiles/$PROJECT_DISPLAY_NAME" -name "*.jpg" 2>/dev/null | wc -l)
            echo "  ├── $PROJECT_DISPLAY_NAME/ ($TILE_COUNT tiles)"
            
            # Show first few subdirectories as examples
            find "output/tiles/$PROJECT_DISPLAY_NAME" -maxdepth 1 -type d | head -3 | tail -2 | while read dir; do
                subdir_name=$(basename "$dir")
                if [[ "$subdir_name" != "$PROJECT_DISPLAY_NAME" ]]; then
                    echo "  │   └── $subdir_name/"
                fi
            done
        fi
    done
fi

if [[ $FAILED_PROJECTS -eq 0 ]]; then
    print_success "All projects completed successfully!"
    print_success "Tiles organized by project in output/tiles/"
else
    print_warning "$FAILED_PROJECTS project(s) failed. Check the log for details."
fi

print_status "Sequential tile extraction finished." 