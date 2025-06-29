#!/bin/bash

# Sequential StarDist Cell Segmentation for All Projects
# This script runs cell segmentation on multiple QuPath projects sequentially
# Created: $(date)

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
LOG_FILE="stardist_sequential_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE")
exec 2>&1

print_status "Starting sequential StarDist cell segmentation for all projects"
print_status "Log file: $LOG_FILE"

# Base directory and script path
BASE_DIR="/u/trinhvq/Documents/maxencepelloux/STUDY1"
SCRIPT_PATH="./run_pipeline_01_unified_stardist.sh"

# Check if script exists
if [[ ! -f "$SCRIPT_PATH" ]]; then
    print_error "StarDist script not found: $SCRIPT_PATH"
    exit 1
fi

# Define projects to process
PROJECTS=(
    "QuPathCancer200"
    "QuPathCancer300" 
    "QuPathNoCancer100"
    "QuPathNoCancer200"
)

print_status "Projects to process: ${PROJECTS[*]}"
print_status "Processing mode: Sequential (one after another)"
print_status "GPU acceleration: Enabled"

# Initialize counters
TOTAL_PROJECTS=${#PROJECTS[@]}
COMPLETED_PROJECTS=0
FAILED_PROJECTS=0
START_TIME=$(date +%s)

print_status "Starting processing of $TOTAL_PROJECTS projects..."
echo "======================================================================="

# Process each project sequentially
for i in "${!PROJECTS[@]}"; do
    PROJECT_NAME="${PROJECTS[i]}"
    PROJECT_NUMBER=$((i + 1))
    PROJECT_PATH="${BASE_DIR}/${PROJECT_NAME}/project.qpproj"
    
    echo ""
    print_status "Processing project $PROJECT_NUMBER/$TOTAL_PROJECTS: $PROJECT_NAME"
    print_status "Project path: $PROJECT_PATH"
    
    # Check if project exists
    if [[ ! -f "$PROJECT_PATH" ]]; then
        print_error "Project file not found: $PROJECT_PATH"
        FAILED_PROJECTS=$((FAILED_PROJECTS + 1))
        continue
    fi
    
    # Record start time for this project
    PROJECT_START_TIME=$(date +%s)
    
    # Run StarDist segmentation
    print_status "Starting StarDist segmentation for $PROJECT_NAME..."
    
    if "$SCRIPT_PATH" -p "$PROJECT_PATH" -q -v -m gpu; then
        # Calculate processing time
        PROJECT_END_TIME=$(date +%s)
        PROJECT_DURATION=$((PROJECT_END_TIME - PROJECT_START_TIME))
        
        print_success "Successfully completed $PROJECT_NAME in ${PROJECT_DURATION}s"
        COMPLETED_PROJECTS=$((COMPLETED_PROJECTS + 1))
    else
        print_error "Failed to process $PROJECT_NAME"
        FAILED_PROJECTS=$((FAILED_PROJECTS + 1))
        print_warning "Continuing with next project..."
    fi
    
    # Show progress
    REMAINING_PROJECTS=$((TOTAL_PROJECTS - PROJECT_NUMBER))
    if [[ $REMAINING_PROJECTS -gt 0 ]]; then
        print_status "Progress: $PROJECT_NUMBER/$TOTAL_PROJECTS completed, $REMAINING_PROJECTS remaining"
    fi
    
    echo "----------------------------------------------------------------------"
done

# Calculate total processing time
END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))
HOURS=$((TOTAL_DURATION / 3600))
MINUTES=$(((TOTAL_DURATION % 3600) / 60))
SECONDS=$((TOTAL_DURATION % 60))

echo ""
echo "======================================================================="
print_status "SEQUENTIAL PROCESSING COMPLETED"
echo "======================================================================="

print_status "Final Summary:"
echo "  • Total projects: $TOTAL_PROJECTS"
echo "  • Successfully completed: $COMPLETED_PROJECTS"
echo "  • Failed: $FAILED_PROJECTS"
echo "  • Total processing time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "  • Log file: $LOG_FILE"

if [[ $FAILED_PROJECTS -eq 0 ]]; then
    print_success "All projects completed successfully!"
else
    print_warning "$FAILED_PROJECTS project(s) failed. Check the log for details."
fi

print_status "Sequential StarDist processing finished." 