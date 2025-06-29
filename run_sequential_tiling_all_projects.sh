#!/bin/bash

# Sequential Tile Extraction for All Projects
# This script runs tile extraction on multiple QuPath projects sequentially
# with project-organized output directories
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
LOG_FILE="tiling_sequential_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE")
exec 2>&1

print_status "Starting sequential tile extraction for all projects"
print_status "Log file: $LOG_FILE"

# Base directory and script path
BASE_DIR="/u/trinhvq/Documents/maxencepelloux/STUDY1"
SCRIPT_PATH="./run_pipeline_02_batch_tiling.sh"
GROOVY_SCRIPT="./02_he_wsubfolder_jpg_cell_tile_224x224_shell_compatible.groovy"

# Check if scripts exist
if [[ ! -f "$SCRIPT_PATH" ]]; then
    print_error "Tiling script not found: $SCRIPT_PATH"
    exit 1
fi

if [[ ! -f "$GROOVY_SCRIPT" ]]; then
    print_error "Groovy tiling script not found: $GROOVY_SCRIPT"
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
print_status "Processing mode: Sequential (one after another)"
print_status "Output organization: Per-project subdirectories"

# Initialize counters
TOTAL_PROJECTS=${#PROJECT_DIRS[@]}
COMPLETED_PROJECTS=0
FAILED_PROJECTS=0
START_TIME=$(date +%s)

print_status "Starting processing of $TOTAL_PROJECTS projects..."
echo "======================================================================="

# Function to create project-specific Groovy script with real-time feedback
create_project_groovy_script() {
    local project_display_name="$1"
    local temp_script="temp_tiling_${project_display_name}.groovy"
    
    # Create enhanced script with real-time feedback
    cat > "$temp_script" << 'EOF'
/*
 * Enhanced Tile Extraction Script with Real-time Feedback
 * Auto-generated for project-specific output organization
 */

import qupath.lib.images.servers.ImageServer
import qupath.lib.images.writers.ImageWriterTools
import qupath.lib.regions.RegionRequest
import qupath.lib.common.GeneralTools
import qupath.lib.objects.PathAnnotationObject
import qupath.lib.objects.PathObject
import qupath.lib.objects.PathDetectionObject
import qupath.lib.images.ImageData
import qupath.lib.projects.Project
import qupath.lib.images.servers.ImageServerProvider

// Configuration parameters for patch extraction
PATCH_SIZE = 224        // Size of the patches in pixels
MAGNIFICATION = 20.0    // Target magnification for the patches
OUTPUT_DIR = "output/tiles/PROJECT_NAME_PLACEHOLDER"  // Will be replaced

/**
 * Main execution function for patch extraction with real-time feedback
 */
def runPatchExtraction() {
    def project = getProject()
    if (project == null) {
        println "ERROR: No project is open"
        return
    }
    
    def imageList = project.getImageList()
    def totalImages = imageList.size()
    
    println "=" * 80
    println "STARTING TILE EXTRACTION FOR PROJECT"
    println "Total images to process: ${totalImages}"
    println "Output directory: ${OUTPUT_DIR}"
    println "=" * 80
    
    def processedImages = 0
    def totalTilesExtracted = 0
    def projectStartTime = System.currentTimeMillis()
    
    imageList.eachWithIndex { entry, imageIndex ->
        def imageNumber = imageIndex + 1
        
        println ""
        println "▶ Processing image ${imageNumber}/${totalImages}"
        
        try {
            def imageData = entry.readImageData()
            def server = imageData.getServer()
            def imageName = GeneralTools.stripExtension(server.getMetadata().getName())
            
            println "  Image: ${imageName}"
            
            // Setup output directory for this image
            def imageOutputDir = new File(OUTPUT_DIR, imageName)
            if (!imageOutputDir.exists()) {
                imageOutputDir.mkdirs()
            }
            
            // Get image dimensions
            def imageWidth = server.getWidth()
            def imageHeight = server.getHeight()
            
            // Calculate downsample factor
            def baseMagnification = server.getMetadata().getMagnification()
            if (baseMagnification == null || Double.isNaN(baseMagnification) || baseMagnification <= 0) {
                baseMagnification = MAGNIFICATION
            }
            def downsample = baseMagnification / MAGNIFICATION
            if (Double.isNaN(downsample) || downsample <= 0) {
                downsample = 1.0
            }
            
            // Define patch size
            def patchSize = (int)(PATCH_SIZE * downsample)
            def halfPatchSize = (int)(PATCH_SIZE / 2 * downsample)
            
            // Get all detections
            def hierarchy = imageData.getHierarchy()
            def detections = hierarchy.getDetectionObjects()
            def totalCells = detections.size()
            
            if (totalCells == 0) {
                println "  ⚠ No cell detections found - skipping"
                return
            }
            
            println "  Found ${totalCells} cell detections"
            
            // Create cells output directory
            def cellsOutputDir = new File(imageOutputDir, "all_cells")
            if (!cellsOutputDir.exists()) {
                cellsOutputDir.mkdirs()
            }
            
            // Process each detection with progress feedback
            def imageStartTime = System.currentTimeMillis()
            def processedCells = 0
            def tilesExtracted = 0
            def lastProgressUpdate = 0
            
            detections.eachWithIndex { detection, cellIndex ->
                processedCells++
                def centroidX = (int)detection.getROI().getCentroidX()
                def centroidY = (int)detection.getROI().getCentroidY()
                
                // Calculate patch coordinates
                def x = centroidX - halfPatchSize
                def y = centroidY - halfPatchSize
                
                // Check boundaries and save patch
                if (x >= 0 && y >= 0 && x + patchSize <= imageWidth && y + patchSize <= imageHeight) {
                    def region = RegionRequest.createInstance(
                        server.getPath(),
                        downsample,
                        x,
                        y,
                        patchSize,
                        patchSize
                    )
                    
                    def outputFile = new File(
                        cellsOutputDir,
                        String.format("cell_%d_%d_%06d.jpg", centroidX, centroidY, tilesExtracted)
                    )
                    
                    ImageWriterTools.writeImageRegion(server, region, outputFile.getAbsolutePath())
                    tilesExtracted++
                }
                
                // Progress feedback every 10% or every 1000 cells
                def progressInterval = Math.max(100, (int)(totalCells/10))
                if (processedCells % progressInterval == 0 || processedCells == totalCells) {
                    def progress = (processedCells / totalCells * 100).round(1)
                    def currentTime = System.currentTimeMillis()
                    def elapsedSeconds = (currentTime - imageStartTime) / 1000.0
                    def cellsPerSecond = processedCells / Math.max(elapsedSeconds, 0.1)
                    
                    print "    Progress: ${progress}% (${processedCells}/${totalCells} cells) | "
                    print "${tilesExtracted} tiles | ${cellsPerSecond.round(1)} cells/s"
                    
                    if (processedCells < totalCells) {
                        def estimatedTotal = elapsedSeconds * totalCells / processedCells
                        def remainingSeconds = Math.max(estimatedTotal - elapsedSeconds, 0)
                        print " | ETA: ${(remainingSeconds/60).round(1)}min"
                    }
                    println ""
                }
            }
            
            def imageTime = (System.currentTimeMillis() - imageStartTime) / 1000.0
            println "  ✓ Completed ${imageName}: ${tilesExtracted} tiles in ${imageTime.round(1)}s"
            
            totalTilesExtracted += tilesExtracted
            processedImages++
            
            // Save changes
            entry.saveImageData(imageData)
            
        } catch (Exception e) {
            println "  ✗ Error processing image ${imageNumber}: ${e.getMessage()}"
            e.printStackTrace()
        }
        
        // Overall progress
        def overallProgress = (imageNumber / totalImages * 100).round(1)
        def projectElapsed = (System.currentTimeMillis() - projectStartTime) / 1000.0
        println "  📊 Overall progress: ${overallProgress}% (${imageNumber}/${totalImages} images)"
        
        if (imageNumber < totalImages) {
            def avgTimePerImage = projectElapsed / imageNumber
            def remainingImages = totalImages - imageNumber
            def estimatedRemaining = (avgTimePerImage * remainingImages) / 60.0
            println "  ⏱ Estimated time remaining: ${estimatedRemaining.round(1)} minutes"
        }
    }
    
    def totalTime = (System.currentTimeMillis() - projectStartTime) / 1000.0
    
    println ""
    println "=" * 80
    println "TILE EXTRACTION COMPLETED"
    println "=" * 80
    println "Images processed: ${processedImages}/${totalImages}"
    println "Total tiles extracted: ${totalTilesExtracted}"
    println "Total processing time: ${(totalTime/60).round(1)} minutes"
    println "Average tiles per image: ${processedImages > 0 ? (totalTilesExtracted/processedImages).round(0) : 0}"
    println "Output directory: ${OUTPUT_DIR}"
    println "=" * 80
}

// Execute the main function
runPatchExtraction()
EOF

    # Replace the placeholder with actual project name
    sed -i "s|PROJECT_NAME_PLACEHOLDER|${project_display_name}|g" "$temp_script"
    
    echo "$temp_script"
}

# Function to cleanup temporary scripts
cleanup_temp_scripts() {
    rm -f temp_tiling_*.groovy
}

# Set trap to cleanup on exit
trap cleanup_temp_scripts EXIT

# Process each project sequentially
PROJECT_NUMBER=0
for PROJECT_DIR in "${PROJECT_DIRS[@]}"; do
    PROJECT_DISPLAY_NAME="${PROJECT_DISPLAY_NAMES[$PROJECT_DIR]}"
    PROJECT_NUMBER=$((PROJECT_NUMBER + 1))
    PROJECT_PATH="${BASE_DIR}/${PROJECT_DIR}/project.qpproj"
    
    echo ""
    print_status "Processing project $PROJECT_NUMBER/$TOTAL_PROJECTS: $PROJECT_DISPLAY_NAME"
    print_status "Project path: $PROJECT_PATH"
    print_status "Output directory: output/tiles/$PROJECT_DISPLAY_NAME"
    
    # Check if project exists
    if [[ ! -f "$PROJECT_PATH" ]]; then
        print_error "Project file not found: $PROJECT_PATH"
        FAILED_PROJECTS=$((FAILED_PROJECTS + 1))
        continue
    fi
    
    # Create project-specific output directory
    PROJECT_OUTPUT_DIR="output/tiles/$PROJECT_DISPLAY_NAME"
    mkdir -p "$PROJECT_OUTPUT_DIR"
    print_status "Created output directory: $PROJECT_OUTPUT_DIR"
    
    # Create temporary project-specific Groovy script
    TEMP_GROOVY_SCRIPT=$(create_project_groovy_script "$PROJECT_DISPLAY_NAME")
    print_status "Created temporary script: $TEMP_GROOVY_SCRIPT"
    
    # Record start time for this project
    PROJECT_START_TIME=$(date +%s)
    
    # Run tile extraction with custom script and real-time feedback
    print_status "Starting tile extraction for $PROJECT_DISPLAY_NAME..."
    print_status "Real-time progress will be displayed below:"
    echo ""
    
    # Use QuPath directly with the temporary script (allow real-time output)
    QUPATH_PATH="${QUPATH_PATH:-/u/trinhvq/Documents/maxencepelloux/qupath_cpu_build_0.6.0/qupath/build/install/QuPath/bin/QuPath}"
    
    if "$QUPATH_PATH" script --project="$PROJECT_PATH" "$TEMP_GROOVY_SCRIPT" 2>&1; then
        # Calculate processing time
        PROJECT_END_TIME=$(date +%s)
        PROJECT_DURATION=$((PROJECT_END_TIME - PROJECT_START_TIME))
        
        echo ""
        print_success "Successfully completed $PROJECT_DISPLAY_NAME in ${PROJECT_DURATION}s"
        COMPLETED_PROJECTS=$((COMPLETED_PROJECTS + 1))
        
        # Show some stats about extracted tiles
        if [[ -d "$PROJECT_OUTPUT_DIR" ]]; then
            TILE_COUNT=$(find "$PROJECT_OUTPUT_DIR" -name "*.jpg" | wc -l)
            print_success "Final count: $TILE_COUNT tiles extracted for $PROJECT_DISPLAY_NAME"
        fi
    else
        print_error "Failed to process $PROJECT_DISPLAY_NAME"
        FAILED_PROJECTS=$((FAILED_PROJECTS + 1))
        print_warning "Continuing with next project..."
    fi
    
    # Cleanup temporary script for this project
    rm -f "$TEMP_GROOVY_SCRIPT"
    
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