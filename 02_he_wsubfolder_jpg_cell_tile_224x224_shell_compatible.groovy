/*
 * Copyright (c) 2024 Maxence PELLOUX
 * All rights reserved.
 *
 * This script is part of the PANK thesis project and implements the second step
 * of the cell segmentation pipeline, extracting 224x224 pixel patches centered
 * around detected cell centroids from H&E stained images.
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
// Declare at script level (not inside a class definition or method)
PATCH_SIZE = 224        // Size of the patches in pixels
MAGNIFICATION = 20.0    // Target magnification for the patches
OUTPUT_DIR = "output/tiles"  // Base output directory (relative to current working directory)

/**
 * Parse command line arguments
 * @return Map containing parsed arguments
 */
def parseArguments() {
    // No arguments needed for this version since we're using the current image
    return [:]
}

/**
 * Validates and creates the output directory structure
 * @param imageName Name of the current image
 * @return File object representing the output directory
 */
def setupOutputDirectory(String imageName) {
    def outputDir = new File(OUTPUT_DIR, imageName)
    if (!outputDir.exists()) {
        outputDir.mkdirs()
    }
    return outputDir
}

/**
 * Calculates the downsample factor based on base and desired magnification
 * @param server Current image server
 * @return double representing the downsample factor
 */
def calculateDownsample(ImageServer server) {
    def baseMagnification = server.getMetadata().getMagnification()
    if (baseMagnification == null || Double.isNaN(baseMagnification) || baseMagnification <= 0) {
        print "Base magnification unavailable or invalid. Using default = ${MAGNIFICATION}"
        baseMagnification = MAGNIFICATION
    }

    def downsample = baseMagnification / MAGNIFICATION
    if (Double.isNaN(downsample) || downsample <= 0) {
        print "Invalid downsample (${downsample}). Using 1.0 instead."
        downsample = 1.0
    }
    return downsample
}

/**
 * Gets all detections in the hierarchy
 * @param imageData The image data containing the hierarchy
 * @return List of detection objects
 */
def getAllDetections(imageData) {
    def hierarchy = imageData.getHierarchy()
    // Use the correct method to get all detections from the hierarchy
    return hierarchy.getDetectionObjects()
}

/**
 * Explicitly save the current image data to the project
 * @param imageData The current image data to save
 */
def saveImageData(imageData) {
    def project = getProject()
    if (project == null) {
        print "Error: Cannot save - no project available"
        return
    }
    
    def entry = project.getEntry(imageData)
    if (entry == null) {
        print "Error: Cannot save - no project entry found for current image"
        return
    }
    
    print "Saving changes to project..."
    entry.saveImageData(imageData)
    project.syncChanges()
    print "Project saved successfully"
}

/**
 * Main execution function for patch extraction
 */
def runPatchExtraction() {
    // No need to parse arguments - we're using the current image
    
    // Get the current image data (already loaded by QuPath's --image parameter)
    def imageData = getCurrentImageData()
    if (imageData == null) {
        print "Error: No image is currently loaded"
        return
    }
    
    // Get the image server and name
    def server = imageData.getServer()
    def imageName = GeneralTools.stripExtension(server.getMetadata().getName())
    
    // Setup output directory
    def outputDir = setupOutputDirectory(imageName)
    
    // Get image dimensions
    def imageWidth = server.getWidth()
    def imageHeight = server.getHeight()
    
    // Calculate downsample factor
    def downsample = calculateDownsample(server)
    
    // Define patch size from configuration
    def patchSize = (int)(PATCH_SIZE * downsample)
    def halfPatchSize = (int)(PATCH_SIZE / 2 * downsample)
    
    // Get all detections directly (rather than through annotations)
    def detections = getAllDetections(imageData)
    def totalCells = detections.size()
    
    if (totalCells == 0) {
        print "Error: No cell detections found in the image. Please run the cell detection script first."
        return
    }
    
    print "Found ${totalCells} cell detections in the image"
    print "Starting tile extraction (224x224 patches)..."
    print "=" * 60
    
    // Process each detection
    def startTime = System.currentTimeMillis()
    def processedCells = 0
    def counter = 0
    def lastProgressTime = startTime
    
    // Create a default folder for all cells
    def cellsOutputDir = new File(outputDir, "all_cells")
    if (!cellsOutputDir.exists()) {
        cellsOutputDir.mkdirs()
    }
    
    for (detection in detections) {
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
                String.format("cell_%d_%d_%06d.jpg", centroidX, centroidY, counter)
            )
            
            ImageWriterTools.writeImageRegion(server, region, outputFile.getAbsolutePath())
            counter++
        }
        
        // Report enhanced progress with timing
        def currentTime = System.currentTimeMillis()
        if (processedCells % Math.max(100, (int)(totalCells.intValue()/10)) == 0 || processedCells == totalCells) {
            def progress = (processedCells / totalCells * 100).round(1)
            def elapsedSeconds = (currentTime - startTime) / 1000.0
            def cellsPerSecond = processedCells / Math.max(elapsedSeconds as double, 0.1 as double)
            def tilesExtracted = counter
            def estimatedTotal = elapsedSeconds * totalCells / processedCells
            def remainingSeconds = Math.max(estimatedTotal - elapsedSeconds, 0.0 as double)
            
            print "Progress: ${progress}% | ${processedCells}/${totalCells} cells | ${tilesExtracted} tiles | ${cellsPerSecond.round(1)} cells/s | ETA: ${(remainingSeconds/60).round(1)}min"
        }
    }
    
    // Save any changes to the project
    saveImageData(imageData)
    
    // Final summary with timing
    def totalTime = (System.currentTimeMillis() - startTime) / 1000.0
    def avgTimePerCell = totalTime / Math.max(processedCells as int, 1 as int)
    def successRate = (counter / Math.max(totalCells.intValue(), 1 as int) * 100).round(1)
    
    print "=" * 60
    if (counter > 0) {
        print "✓ Tile extraction completed successfully!"
        print "Summary:"
        print "  • Total cells processed: ${processedCells}/${totalCells}"
        print "  • Tiles extracted: ${counter}"
        print "  • Success rate: ${successRate}%"
        print "  • Processing time: ${totalTime.round(1)}s (${(totalTime/60).round(1)}min)"
        print "  • Average time per cell: ${(avgTimePerCell*1000).round(1)}ms"
        print "  • Output directory: ${cellsOutputDir.getAbsolutePath()}"
    } else {
        print "⚠ Tile extraction completed but no patches were extracted."
        print "  Please check that cell detection was successful."
        print "  Processing time: ${totalTime.round(1)}s"
    }
}

// Execute the main function
runPatchExtraction()
