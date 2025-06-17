#!/usr/bin/env python3
"""
Export QC Thumbnails for Outlier Slides

This script exports QC thumbnails for the 20 specific slides that have
feature files but no tiles, to help understand what happened during
feature extraction.
"""

import os
import subprocess
import sys
import time
from pathlib import Path
import json
from urllib.parse import urlparse

def find_slide_in_project(project_path, slide_name):
    """Find if a slide exists in a QuPath project and return its data directory"""
    data_dir = os.path.join(project_path, "data")
    
    if not os.path.exists(data_dir):
        return None
    
    # Iterate through numbered subdirectories
    for subdir in os.listdir(data_dir):
        subdir_path = os.path.join(data_dir, subdir)
        if os.path.isdir(subdir_path) and subdir.isdigit():
            server_json = os.path.join(subdir_path, "server.json")
            
            if os.path.exists(server_json):
                try:
                    with open(server_json, 'r') as f:
                        data = json.load(f)
                    
                    uri = data.get('builder', {}).get('uri', '')
                    if uri.startswith('file:'):
                        parsed_uri = urlparse(uri)
                        file_path = Path(parsed_uri.path)
                        found_slide_name = file_path.stem
                        
                        if found_slide_name == slide_name:
                            return subdir_path
                
                except Exception as e:
                    print(f"Error processing {server_json}: {e}")
    
    return None

def create_single_slide_qc_script(slide_name, output_dir):
    """Create a Groovy script to export QC for a single specific slide"""
    script_content = f'''/*
 * QC Export for Single Slide: {slide_name}
 * Generated automatically for outlier analysis
 */

import qupath.lib.images.ImageData
import qupath.lib.projects.Project
import qupath.lib.common.GeneralTools
import qupath.lib.images.servers.ImageServer
import qupath.lib.regions.RegionRequest
import qupath.lib.objects.PathObject
import qupath.lib.objects.classes.PathClass
import javax.imageio.ImageIO
import java.awt.image.BufferedImage
import java.awt.Graphics2D
import java.awt.Color
import java.awt.BasicStroke
import java.awt.RenderingHints
import java.awt.geom.Ellipse2D

// Configuration
def TARGET_SLIDE_NAME = "{slide_name}"
def QC_OUTPUT_DIR = "{output_dir}"
def THUMBNAIL_WIDTH = 2048
def TRIDENT_STROKE_WIDTH = 8.0f
def CELL_STROKE_WIDTH = 1.0f
def CELL_RADIUS = 3.0f
def TRIDENT_COLOR = Color.GREEN
def CELL_COLOR = Color.RED
def NUCLEUS_COLOR = Color.CYAN
def TRIDENT_CLASS_NAME = "Tissue (TRIDENT)"
def NUCLEUS_CLASS_NAME = "Nucleus"

println "Looking for slide: $TARGET_SLIDE_NAME"

def outputDirectory = new File(QC_OUTPUT_DIR)
if (!outputDirectory.exists()) {{
    outputDirectory.mkdirs()
    println "Created output directory: ${{outputDirectory.getAbsolutePath()}}"
}}

def project = getProject()
if (project == null) {{
    println "Error: No QuPath project is currently open."
    return
}}

def targetImageData = null
def targetImageName = null

// Find the specific slide
for (entry in project.getImageList()) {{
    def imageData = entry.readImageData()
    def server = imageData.getServer()
    def imageName = GeneralTools.stripExtension(server.getMetadata().getName())
    
    if (imageName == TARGET_SLIDE_NAME) {{
        targetImageData = imageData
        targetImageName = imageName
        println "Found target slide: $imageName"
        break
    }}
}}

if (targetImageData == null) {{
    println "ERROR: Target slide '$TARGET_SLIDE_NAME' not found in project"
    return
}}

try {{
    def server = targetImageData.getServer()
    def hierarchy = targetImageData.getHierarchy()
    
    println "Processing slide: $targetImageName"
    
    // Get TRIDENT annotations
    def tridentClass = getPathClass(TRIDENT_CLASS_NAME)
    def tridentAnnotations = []
    
    if (tridentClass != null) {{
        tridentAnnotations = hierarchy.getAnnotationObjects().findAll {{ 
            it.getPathClass() == tridentClass 
        }}
    }}
    
    // If no exact match, try flexible matching
    if (tridentAnnotations.isEmpty()) {{
        tridentAnnotations = hierarchy.getAnnotationObjects().findAll {{ annotation ->
            def className = annotation.getPathClass()?.getName()
            return className != null && className.toLowerCase().contains("trident")
        }}
    }}
    
    // Get all cell detections
    def nucleusClass = getPathClass(NUCLEUS_CLASS_NAME)
    def allDetections = hierarchy.getDetectionObjects()
    def nucleusDetections = []
    def otherDetections = []
    
    allDetections.each {{ detection ->
        if (detection.getPathClass() == nucleusClass) {{
            nucleusDetections.add(detection)
        }} else {{
            otherDetections.add(detection)
        }}
    }}
    
    def totalDetections = allDetections.size()
    
    println "  Found ${{tridentAnnotations.size()}} TRIDENT annotations"
    println "  Found $totalDetections cell detections (${{nucleusDetections.size()}} nucleus, ${{otherDetections.size()}} other)"
    
    // Calculate downsample
    def downsample = server.getWidth() / THUMBNAIL_WIDTH
    if (downsample < 1) downsample = 1
    
    // Create region request
    def region = RegionRequest.createInstance(
        server.getPath(),
        downsample,
        0, 0,
        server.getWidth(),
        server.getHeight()
    )
    
    // Read the image
    def img = server.readRegion(region)
    
    // Convert to BufferedImage
    BufferedImage bufferedImg
    if (img instanceof BufferedImage) {{
        bufferedImg = img
    }} else {{
        bufferedImg = new BufferedImage(img.getWidth(), img.getHeight(), BufferedImage.TYPE_INT_RGB)
        bufferedImg.getGraphics().drawImage(img, 0, 0, null)
    }}
    
    // Draw overlays
    def g2d = bufferedImg.createGraphics()
    g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON)
    
    // Draw TRIDENT annotations
    if (!tridentAnnotations.isEmpty()) {{
        g2d.setColor(TRIDENT_COLOR)
        g2d.setStroke(new BasicStroke(TRIDENT_STROKE_WIDTH))
        
        tridentAnnotations.each {{ annotation ->
            def roi = annotation.getROI()
            if (roi != null) {{
                def shape = roi.getShape()
                def transform = java.awt.geom.AffineTransform.getScaleInstance(
                    1.0/downsample, 1.0/downsample
                )
                def scaledShape = transform.createTransformedShape(shape)
                g2d.draw(scaledShape)
            }}
        }}
    }}
    
    // Draw cell detections
    if (!allDetections.isEmpty()) {{
        g2d.setStroke(new BasicStroke(CELL_STROKE_WIDTH))
        
        // Draw nucleus detections in cyan
        g2d.setColor(NUCLEUS_COLOR)
        nucleusDetections.each {{ detection ->
            def roi = detection.getROI()
            if (roi != null) {{
                def centroidX = roi.getCentroidX()
                def centroidY = roi.getCentroidY()
                def x = (centroidX / downsample) - CELL_RADIUS
                def y = (centroidY / downsample) - CELL_RADIUS
                def circle = new Ellipse2D.Double(x, y, CELL_RADIUS * 2, CELL_RADIUS * 2)
                g2d.fill(circle)
            }}
        }}
        
        // Draw other detections in red
        g2d.setColor(CELL_COLOR)
        otherDetections.each {{ detection ->
            def roi = detection.getROI()
            if (roi != null) {{
                def centroidX = roi.getCentroidX()
                def centroidY = roi.getCentroidY()
                def x = (centroidX / downsample) - CELL_RADIUS
                def y = (centroidY / downsample) - CELL_RADIUS
                def circle = new Ellipse2D.Double(x, y, CELL_RADIUS * 2, CELL_RADIUS * 2)
                g2d.fill(circle)
            }}
        }}
    }}
    
    g2d.dispose()
    
    // Save the thumbnail
    def outputFile = new File(outputDirectory, "${{targetImageName}}_outlier_qc.jpg")
    ImageIO.write(bufferedImg, "jpg", outputFile)
    
    println "Exported QC thumbnail: ${{outputFile.getName()}}"
    
    // Create summary file
    def summaryFile = new File(outputDirectory, "${{targetImageName}}_summary.txt")
    def summaryWriter = summaryFile.newWriter()
    summaryWriter.writeLine("Outlier Slide QC Summary")
    summaryWriter.writeLine("Slide: $targetImageName")
    summaryWriter.writeLine("Generated: ${{new Date()}}")
    summaryWriter.writeLine("")
    summaryWriter.writeLine("ANNOTATIONS:")
    summaryWriter.writeLine("  TRIDENT annotations: ${{tridentAnnotations.size()}}")
    summaryWriter.writeLine("")
    summaryWriter.writeLine("CELL DETECTIONS:")
    summaryWriter.writeLine("  Total detections: $totalDetections")
    summaryWriter.writeLine("  Nucleus class: ${{nucleusDetections.size()}}")
    summaryWriter.writeLine("  Other detections: ${{otherDetections.size()}}")
    summaryWriter.writeLine("")
    summaryWriter.writeLine("STATUS:")
    if (tridentAnnotations.isEmpty()) {{
        summaryWriter.writeLine("  ⚠ No TRIDENT annotations found")
    }} else {{
        summaryWriter.writeLine("  ✓ TRIDENT annotations present")
    }}
    if (totalDetections == 0) {{
        summaryWriter.writeLine("  ⚠ No cell detections found")
    }} else {{
        summaryWriter.writeLine("  ✓ Cell detections present")
    }}
    summaryWriter.writeLine("")
    summaryWriter.writeLine("COLOR LEGEND:")
    summaryWriter.writeLine("  GREEN outlines = TRIDENT tissue annotations")
    summaryWriter.writeLine("  CYAN dots = Nucleus class detections")
    summaryWriter.writeLine("  RED dots = Other cell detections")
    summaryWriter.close()
    
    println "Summary saved: ${{summaryFile.getName()}}"
    
}} catch (Exception e) {{
    println "Error processing slide: ${{e.getMessage()}}"
    e.printStackTrace()
}}
'''
    return script_content

def main():
    print("================================================================================")
    print("EXPORT QC THUMBNAILS FOR OUTLIER SLIDES")
    print("================================================================================")
    
    # The 20 problematic slides
    outlier_slides = [
        "03000664-00773799-22HI055422-2-B02-7",
        "03000664-00773790-22HI055422-2-B02-6", 
        "03000664-00771114-22HI055605-1-A02-6",
        "03000664-00749787-22HI055422-1-A01-4",
        "03000664-00749784-22HI055422-2-B01-3",
        "03000664-00749781-22HI055422-2-B02-4",
        "03000664-00749322-22HI055423-1-A01-5",
        "03000664-00749295-22HI055423-1-A01-2",
        "03000664-00749268-22HI054954-1-A01-6",
        "03000664-00748758-22HI055422-2-B02-2",
        "03000664-00780333-22HI056639-1-A02-5",
        "03000664-00748743-22HI055422-2-B02-3",
        "03000664-00748707-22HI055422-2-B01-3",
        "03000664-00748698-22HI055422-2-B01-2",
        "03000664-00748671-22HI055422-1-A01-2",
        "03000664-00748659-22HI055422-1-A01-3",
        "03000664-00740985-22HI054203-1-A01-6",
        "03000664-00780324-22HI056639-1-A02-2",
        "03000664-00732954-22HI054598-1-A01-5",
        "03000664-00780318-22HI056639-1-A02-3"
    ]
    
    # Find QuPath projects in parent directory
    he_base_dir = ".."
    project_paths = []
    
    if not os.path.exists(he_base_dir):
        print(f"ERROR: Parent directory not found: {he_base_dir}")
        return 1
    
    # Check if parent directory contains QuPath projects
    qupath_projects = [d for d in os.listdir(he_base_dir) 
                     if d.startswith("QuPath_MP_PDAC") and 
                     os.path.isdir(os.path.join(he_base_dir, d))]
    
    if not qupath_projects:
        print("ERROR: No QuPath projects found in parent directory")
        print("Please make sure you're running this script from THESIS_PANK_DEV directory")
        return 1
    
    print(f"Found QuPath projects in: {os.path.abspath(he_base_dir)}")
    print(f"QuPath projects found: {qupath_projects}")
    
    for project_dir in os.listdir(he_base_dir):
        if project_dir.startswith("QuPath_MP_PDAC"):
            project_file = os.path.join(he_base_dir, project_dir, "project.qpproj")
            if os.path.exists(project_file):
                project_paths.append((project_dir, project_file))
    
    print(f"Found {len(project_paths)} QuPath projects")
    
    # Create output directory
    output_base_dir = "qc_outlier_thumbnails"
    os.makedirs(output_base_dir, exist_ok=True)
    
    # Find QuPath executable (prefer 0.6 for stability)
    # Check environment variables first, then fall back to common paths
    qupath_paths = []
    
    # Add paths from environment variables if they exist
    if os.environ.get('QUPATH_06_PATH'):
        qupath_paths.append(os.environ.get('QUPATH_06_PATH'))
    if os.environ.get('QUPATH_051_PATH'):
        qupath_paths.append(os.environ.get('QUPATH_051_PATH'))
    
    # Add server-specific paths (from dev_environment_template.txt)
    qupath_paths.extend([
        "/u/trinhvq/Documents/maxencepelloux/qupath_cpu_build_0.6.0/qupath/build/dist/QuPath/bin/QuPath",
        "/u/trinhvq/Documents/maxencepelloux/qupath_gpu_build_0.5.1/qupath/build/dist/QuPath/bin/QuPath",
        "./qupath_cpu_build_0.6.0/QuPath/bin/QuPath",
        "./qupath_gpu_build_0.5.1/QuPath/bin/QuPath"
    ])
    
    qupath_exe = None
    print(f"Checking {len(qupath_paths)} QuPath paths...")
    for path in qupath_paths:
        print(f"  Checking: {path}")
        
        # If path is a directory, look for QuPath executable inside it
        if os.path.isdir(path):
            # Show what files are actually in the directory
            try:
                files_in_dir = os.listdir(path)
                print(f"    Files in directory: {files_in_dir}")
            except PermissionError:
                print(f"    Cannot list directory contents (permission denied)")
                
            possible_executables = ["QuPath", "QuPath-0.6.0", "QuPath-0.5.1", "qupath"]
            for exe_name in possible_executables:
                exe_path = os.path.join(path, exe_name)
                if os.path.exists(exe_path) and os.access(exe_path, os.X_OK):
                    qupath_exe = exe_path
                    print(f"  ✅ Found executable QuPath: {exe_path}")
                    break
            if qupath_exe:
                break
            else:
                print(f"  ❌ Directory exists but no executable found inside")
        # If path is already a file, check if it's executable
        elif os.path.exists(path) and os.access(path, os.X_OK):
            qupath_exe = path
            print(f"  ✅ Found executable QuPath: {path}")
            break
        else:
            print(f"  ❌ Not found or not executable")
    
    if not qupath_exe:
        print("ERROR: No QuPath executable found")
        print("Available paths checked:")
        for path in qupath_paths:
            print(f"  - {path}")
        return 1
    
    print(f"Using QuPath: {qupath_exe}")
    
    # Process each outlier slide
    successful_exports = 0
    failed_exports = 0
    
    for i, slide_name in enumerate(outlier_slides, 1):
        print(f"\n{i:2d}. Processing slide: {slide_name}")
        
        # Find which project contains this slide
        found_project = None
        for project_name, project_file in project_paths:
            slide_data_dir = find_slide_in_project(os.path.dirname(project_file), slide_name)
            if slide_data_dir:
                found_project = (project_name, project_file)
                print(f"    Found in project: {project_name}")
                break
        
        if not found_project:
            print(f"    ❌ Slide not found in any project")
            failed_exports += 1
            continue
        
        project_name, project_file = found_project
        
        # Create project-specific output directory
        project_output_dir = os.path.join(output_base_dir, project_name)
        os.makedirs(project_output_dir, exist_ok=True)
        
        # Create temporary Groovy script
        script_content = create_single_slide_qc_script(slide_name, project_output_dir)
        script_file = f"temp_qc_{slide_name.replace('-', '_')}.groovy"
        
        try:
            with open(script_file, 'w') as f:
                f.write(script_content)
            
            # Run QuPath script
            cmd = [
                qupath_exe, "script",
                f"--project={project_file}",
                script_file
            ]
            
            print(f"    Running QuPath export (timeout: 15 minutes)...")
            start_time = time.time()
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            end_time = time.time()
            processing_time = end_time - start_time
            print(f"    Processing time: {processing_time:.1f} seconds")
            
            if result.returncode == 0:
                print(f"    ✅ QC export successful")
                successful_exports += 1
                
                # Check if files were created
                expected_thumbnail = os.path.join(project_output_dir, f"{slide_name}_outlier_qc.jpg")
                expected_summary = os.path.join(project_output_dir, f"{slide_name}_summary.txt")
                
                if os.path.exists(expected_thumbnail):
                    print(f"    📷 Thumbnail: {os.path.basename(expected_thumbnail)}")
                if os.path.exists(expected_summary):
                    print(f"    📄 Summary: {os.path.basename(expected_summary)}")
                    
            else:
                print(f"    ❌ QC export failed")
                print(f"    Error: {result.stderr}")
                failed_exports += 1
            
        except subprocess.TimeoutExpired:
            print(f"    ❌ QC export timed out")
            failed_exports += 1
        except Exception as e:
            print(f"    ❌ Error: {e}")
            failed_exports += 1
        finally:
            # Clean up temporary script
            if os.path.exists(script_file):
                os.remove(script_file)
    
    print("\n" + "="*80)
    print("OUTLIER QC EXPORT SUMMARY")
    print("="*80)
    print(f"Total outlier slides: {len(outlier_slides)}")
    print(f"Successful exports: {successful_exports}")
    print(f"Failed exports: {failed_exports}")
    print(f"Output directory: {output_base_dir}")
    
    if successful_exports > 0:
        print(f"\nQC thumbnails saved in:")
        for project_name, _ in project_paths:
            project_dir = os.path.join(output_base_dir, project_name)
            if os.path.exists(project_dir):
                thumbnail_count = len([f for f in os.listdir(project_dir) if f.endswith('_outlier_qc.jpg')])
                if thumbnail_count > 0:
                    print(f"  - {project_dir} ({thumbnail_count} thumbnails)")
    
    return 0 if failed_exports == 0 else 1

if __name__ == "__main__":
    sys.exit(main()) 