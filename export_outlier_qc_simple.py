#!/usr/bin/env python3
"""
Simple QC Export for Outlier Slides

Optimized version with:
- Lower resolution (512px instead of 2048px)  
- TRIDENT annotations only (no cell detection overlays)
- Faster processing and shorter timeouts
"""

import os
import subprocess
import sys
import time
from pathlib import Path
import json
from urllib.parse import urlparse

def find_slide_in_project(project_path, slide_name):
    """Find if a slide exists in a QuPath project"""
    data_dir = os.path.join(project_path, "data")
    
    if not os.path.exists(data_dir):
        return None
    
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
                    continue
    
    return None

def create_simple_qc_script(slide_name, output_dir):
    """Create a simplified Groovy script for fast QC export"""
    script_content = f'''/*
 * Fast QC Export for: {slide_name}
 */

import qupath.lib.images.ImageData
import qupath.lib.common.GeneralTools
import qupath.lib.regions.RegionRequest
import javax.imageio.ImageIO
import java.awt.image.BufferedImage
import java.awt.Graphics2D
import java.awt.Color
import java.awt.BasicStroke

def TARGET_SLIDE_NAME = "{slide_name}"
def QC_OUTPUT_DIR = "{output_dir}"
def THUMBNAIL_WIDTH = 512  // Small for speed
def STROKE_WIDTH = 2.0f

println "Processing: $TARGET_SLIDE_NAME"

def outputDirectory = new File(QC_OUTPUT_DIR)
outputDirectory.mkdirs()

def project = getProject()
if (project == null) {{
    println "ERROR: No project open"
    return
}}

// Find target slide
def targetImageData = null
for (entry in project.getImageList()) {{
    def imageData = entry.readImageData()
    def imageName = GeneralTools.stripExtension(imageData.getServer().getMetadata().getName())
    
    if (imageName == TARGET_SLIDE_NAME) {{
        targetImageData = imageData
        break
    }}
}}

if (targetImageData == null) {{
    println "ERROR: Slide not found"
    return
}}

try {{
    def server = targetImageData.getServer()
    def hierarchy = targetImageData.getHierarchy()
    
    // Get only TRIDENT annotations (fast)
    def annotations = hierarchy.getAnnotationObjects().findAll {{ annotation ->
        def className = annotation.getPathClass()?.getName()
        return className != null && className.toLowerCase().contains("trident")
    }}
    
    // Count detections (but don't draw them)
    def detectionCount = hierarchy.getDetectionObjects().size()
    
    println "  TRIDENT annotations: ${{annotations.size()}}"
    println "  Cell detections: $detectionCount (not drawn)"
    
    // Low resolution for speed
    def downsample = Math.max(1, server.getWidth() / THUMBNAIL_WIDTH)
    
    def region = RegionRequest.createInstance(
        server.getPath(), downsample, 
        0, 0, server.getWidth(), server.getHeight()
    )
    
    // Read image
    def img = server.readRegion(region)
    BufferedImage bufferedImg = new BufferedImage(img.getWidth(), img.getHeight(), BufferedImage.TYPE_INT_RGB)
    bufferedImg.getGraphics().drawImage(img, 0, 0, null)
    
    // Draw annotations only
    def g2d = bufferedImg.createGraphics()
    g2d.setColor(Color.GREEN)
    g2d.setStroke(new BasicStroke(STROKE_WIDTH))
    
    annotations.each {{ annotation ->
        def roi = annotation.getROI()
        if (roi != null) {{
            def shape = roi.getShape()
            def transform = java.awt.geom.AffineTransform.getScaleInstance(1.0/downsample, 1.0/downsample)
            g2d.draw(transform.createTransformedShape(shape))
        }}
    }}
    g2d.dispose()
    
    // Save files
    def thumbnailFile = new File(outputDirectory, "${{TARGET_SLIDE_NAME}}_simple_qc.jpg")
    ImageIO.write(bufferedImg, "jpg", thumbnailFile)
    
    def summaryFile = new File(outputDirectory, "${{TARGET_SLIDE_NAME}}_summary.txt")
    def writer = summaryFile.newWriter()
    writer.writeLine("Simple QC Summary for: $TARGET_SLIDE_NAME")
    writer.writeLine("Generated: ${{new Date()}}")
    writer.writeLine("TRIDENT annotations: ${{annotations.size()}}")
    writer.writeLine("Cell detections: $detectionCount")
    writer.writeLine("Resolution: $THUMBNAIL_WIDTH px")
    writer.close()
    
    println "  ✅ Exported: ${{thumbnailFile.name}}"
    
}} catch (Exception e) {{
    println "ERROR: ${{e.message}}"
}}
'''
    return script_content

def main():
    print("================================================================================")
    print("SIMPLE QC EXPORT FOR OUTLIER SLIDES")
    print("================================================================================")
    print("Fast version: 512px resolution, annotations only")
    print()
    
    # The 20 outlier slides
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
    
    # Find QuPath projects
    he_base_dir = ".."
    project_paths = []
    
    for project_dir in os.listdir(he_base_dir):
        if project_dir.startswith("QuPath_MP_PDAC"):
            project_file = os.path.join(he_base_dir, project_dir, "project.qpproj")
            if os.path.exists(project_file):
                project_paths.append((project_dir, project_file))
    
    print(f"Found {len(project_paths)} QuPath projects")
    
    # Find QuPath executable
    qupath_exe = None
    qupath_paths = [
        "/u/trinhvq/Documents/maxencepelloux/qupath_cpu_build_0.6.0/qupath/build/dist/QuPath/bin/QuPath"
    ]
    
    for path in qupath_paths:
        if os.path.exists(path) and os.access(path, os.X_OK):
            qupath_exe = path
            break
    
    if not qupath_exe:
        print("ERROR: QuPath not found")
        return 1
    
    print(f"Using: {qupath_exe}")
    
    # Create output directory
    output_dir = "qc_simple_outliers"
    os.makedirs(output_dir, exist_ok=True)
    
    # Process slides
    successful = 0
    failed = 0
    
    for i, slide_name in enumerate(outlier_slides[:5], 1):  # Try first 5 slides
        print(f"\n{i}. {slide_name}")
        
        # Find project
        found_project = None
        for project_name, project_file in project_paths:
            if find_slide_in_project(os.path.dirname(project_file), slide_name):
                found_project = (project_name, project_file)
                print(f"   Found in: {project_name}")
                break
        
        if not found_project:
            print("   ❌ Not found")
            failed += 1
            continue
        
        project_name, project_file = found_project
        project_output = os.path.join(output_dir, project_name)
        os.makedirs(project_output, exist_ok=True)
        
        # Create and run script
        script_content = create_simple_qc_script(slide_name, project_output)
        script_file = f"temp_simple_{i}.groovy"
        
        try:
            with open(script_file, 'w') as f:
                f.write(script_content)
            
            cmd = [qupath_exe, "script", f"--project={project_file}", script_file]
            
            print("   Running (timeout: 3 min)...")
            start = time.time()
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            elapsed = time.time() - start
            
            if result.returncode == 0:
                print(f"   ✅ Success ({elapsed:.1f}s)")
                successful += 1
            else:
                print(f"   ❌ Failed: {result.stderr}")
                failed += 1
                
        except subprocess.TimeoutExpired:
            print("   ❌ Timeout")
            failed += 1
        except Exception as e:
            print(f"   ❌ Error: {e}")
            failed += 1
        finally:
            if os.path.exists(script_file):
                os.remove(script_file)
    
    print(f"\n{'='*60}")
    print(f"SUMMARY: {successful} successful, {failed} failed")
    print(f"Output: {output_dir}")
    print("Optimizations: 512px resolution, annotations only, 3min timeout")
    
    return 0

if __name__ == "__main__":
    sys.exit(main()) 