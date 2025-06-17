#!/usr/bin/env python3
"""
Investigate Tile Detection Logic

This script replicates the exact tile detection logic from the pipeline script
to understand why slides without tiles are getting feature files.
"""

import os
import json
from pathlib import Path
from urllib.parse import urlparse
import subprocess
import tempfile

def extract_slides_from_qupath_project(project_path):
    """Extract slide names from QuPath project (Python version of bash function)"""
    data_dir = os.path.join(project_path, "data")
    
    if not os.path.exists(data_dir):
        print(f"ERROR: QuPath project data directory not found: {data_dir}")
        return []
    
    slides = []
    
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
                        slide_name = file_path.stem
                        
                        # Only add valid slide names
                        if slide_name and slide_name.replace('_', '').replace('-', '').isalnum():
                            slides.append(slide_name)
                            print(f"Found slide: {slide_name}")
                
                except Exception as e:
                    print(f"Error processing {server_json}: {e}")
    
    return slides

def find_slide_tiles_python(tiles_dir, slide_name):
    """Python version of the find_slide_tiles function"""
    tile_count = 0
    matched_dirs = 0
    tile_files = []
    
    # Find all tile directories that might belong to this slide
    if not os.path.exists(tiles_dir):
        return tile_files, tile_count, matched_dirs
    
    for tile_dir in os.listdir(tiles_dir):
        tile_dir_path = os.path.join(tiles_dir, tile_dir)
        if os.path.isdir(tile_dir_path):
            # Use EXACT matching only - directory name must exactly match slide name
            if tile_dir == slide_name:
                matched_dirs += 1
                
                # Check both root directory and all_cells subdirectory
                search_dirs = [tile_dir_path, os.path.join(tile_dir_path, "all_cells")]
                
                for search_dir in search_dirs:
                    if os.path.exists(search_dir) and os.path.isdir(search_dir):
                        # Find image files
                        for file in os.listdir(search_dir):
                            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                                file_path = os.path.join(search_dir, file)
                                if os.path.isfile(file_path):
                                    tile_files.append(file_path)
                                    tile_count += 1
    
    return tile_files, tile_count, matched_dirs

def main():
    print("================================================================================")
    print("INVESTIGATING TILE DETECTION LOGIC")
    print("================================================================================")
    
    # Get the 20 problematic slides from your analysis
    problematic_slides = [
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
    
    tiles_dir = "output/tiles"
    
    print(f"\n1. CHECKING TILE DETECTION FOR {len(problematic_slides)} PROBLEMATIC SLIDES:")
    print("=" * 80)
    
    for i, slide in enumerate(problematic_slides, 1):
        print(f"\n{i:2d}. Slide: {slide}")
        
        # Check using Python logic
        tile_files, tile_count, matched_dirs = find_slide_tiles_python(tiles_dir, slide)
        
        print(f"    Matched directories: {matched_dirs}")
        print(f"    Tile count: {tile_count}")
        
        if matched_dirs > 0:
            print(f"    🔍 FOUND DIRECTORIES - investigating...")
            tile_dir_path = os.path.join(tiles_dir, slide)
            if os.path.exists(tile_dir_path):
                print(f"    📁 Directory exists: {tile_dir_path}")
                
                # Check contents
                contents = []
                if os.path.isdir(tile_dir_path):
                    contents = os.listdir(tile_dir_path)
                    print(f"    📋 Contents: {contents}")
                    
                    # Check all_cells subdirectory
                    all_cells_dir = os.path.join(tile_dir_path, "all_cells")
                    if os.path.exists(all_cells_dir):
                        all_cells_contents = os.listdir(all_cells_dir)
                        print(f"    📋 all_cells contents: {all_cells_contents}")
                        
                        # Count actual image files
                        image_files = [f for f in all_cells_contents if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                        print(f"    🖼️  Actual image files: {len(image_files)}")
                        
                        if len(image_files) == 0:
                            print(f"    ⚠️  PROBLEM: Directory exists but no image files!")
                else:
                    print(f"    ❌ Path exists but is not a directory")
            else:
                print(f"    ❌ Directory does not exist")
        else:
            print(f"    ✅ Correctly detected: No tiles")
    
    print(f"\n2. TESTING BASH PIPELINE LOGIC:")
    print("=" * 80)
    
    # Test a few slides using the actual bash function
    test_slides = problematic_slides[:3]  # Test first 3
    
    with tempfile.TemporaryDirectory() as temp_dir:
        for slide in test_slides:
            print(f"\nTesting slide: {slide}")
            
            # Create a temporary script that replicates the bash function
            bash_script = f'''#!/bin/bash
find_slide_tiles() {{
    local tiles_dir="$1"
    local slide_name="$2"
    local temp_dir="$3"
    
    local slide_tiles_list="$temp_dir/${{slide_name}}_tiles.txt"
    > "$slide_tiles_list"
    
    local tile_count=0
    local matched_dirs=0
    
    for tile_dir in "$tiles_dir"/*; do
        if [ -d "$tile_dir" ]; then
            local dir_name=$(basename "$tile_dir")
            
            if [[ "$dir_name" == "$slide_name" ]]; then
                ((matched_dirs++))
                
                for search_dir in "$tile_dir" "$tile_dir/all_cells"; do
                    if [ -d "$search_dir" ]; then
                        while IFS= read -r -d '' tile_file; do
                            if [ -f "$tile_file" ]; then
                                echo "$tile_file" >> "$slide_tiles_list"
                                ((tile_count++))
                            fi
                        done < <(find "$search_dir" -maxdepth 1 \\( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" \\) -print0 2>/dev/null)
                    fi
                done
            fi
        fi
    done
    
    echo "$slide_tiles_list:$tile_count:$matched_dirs"
}}

find_slide_tiles "{tiles_dir}" "{slide}" "{temp_dir}"
'''
            
            script_path = os.path.join(temp_dir, f"test_{slide.replace('-', '_')}.sh")
            with open(script_path, 'w') as f:
                f.write(bash_script)
            
            os.chmod(script_path, 0o755)
            
            try:
                result = subprocess.run(['bash', script_path], 
                                      capture_output=True, text=True, timeout=30)
                
                if result.returncode == 0:
                    output = result.stdout.strip()
                    if ':' in output:
                        parts = output.split(':')
                        if len(parts) >= 3:
                            tiles_list_path = parts[0]
                            tile_count = parts[1]
                            matched_dirs = parts[2]
                            
                            print(f"  Bash result - Matched dirs: {matched_dirs}, Tile count: {tile_count}")
                            
                            # Check if tile list file was created and has content
                            if os.path.exists(tiles_list_path):
                                with open(tiles_list_path, 'r') as f:
                                    tile_list_content = f.read().strip()
                                    tile_lines = tile_list_content.split('\n') if tile_list_content else []
                                    print(f"  Tile list has {len(tile_lines)} entries")
                                    if tile_lines and tile_lines[0]:
                                        print(f"  First tile: {tile_lines[0]}")
                            else:
                                print(f"  No tile list file created")
                        else:
                            print(f"  Unexpected output format: {output}")
                    else:
                        print(f"  Unexpected output: {output}")
                else:
                    print(f"  Bash script failed: {result.stderr}")
                    
            except subprocess.TimeoutExpired:
                print(f"  Bash script timed out")
            except Exception as e:
                print(f"  Error running bash script: {e}")

if __name__ == "__main__":
    main() 