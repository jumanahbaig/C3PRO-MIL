#!/usr/bin/env python3
"""
Debug version of organize_features.py with detailed logging and manual slide extraction method.
"""

import os
import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

def get_slides_from_project_manual(project_path):
    """Extract slide names using the same method as manual listing."""
    project_dir = Path(project_path)
    data_dir = project_dir / "data"
    slides = []
    
    print(f"  Checking project directory: {project_dir}")
    print(f"  Data directory: {data_dir}")
    print(f"  Data directory exists: {data_dir.exists()}")
    
    if not data_dir.exists():
        print(f"  ERROR: Data directory not found: {data_dir}")
        return slides
    
    # List subdirectories
    subdirs = [d for d in data_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    print(f"  Found {len(subdirs)} numbered subdirectories")
    
    for subdir in sorted(subdirs):
        server_json = subdir / "server.json"
        if server_json.exists():
            try:
                with open(server_json, 'r') as f:
                    data = json.load(f)
                
                uri = data.get('builder', {}).get('uri', '')
                if uri.startswith('file:'):
                    parsed_uri = urlparse(uri)
                    slide_name = Path(parsed_uri.path).stem
                    slides.append(slide_name)
                    print(f"    {subdir.name}/: {slide_name}")
                else:
                    print(f"    {subdir.name}/: No valid URI found")
            except Exception as e:
                print(f"    {subdir.name}/: Error reading server.json: {e}")
        else:
            print(f"    {subdir.name}/: No server.json found")
    
    print(f"  Total slides found: {len(slides)}")
    return slides

def debug_organize_features():
    """Debug version with detailed logging."""
    
    # Check current directory
    current_dir = Path.cwd()
    print(f"Current directory: {current_dir}")
    
    # Check parent directory contents
    parent_dir = current_dir.parent
    print(f"Parent directory: {parent_dir}")
    print("Contents of parent directory:")
    try:
        for item in sorted(parent_dir.iterdir()):
            if item.is_dir() and 'QuPath' in item.name:
                print(f"  📁 {item.name}")
            elif item.is_dir():
                print(f"  📁 {item.name}")
    except Exception as e:
        print(f"  Error listing parent directory: {e}")
    
    # Define project paths
    projects = {
        'QuPath_MP_PDAC100': '../QuPath_MP_PDAC100',
        'QuPath_MP_PDAC200': '../QuPath_MP_PDAC200',
        'QuPath_MP_PDAC300': '../QuPath_MP_PDAC300',
        'QuPath_MP_PDAC400': '../QuPath_MP_PDAC400',
        'QuPath_MP_PDAC500': '../QuPath_MP_PDAC500',
    }
    
    print("\n=== CHECKING PROJECT PATHS ===")
    for project_name, project_path in projects.items():
        abs_path = Path(project_path).resolve()
        exists = abs_path.exists()
        print(f"{project_name}: {project_path} -> {abs_path} (exists: {exists})")
    
    # Get slides for each project
    print("\n=== EXTRACTING SLIDES FROM PROJECTS ===")
    project_slides = {}
    for project_name, project_path in projects.items():
        print(f"\nProcessing {project_name}:")
        if Path(project_path).exists():
            slides = get_slides_from_project_manual(project_path)
            project_slides[project_name] = set(slides)
            print(f"  Final count: {len(slides)} slides")
        else:
            print(f"  ERROR: Project file not found: {project_path}")
            project_slides[project_name] = set()
    
    # Find all existing feature files
    print("\n=== FINDING FEATURE FILES ===")
    features_dir = Path("output/features")
    print(f"Features directory: {features_dir.resolve()}")
    print(f"Features directory exists: {features_dir.exists()}")
    
    all_feature_files = []
    if features_dir.exists():
        for feature_file in features_dir.rglob("*_features.csv"):
            slide_name = feature_file.stem.replace("_features", "")
            all_feature_files.append((feature_file, slide_name))
            print(f"  Found: {feature_file.relative_to(features_dir)} -> {slide_name}")
    
    print(f"\nTotal feature files found: {len(all_feature_files)}")
    
    # Show which slides belong to which projects
    print("\n=== PROJECT MEMBERSHIP ANALYSIS ===")
    for project_name, slides in project_slides.items():
        print(f"\n{project_name} contains {len(slides)} slides:")
        if len(slides) <= 10:  # Show all if 10 or fewer
            for slide in sorted(slides):
                print(f"  - {slide}")
        else:  # Show first 5 and last 5
            sorted_slides = sorted(slides)
            for slide in sorted_slides[:5]:
                print(f"  - {slide}")
            print(f"  ... ({len(slides) - 10} more slides)")
            for slide in sorted_slides[-5:]:
                print(f"  - {slide}")
    
    # Analyze feature files
    print("\n=== FEATURE FILE ANALYSIS ===")
    found_in_projects = 0
    not_found_in_projects = 0
    
    for feature_file, slide_name in all_feature_files[:10]:  # Show first 10
        found_in = []
        for project_name, slides in project_slides.items():
            if slide_name in slides:
                found_in.append(project_name)
        
        if found_in:
            print(f"✅ {slide_name} -> {', '.join(found_in)}")
            found_in_projects += 1
        else:
            print(f"❌ {slide_name} -> NOT FOUND IN ANY PROJECT")
            not_found_in_projects += 1
    
    if len(all_feature_files) > 10:
        print(f"... and {len(all_feature_files) - 10} more feature files")
    
    print(f"\nSummary of first 10 files:")
    print(f"  Found in projects: {found_in_projects}")
    print(f"  Not found in projects: {not_found_in_projects}")

if __name__ == "__main__":
    debug_organize_features() 