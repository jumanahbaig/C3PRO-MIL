#!/usr/bin/env python3
"""
Script to organize feature files into correct project directories based on 
actual project membership, not filename prefixes.
"""

import os
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse

def get_slides_from_project(project_path):
    """Extract slide names from a QuPath project."""
    data_dir = Path(project_path) / "data"
    slides = []
    
    if not data_dir.exists():
        print(f"Warning: Project data directory not found: {data_dir}")
        return slides
    
    for subdir in data_dir.iterdir():
        if subdir.is_dir() and subdir.name.isdigit():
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
                except Exception as e:
                    print(f"Error reading {server_json}: {e}")
    
    return slides

def organize_features():
    """Organize feature files into correct project directories."""
    
    # Define project paths
    projects = {
        'QuPath_MP_PDAC100': '../QuPath_MP_PDAC100/project.qpproj',
        'QuPath_MP_PDAC200': '../QuPath_MP_PDAC200/project.qpproj',
        'QuPath_MP_PDAC300': '../QuPath_MP_PDAC300/project.qpproj',
        'QuPath_MP_PDAC400': '../QuPath_MP_PDAC400/project.qpproj',
        'QuPath_MP_PDAC500': '../QuPath_MP_PDAC500/project.qpproj',
    }
    
    # Get slides for each project
    project_slides = {}
    for project_name, project_path in projects.items():
        if os.path.exists(project_path):
            slides = get_slides_from_project(project_path)
            project_slides[project_name] = set(slides)
            print(f"{project_name}: {len(slides)} slides")
        else:
            print(f"Warning: Project not found: {project_path}")
            project_slides[project_name] = set()
    
    # Find all existing feature files
    features_dir = Path("output/features")
    all_feature_files = []
    
    for feature_file in features_dir.rglob("*_features.csv"):
        slide_name = feature_file.stem.replace("_features", "")
        all_feature_files.append((feature_file, slide_name))
    
    print(f"\nFound {len(all_feature_files)} feature files to organize")
    
    # Organize files by project membership
    moved_count = 0
    not_found_count = 0
    
    for feature_file, slide_name in all_feature_files:
        # Find which project this slide belongs to
        target_project = None
        for project_name, slides in project_slides.items():
            if slide_name in slides:
                target_project = project_name
                break
        
        if target_project:
            # Create target directory
            target_dir = features_dir / target_project
            target_dir.mkdir(exist_ok=True)
            
            # Move file if it's not already in the correct location
            target_path = target_dir / feature_file.name
            if feature_file != target_path:
                print(f"Moving {slide_name} -> {target_project}")
                shutil.move(str(feature_file), str(target_path))
                moved_count += 1
            else:
                print(f"Already in correct location: {slide_name} -> {target_project}")
        else:
            print(f"WARNING: Slide {slide_name} not found in any project!")
            not_found_count += 1
    
    print(f"\nSummary:")
    print(f"  Moved: {moved_count} files")
    print(f"  Not found in projects: {not_found_count} files")
    
    # Show final organization
    print(f"\nFinal organization:")
    for project_name in projects.keys():
        project_dir = features_dir / project_name
        if project_dir.exists():
            feature_count = len(list(project_dir.glob("*_features.csv")))
            print(f"  {project_name}: {feature_count} feature files")

if __name__ == "__main__":
    organize_features() 