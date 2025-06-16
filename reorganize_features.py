#!/usr/bin/env python3
"""
Reorganize feature extraction output by checking which slides belong to which QuPath project.
"""

import os
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse

def get_slides_from_project(project_path):
    """Extract all slide names from a QuPath project."""
    data_dir = Path(project_path) / "data"
    slides = []
    
    if not data_dir.exists():
        print(f"Warning: Project data directory not found: {data_dir}")
        return slides
    
    # Iterate through numbered subdirectories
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
                        file_path = Path(parsed_uri.path)
                        slide_name = file_path.stem
                        slides.append(slide_name)
                except Exception as e:
                    print(f"Error reading {server_json}: {e}")
    
    return slides

def main():
    features_dir = Path('output/features')
    current_dir = features_dir / 'QuPath_MP_PDAC100'
    
    if not current_dir.exists():
        print(f"Directory {current_dir} does not exist!")
        return
    
    # Define all projects to check
    projects = {
        'QuPath_MP_PDAC100': '../QuPath_MP_PDAC100/project.qpproj',
        'QuPath_MP_PDAC200': '../QuPath_MP_PDAC200/project.qpproj',
        'QuPath_MP_PDAC300': '../QuPath_MP_PDAC300/project.qpproj',
        'QuPath_MP_PDAC400': '../QuPath_MP_PDAC400/project.qpproj',
        'QuPath_MP_PDAC500': '../QuPath_MP_PDAC500/project.qpproj',
    }
    
    # Create all project directories
    for project_name in projects.keys():
        project_dir = features_dir / project_name
        project_dir.mkdir(exist_ok=True)
        print(f"Created directory: {project_dir}")
    
    # Build mapping of slide_name -> project_name
    slide_to_project = {}
    
    for project_name, project_path in projects.items():
        if Path(project_path).exists():
            print(f"Scanning {project_name}...")
            slides = get_slides_from_project(project_path)
            print(f"  Found {len(slides)} slides")
            
            for slide in slides:
                if slide in slide_to_project:
                    print(f"  Warning: Slide {slide} found in multiple projects!")
                slide_to_project[slide] = project_name
        else:
            print(f"Warning: Project not found: {project_path}")
    
    print(f"\nTotal unique slides across all projects: {len(slide_to_project)}")
    
    # Process all feature files
    moved_count = {project: 0 for project in projects.keys()}
    moved_count['UNKNOWN'] = 0
    unknown_dir = features_dir / 'UNKNOWN'
    unknown_dir.mkdir(exist_ok=True)
    
    for feature_file in current_dir.glob('*_features.csv'):
        # Extract slide name (remove _features.csv suffix)
        slide_name = feature_file.stem.replace('_features', '')
        
        # Find which project this slide belongs to
        if slide_name in slide_to_project:
            correct_project = slide_to_project[slide_name]
            target_dir = features_dir / correct_project
        else:
            print(f"⚠️  Slide {slide_name} not found in any project - moving to UNKNOWN")
            correct_project = 'UNKNOWN'
            target_dir = unknown_dir
        
        target_file = target_dir / feature_file.name
        
        if correct_project == 'QuPath_MP_PDAC100':
            # File is already in the right place
            print(f"✅ {slide_name} -> Already in correct location")
        else:
            # Move file to correct project directory
            shutil.move(str(feature_file), str(target_file))
            print(f"📁 {slide_name} -> Moved to {correct_project}")
        
        moved_count[correct_project] += 1
    
    # Summary
    print("\n=== REORGANIZATION SUMMARY ===")
    for project, count in moved_count.items():
        if count > 0:
            print(f"{project}: {count} slides")
    
    print(f"\nTotal slides processed: {sum(moved_count.values())}")

if __name__ == '__main__':
    main() 