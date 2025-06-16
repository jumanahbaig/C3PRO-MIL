#!/usr/bin/env python3
"""
Debug script to check for duplicate slides across QuPath projects.
"""

import json
from pathlib import Path
from urllib.parse import urlparse
from collections import defaultdict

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
    # Define all projects to check
    projects = {
        'QuPath_MP_PDAC100': '../QuPath_MP_PDAC100',
        'QuPath_MP_PDAC200': '../QuPath_MP_PDAC200',
        'QuPath_MP_PDAC300': '../QuPath_MP_PDAC300',
        'QuPath_MP_PDAC400': '../QuPath_MP_PDAC400',
        'QuPath_MP_PDAC500': '../QuPath_MP_PDAC500',
    }
    
    # Track which projects each slide appears in
    slide_projects = defaultdict(list)
    project_slides = {}
    
    for project_name, project_path in projects.items():
        if Path(project_path).exists():
            print(f"Scanning {project_name}...")
            slides = get_slides_from_project(project_path)
            project_slides[project_name] = slides
            print(f"  Found {len(slides)} slides")
            
            for slide in slides:
                slide_projects[slide].append(project_name)
        else:
            print(f"Warning: Project not found: {project_path}")
    
    # Check for duplicates
    print("\n=== DUPLICATE ANALYSIS ===")
    duplicates = {slide: projects for slide, projects in slide_projects.items() if len(projects) > 1}
    
    if duplicates:
        print(f"Found {len(duplicates)} slides that appear in multiple projects:")
        for slide, projects in duplicates.items():
            print(f"  {slide} -> {', '.join(projects)}")
    else:
        print("No duplicate slides found across projects.")
    
    # Check our 84 feature files
    print("\n=== FEATURE FILE ANALYSIS ===")
    features_dir = Path('output/features/QuPath_MP_PDAC100')
    if features_dir.exists():
        feature_files = list(features_dir.glob('*_features.csv'))
        print(f"Found {len(feature_files)} feature files in PDAC100 directory")
        
        # Check which projects these slides actually belong to
        misplaced = []
        for feature_file in feature_files:
            slide_name = feature_file.stem.replace('_features', '')
            if slide_name in slide_projects:
                actual_projects = slide_projects[slide_name]
                if 'QuPath_MP_PDAC100' not in actual_projects:
                    misplaced.append((slide_name, actual_projects))
        
        if misplaced:
            print(f"\nFound {len(misplaced)} misplaced feature files:")
            for slide, actual_projects in misplaced[:10]:  # Show first 10
                print(f"  {slide} -> Should be in {', '.join(actual_projects)}")
            if len(misplaced) > 10:
                print(f"  ... and {len(misplaced) - 10} more")
    
    # Summary by project
    print("\n=== PROJECT SUMMARY ===")
    for project_name, slides in project_slides.items():
        print(f"{project_name}: {len(slides)} slides")

if __name__ == '__main__':
    main() 