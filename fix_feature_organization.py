#!/usr/bin/env python3

"""
Fix Feature File Organization Script
===================================

This script fixes the cross-contamination issue where feature files from different
projects have been incorrectly stored in QuPath_MP_PDAC100. It:

1. Extracts the correct slide-to-project mapping from QuPath projects
2. Identifies misplaced feature files 
3. Moves them to their correct project directories
4. Creates backup of original organization
"""

import json
import os
import shutil
import sys
from pathlib import Path
from urllib.parse import urlparse
from collections import defaultdict

def extract_slide_name_from_server_json(server_json_path):
    """Extract slide name from server.json file."""
    try:
        with open(server_json_path, 'r') as f:
            data = json.load(f)
        
        uri = data.get('builder', {}).get('uri', '')
        if uri.startswith('file:'):
            parsed_uri = urlparse(uri)
            file_path = Path(parsed_uri.path)
            slide_name = file_path.stem
            return slide_name
        else:
            return None
    except Exception as e:
        print(f"Error reading {server_json_path}: {e}")
        return None

def extract_slides_from_qupath_project(project_path):
    """Extract slide names from a QuPath project."""
    project_path = Path(project_path)
    data_dir = project_path / "data"
    
    if not data_dir.exists():
        print(f"ERROR: QuPath project data directory not found: {data_dir}")
        return []
    
    slides = []
    
    # Iterate through numbered subdirectories
    for subdir in data_dir.iterdir():
        if subdir.is_dir() and subdir.name.isdigit():
            server_json = subdir / "server.json"
            
            if server_json.exists():
                slide_name = extract_slide_name_from_server_json(server_json)
                if slide_name:
                    slides.append(slide_name)
    
    return slides

def build_slide_to_project_mapping():
    """Build mapping of slide names to their correct projects."""
    base_dir = Path(".").resolve()
    parent_dir = base_dir.parent
    
    print("Building slide-to-project mapping...")
    
    slide_to_project = {}
    project_slide_counts = {}
    
    # Find all QuPath projects
    for item in parent_dir.iterdir():
        if item.is_dir() and item.name.startswith("QuPath_MP_PDAC"):
            project_file = item / "project.qpproj"
            if project_file.exists():
                project_name = item.name
                print(f"Processing {project_name}...")
                
                slides = extract_slides_from_qupath_project(item)
                project_slide_counts[project_name] = len(slides)
                
                for slide in slides:
                    if slide in slide_to_project:
                        print(f"WARNING: Duplicate slide {slide} found in {project_name} and {slide_to_project[slide]}")
                    slide_to_project[slide] = project_name
    
    print(f"\nFound {len(slide_to_project)} total slides across {len(project_slide_counts)} projects:")
    for project, count in sorted(project_slide_counts.items()):
        print(f"  {project}: {count} slides")
    
    return slide_to_project

def analyze_current_feature_files():
    """Analyze current feature file organization."""
    features_dir = Path("output/features")
    
    if not features_dir.exists():
        print("No features directory found!")
        return {}
    
    current_organization = {}
    
    for project_dir in features_dir.iterdir():
        if project_dir.is_dir():
            project_name = project_dir.name
            feature_files = list(project_dir.glob("*_features.csv"))
            
            slides_in_project = []
            for feature_file in feature_files:
                # Extract slide name from filename: slide_name_features.csv
                slide_name = feature_file.stem.replace("_features", "")
                slides_in_project.append(slide_name)
            
            current_organization[project_name] = slides_in_project
            print(f"Current: {project_name} has {len(slides_in_project)} feature files")
    
    return current_organization

def create_backup():
    """Create backup of current feature organization."""
    features_dir = Path("output/features")
    backup_dir = Path("output/features_backup")
    
    if backup_dir.exists():
        print(f"Backup already exists at {backup_dir}")
        response = input("Overwrite existing backup? (y/N): ")
        if response.lower() != 'y':
            return False
        shutil.rmtree(backup_dir)
    
    print(f"Creating backup of features directory...")
    shutil.copytree(features_dir, backup_dir)
    print(f"Backup created at {backup_dir}")
    return True

def reorganize_feature_files(slide_to_project, current_organization):
    """Reorganize feature files to correct project directories."""
    features_dir = Path("output/features")
    
    moves_needed = []
    
    # Analyze what needs to be moved
    for current_project, slides_in_current in current_organization.items():
        for slide in slides_in_current:
            correct_project = slide_to_project.get(slide)
            
            if correct_project and correct_project != current_project:
                moves_needed.append({
                    'slide': slide,
                    'from_project': current_project,
                    'to_project': correct_project,
                    'from_path': features_dir / current_project / f"{slide}_features.csv",
                    'to_path': features_dir / correct_project / f"{slide}_features.csv"
                })
            elif not correct_project:
                print(f"WARNING: Slide {slide} not found in any QuPath project!")
    
    if not moves_needed:
        print("No files need to be moved - organization is correct!")
        return
    
    print(f"\nFound {len(moves_needed)} files that need to be moved:")
    
    # Group by destination project
    moves_by_project = defaultdict(list)
    for move in moves_needed:
        moves_by_project[move['to_project']].append(move)
    
    for to_project, project_moves in moves_by_project.items():
        print(f"\nMoving {len(project_moves)} files TO {to_project}:")
        for move in project_moves[:5]:  # Show first 5
            print(f"  {move['slide']} (from {move['from_project']})")
        if len(project_moves) > 5:
            print(f"  ... and {len(project_moves) - 5} more")
    
    # Ask for confirmation
    response = input(f"\nProceed with moving {len(moves_needed)} files? (y/N): ")
    if response.lower() != 'y':
        print("Aborted by user")
        return
    
    # Create destination directories
    for move in moves_needed:
        move['to_path'].parent.mkdir(parents=True, exist_ok=True)
    
    # Perform moves
    moved_count = 0
    for move in moves_needed:
        try:
            if move['from_path'].exists():
                shutil.move(str(move['from_path']), str(move['to_path']))
                moved_count += 1
                if moved_count % 10 == 0:
                    print(f"Moved {moved_count}/{len(moves_needed)} files...")
            else:
                print(f"WARNING: Source file not found: {move['from_path']}")
        except Exception as e:
            print(f"ERROR moving {move['from_path']}: {e}")
    
    print(f"\nSuccessfully moved {moved_count} files!")

def print_final_summary():
    """Print final summary of reorganized files."""
    features_dir = Path("output/features")
    
    print("\n" + "="*80)
    print("FINAL ORGANIZATION SUMMARY")
    print("="*80)
    
    for project_dir in sorted(features_dir.iterdir()):
        if project_dir.is_dir() and not project_dir.name.endswith("_backup"):
            feature_files = list(project_dir.glob("*_features.csv"))
            print(f"{project_dir.name}: {len(feature_files)} feature files")

def main():
    print("="*80)
    print("FEATURE FILE REORGANIZATION SCRIPT")
    print("="*80)
    
    # Step 1: Build correct slide-to-project mapping
    slide_to_project = build_slide_to_project_mapping()
    
    if not slide_to_project:
        print("ERROR: No slide mappings found!")
        return
    
    # Step 2: Analyze current organization
    print(f"\n{'-'*60}")
    print("ANALYZING CURRENT FEATURE FILE ORGANIZATION")
    print(f"{'-'*60}")
    
    current_organization = analyze_current_feature_files()
    
    if not current_organization:
        print("ERROR: No feature files found!")
        return
    
    # Step 3: Create backup
    print(f"\n{'-'*60}")
    print("CREATING BACKUP")
    print(f"{'-'*60}")
    
    if not create_backup():
        return
    
    # Step 4: Reorganize files
    print(f"\n{'-'*60}")
    print("REORGANIZING FEATURE FILES")
    print(f"{'-'*60}")
    
    reorganize_feature_files(slide_to_project, current_organization)
    
    # Step 5: Final summary
    print_final_summary()
    
    print(f"\nReorganization complete!")
    print(f"Backup available at: output/features_backup")

if __name__ == "__main__":
    main() 