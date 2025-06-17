#!/usr/bin/env python3

"""
Check Misplaced Feature Files Script
===================================

This script checks if the 6 extra feature files in QuPath_MP_PDAC100
(that have no tiles) actually belong to other projects.
"""

import json
import os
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
        return None

def extract_slides_from_qupath_project(project_path):
    """Extract slide names from a QuPath project."""
    project_path = Path(project_path)
    data_dir = project_path / "data"
    
    if not data_dir.exists():
        return []
    
    slides = []
    
    for subdir in data_dir.iterdir():
        if subdir.is_dir() and subdir.name.isdigit():
            server_json = subdir / "server.json"
            
            if server_json.exists():
                slide_name = extract_slide_name_from_server_json(server_json)
                if slide_name:
                    slides.append(slide_name)
    
    return slides

def build_all_project_mappings():
    """Build mapping of slide names to their correct projects."""
    base_dir = Path(".").resolve()
    parent_dir = base_dir.parent
    
    slide_to_project = {}
    project_slides = {}
    
    # Find all QuPath projects
    for item in parent_dir.iterdir():
        if item.is_dir() and item.name.startswith("QuPath_MP_PDAC"):
            project_file = item / "project.qpproj"
            if project_file.exists():
                project_name = item.name
                slides = extract_slides_from_qupath_project(item)
                project_slides[project_name] = slides
                
                for slide in slides:
                    if slide in slide_to_project:
                        print(f"WARNING: Duplicate slide {slide} found in {project_name} and {slide_to_project[slide]}")
                    slide_to_project[slide] = project_name
    
    return slide_to_project, project_slides

def get_feature_files_without_tiles():
    """Get feature files from PDAC100 that have no corresponding tiles."""
    
    # Get all feature files from PDAC100
    features_dir = Path("output/features/QuPath_MP_PDAC100")
    if not features_dir.exists():
        return []
    
    feature_files = list(features_dir.glob("*_features.csv"))
    feature_slides = []
    
    for feature_file in feature_files:
        slide_name = feature_file.stem.replace("_features", "")
        feature_slides.append(slide_name)
    
    # Get all tile directories
    tiles_dir = Path("output/tiles")
    if not tiles_dir.exists():
        return feature_slides
    
    tile_dirs = []
    for tile_dir in tiles_dir.iterdir():
        if tile_dir.is_dir():
            tile_dirs.append(tile_dir.name)
    
    # Find feature files without tiles
    features_without_tiles = []
    for slide in feature_slides:
        if slide not in tile_dirs:
            features_without_tiles.append(slide)
    
    return features_without_tiles

def main():
    print("="*80)
    print("CHECK MISPLACED FEATURE FILES")
    print("="*80)
    print()
    
    # Get the 6 feature files without tiles
    print("1. IDENTIFYING FEATURE FILES WITHOUT TILES:")
    print("-" * 50)
    features_without_tiles = get_feature_files_without_tiles()
    print(f"Found {len(features_without_tiles)} feature files in PDAC100 without tiles:")
    for i, slide in enumerate(features_without_tiles, 1):
        print(f"  {i:2d}. {slide}")
    print()
    
    # Build complete slide-to-project mapping
    print("2. BUILDING SLIDE-TO-PROJECT MAPPING:")
    print("-" * 50)
    slide_to_project, project_slides = build_all_project_mappings()
    
    for project, slides in project_slides.items():
        print(f"  {project}: {len(slides)} slides")
    print()
    
    # Check where these slides actually belong
    print("3. CHECKING WHERE THESE SLIDES ACTUALLY BELONG:")
    print("-" * 50)
    
    misplaced_files = []
    orphaned_files = []
    
    for slide in features_without_tiles:
        correct_project = slide_to_project.get(slide)
        
        if correct_project:
            if correct_project != "QuPath_MP_PDAC100":
                misplaced_files.append((slide, correct_project))
                print(f"  ❌ MISPLACED: {slide}")
                print(f"      Currently in: QuPath_MP_PDAC100")
                print(f"      Should be in: {correct_project}")
                print()
            else:
                print(f"  ✅ CORRECT: {slide} belongs in QuPath_MP_PDAC100")
                print(f"      (But has no tiles - likely failed during tiling)")
                print()
        else:
            orphaned_files.append(slide)
            print(f"  ❓ ORPHANED: {slide}")
            print(f"      Not found in any QuPath project!")
            print()
    
    # Summary
    print("4. SUMMARY:")
    print("=" * 50)
    print(f"Total feature files without tiles: {len(features_without_tiles)}")
    print(f"Misplaced files (belong in other projects): {len(misplaced_files)}")
    print(f"Correctly placed (but no tiles): {len(features_without_tiles) - len(misplaced_files) - len(orphaned_files)}")
    print(f"Orphaned files (not in any project): {len(orphaned_files)}")
    print()
    
    if misplaced_files:
        print("5. MISPLACED FILES TO MOVE:")
        print("=" * 50)
        moves_by_project = defaultdict(list)
        for slide, correct_project in misplaced_files:
            moves_by_project[correct_project].append(slide)
        
        for project, slides in moves_by_project.items():
            print(f"\nMove to {project}:")
            for slide in slides:
                print(f"  - {slide}")
        
        print(f"\nTo fix these misplacements, you can manually move the feature files:")
        for slide, correct_project in misplaced_files:
            current_path = f"output/features/QuPath_MP_PDAC100/{slide}_features.csv"
            correct_path = f"output/features/{correct_project}/{slide}_features.csv"
            print(f"mv {current_path} {correct_path}")
    
    if orphaned_files:
        print("\n6. ORPHANED FILES (CONSIDER DELETING):")
        print("=" * 50)
        for slide in orphaned_files:
            print(f"  - {slide}")
            print(f"    rm output/features/QuPath_MP_PDAC100/{slide}_features.csv")

if __name__ == "__main__":
    main() 