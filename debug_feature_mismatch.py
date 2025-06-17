#!/usr/bin/env python3

"""
Debug Feature File Mismatch Script
=================================

This script investigates why QuPath_MP_PDAC100 has 84 feature files
but only 78 slides with tiles, helping identify the source of the discrepancy.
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
    
    for subdir in data_dir.iterdir():
        if subdir.is_dir() and subdir.name.isdigit():
            server_json = subdir / "server.json"
            
            if server_json.exists():
                slide_name = extract_slide_name_from_server_json(server_json)
                if slide_name:
                    slides.append(slide_name)
    
    return slides

def get_feature_files(project_name):
    """Get list of feature files for a project."""
    features_dir = Path(f"output/features/{project_name}")
    
    if not features_dir.exists():
        return []
    
    feature_files = list(features_dir.glob("*_features.csv"))
    slide_names = []
    
    for feature_file in feature_files:
        slide_name = feature_file.stem.replace("_features", "")
        slide_names.append(slide_name)
    
    return slide_names

def get_tile_directories():
    """Get list of tile directories."""
    tiles_dir = Path("output/tiles")
    
    if not tiles_dir.exists():
        return []
    
    tile_dirs = []
    for tile_dir in tiles_dir.iterdir():
        if tile_dir.is_dir():
            tile_dirs.append(tile_dir.name)
    
    return tile_dirs

def main():
    print("="*80)
    print("DEBUG: FEATURE FILE MISMATCH INVESTIGATION")
    print("="*80)
    print()
    
    # Focus on QuPath_MP_PDAC100
    project_path = Path("../QuPath_MP_PDAC100")
    project_name = "QuPath_MP_PDAC100"
    
    print(f"Investigating {project_name}...")
    print()
    
    # 1. Get slides from QuPath project
    print("1. SLIDES IN QUPATH PROJECT:")
    print("-" * 40)
    qupath_slides = extract_slides_from_qupath_project(project_path)
    print(f"Total slides in QuPath project: {len(qupath_slides)}")
    
    # 2. Get feature files
    print("\n2. FEATURE FILES:")
    print("-" * 40)
    feature_slides = get_feature_files(project_name)
    print(f"Total feature files: {len(feature_slides)}")
    
    # 3. Get tile directories
    print("\n3. TILE DIRECTORIES:")
    print("-" * 40)
    tile_dirs = get_tile_directories()
    
    # Find which slides from PDAC100 have tiles
    pdac100_with_tiles = []
    for slide in qupath_slides:
        if slide in tile_dirs:
            pdac100_with_tiles.append(slide)
    
    print(f"PDAC100 slides with tile directories: {len(pdac100_with_tiles)}")
    
    # 4. ANALYSIS
    print("\n4. DETAILED ANALYSIS:")
    print("=" * 40)
    
    # Slides in QuPath but no feature files
    no_features = set(qupath_slides) - set(feature_slides)
    print(f"\nSlides in QuPath but NO feature files: {len(no_features)}")
    if no_features:
        for slide in sorted(list(no_features))[:10]:
            print(f"  - {slide}")
        if len(no_features) > 10:
            print(f"  ... and {len(no_features) - 10} more")
    
    # Feature files but not in QuPath
    extra_features = set(feature_slides) - set(qupath_slides)
    print(f"\nFeature files but NOT in QuPath project: {len(extra_features)}")
    if extra_features:
        for slide in sorted(list(extra_features))[:10]:
            print(f"  - {slide}")
        if len(extra_features) > 10:
            print(f"  ... and {len(extra_features) - 10} more")
    
    # Slides in QuPath but no tiles
    no_tiles = set(qupath_slides) - set(pdac100_with_tiles)
    print(f"\nSlides in QuPath but NO tiles: {len(no_tiles)}")
    if no_tiles:
        for slide in sorted(list(no_tiles))[:10]:
            print(f"  - {slide}")
        if len(no_tiles) > 10:
            print(f"  ... and {len(no_tiles) - 10} more")
    
    # Feature files but no tiles
    features_no_tiles = set(feature_slides) - set(tile_dirs)
    print(f"\nFeature files but NO tiles: {len(features_no_tiles)}")
    if features_no_tiles:
        for slide in sorted(list(features_no_tiles))[:10]:
            print(f"  - {slide}")
        if len(features_no_tiles) > 10:
            print(f"  ... and {len(features_no_tiles) - 10} more")
    
    # 5. SUMMARY
    print("\n5. SUMMARY:")
    print("=" * 40)
    print(f"QuPath project slides:     {len(qupath_slides)}")
    print(f"Feature files:             {len(feature_slides)}")
    print(f"Slides with tiles:         {len(pdac100_with_tiles)}")
    print(f"Expected feature files:    {len(pdac100_with_tiles)}")
    print(f"Actual feature files:      {len(feature_slides)}")
    print(f"Discrepancy:               {len(feature_slides) - len(pdac100_with_tiles)}")
    
    # 6. HYPOTHESIS
    print("\n6. POSSIBLE EXPLANATIONS:")
    print("=" * 40)
    
    if len(extra_features) > 0:
        print("🔍 HYPOTHESIS 1: Feature files exist for slides that were REMOVED from QuPath project")
        print("   → These might be slides that were corrupted/removed after feature extraction")
        
    if len(features_no_tiles) > 0:
        print("🔍 HYPOTHESIS 2: Feature files exist but tiles were deleted/moved")
        print("   → These slides had features extracted but tiles are no longer available")
        
    if len(feature_slides) > len(qupath_slides):
        print("🔍 HYPOTHESIS 3: Feature files from OTHER projects are in PDAC100 folder")
        print("   → Cross-contamination occurred despite script saying files are correct")

if __name__ == "__main__":
    main() 