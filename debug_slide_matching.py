#!/usr/bin/env python3

"""
Diagnostic script to debug slide matching issues in the feature extraction pipeline.
This script will show what slide names are extracted from each QuPath project
and what tile directories exist, helping identify cross-contamination issues.
"""

import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse
from collections import defaultdict
import re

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
                if slide_name and re.match(r'^[0-9A-Za-z_-]+$', slide_name):
                    slides.append(slide_name)
    
    return slides

def scan_tile_directories(tiles_dir):
    """Scan the tiles directory and return all subdirectories."""
    tiles_dir = Path(tiles_dir)
    
    if not tiles_dir.exists():
        print(f"ERROR: Tiles directory not found: {tiles_dir}")
        return []
    
    tile_dirs = []
    for item in tiles_dir.iterdir():
        if item.is_dir():
            tile_dirs.append(item.name)
    
    return sorted(tile_dirs)

def check_tile_directory_exists(tile_dir_path):
    """Check if tile directory exists and has content (fast check)."""
    tile_dir_path = Path(tile_dir_path)
    
    # Check both root directory and all_cells subdirectory
    for search_dir in [tile_dir_path, tile_dir_path / "all_cells"]:
        if search_dir.exists():
            # Just check if there are any files, don't count them
            try:
                next(search_dir.iterdir())
                return True
            except StopIteration:
                continue
    
    return False

def analyze_slide_patterns(slide_names):
    """Analyze patterns in slide names."""
    patterns = defaultdict(list)
    
    for slide in slide_names:
        # Extract potential project indicators
        if slide.startswith('03'):
            prefix = slide[:4] if len(slide) >= 4 else slide[:2]
        else:
            prefix = slide[:2] if len(slide) >= 2 else slide
        
        patterns[prefix].append(slide)
    
    return patterns

def main():
    # Configuration
    base_dir = Path(".").resolve()  # Get absolute path
    tiles_dir = base_dir / "output" / "tiles"
    
    # Find all QuPath projects - they should be in the same directory as THESIS_PANK_DEV
    # So we go up one level from current directory
    qupath_projects = []
    parent_dir = base_dir.parent
    
    print(f"Current working directory: {base_dir}")
    print(f"Scanning parent directory: {parent_dir}")
    print("Contents:")
    for item in parent_dir.iterdir():
        if item.is_dir():
            print(f"  DIR: {item.name}")
            if item.name.startswith("QuPath_MP_PDAC"):
                # Check for project file
                project_file = item / "project.qpproj"
                if project_file.exists():
                    print(f"    ✓ Found project file: {project_file}")
                    qupath_projects.append(item)
                else:
                    print(f"    ✗ No project file found in {item}")
        else:
            print(f"  FILE: {item.name}")
    
    print(f"\nFound {len(qupath_projects)} QuPath projects")
    if not qupath_projects:
        print("No QuPath projects found in parent directory")
        print("Looking for directories starting with 'QuPath_MP_PDAC' containing 'project.qpproj'")
        return
    
    qupath_projects.sort()
    
    print("="*80)
    print("SLIDE MATCHING DIAGNOSTIC REPORT")
    print("="*80)
    print()
    
    # Extract slides from each project
    all_project_slides = {}
    all_slides_combined = []
    
    for project_path in qupath_projects:
        project_name = project_path.name
        print(f"📁 PROJECT: {project_name}")
        print("-" * 50)
        
        slides = extract_slides_from_qupath_project(project_path)
        all_project_slides[project_name] = slides
        all_slides_combined.extend(slides)
        
        print(f"Found {len(slides)} slides in {project_name}:")
        for i, slide in enumerate(slides, 1):
            print(f"  {i:2d}. {slide}")
        
        # Analyze patterns
        patterns = analyze_slide_patterns(slides)
        print(f"\nSlide name patterns in {project_name}:")
        for pattern, slides_with_pattern in patterns.items():
            print(f"  {pattern}*: {len(slides_with_pattern)} slides")
        
        print()
    
    # Show combined statistics
    print("="*80)
    print("COMBINED STATISTICS")
    print("="*80)
    total_slides = len(all_slides_combined)
    unique_slides = len(set(all_slides_combined))
    
    print(f"Total slides across all projects: {total_slides}")
    print(f"Unique slide names: {unique_slides}")
    
    if total_slides != unique_slides:
        print(f"⚠️  WARNING: {total_slides - unique_slides} duplicate slide names detected!")
        
        # Find duplicates
        slide_counts = defaultdict(int)
        for slide in all_slides_combined:
            slide_counts[slide] += 1
        
        duplicates = {slide: count for slide, count in slide_counts.items() if count > 1}
        if duplicates:
            print("\nDuplicate slide names:")
            for slide, count in duplicates.items():
                print(f"  {slide}: appears in {count} projects")
                # Show which projects
                for project_name, slides in all_project_slides.items():
                    if slide in slides:
                        print(f"    - {project_name}")
    
    print()
    
    # Scan tile directories
    print("="*80)
    print("TILE DIRECTORIES ANALYSIS")
    print("="*80)
    
    tile_dirs = scan_tile_directories(tiles_dir)
    print(f"Found {len(tile_dirs)} tile directories in {tiles_dir}")
    print()
    
    # Match tiles to projects (fast version - no counting)
    project_tile_matches = defaultdict(list)
    unmatched_tiles = []
    
    print("Matching tiles to projects (this is much faster now)...")
    
    for tile_dir in tile_dirs:
        matched = False
        has_tiles = check_tile_directory_exists(tiles_dir / tile_dir)
        
        for project_name, slides in all_project_slides.items():
            if tile_dir in slides:
                project_tile_matches[project_name].append((tile_dir, has_tiles))
                matched = True
        
        if not matched:
            unmatched_tiles.append((tile_dir, has_tiles))
    
    # Show matching results
    for project_name in sorted(all_project_slides.keys()):
        slides = all_project_slides[project_name]
        matches = project_tile_matches[project_name]
        
        print(f"📁 {project_name}:")
        print(f"  Slides in project: {len(slides)}")
        print(f"  Tile directories matched: {len(matches)}")
        
        if len(slides) != len(matches):
            print(f"  ⚠️  MISMATCH: {len(slides) - len(matches)} slides without tiles")
            
            # Show missing slides
            matched_names = {name for name, _ in matches}
            missing = [slide for slide in slides if slide not in matched_names]
            if missing:
                print(f"  Missing tiles for: {missing[:5]}" + ("..." if len(missing) > 5 else ""))
        
        # Show which directories have tiles
        has_tiles_count = sum(1 for _, has_tiles in matches if has_tiles)
        print(f"  Directories with tiles: {has_tiles_count}/{len(matches)}")
        print()
    
    if unmatched_tiles:
        print(f"🔍 UNMATCHED TILE DIRECTORIES: {len(unmatched_tiles)}")
        print("These tile directories don't match any slide in any project:")
        for tile_dir, has_tiles in unmatched_tiles[:10]:  # Show first 10
            status = "✓ has tiles" if has_tiles else "✗ empty"
            print(f"  {tile_dir}: {status}")
        if len(unmatched_tiles) > 10:
            print(f"  ... and {len(unmatched_tiles) - 10} more")
        print()
    
    # Feature extraction status
    print("="*80)
    print("FEATURE EXTRACTION STATUS")
    print("="*80)
    
    features_dir = base_dir / "output" / "features"
    if features_dir.exists():
        for project_name in sorted(all_project_slides.keys()):
            project_features_dir = features_dir / project_name
            if project_features_dir.exists():
                feature_files = list(project_features_dir.glob("*_features.csv"))
                expected_slides = len(all_project_slides[project_name])
                matched_tiles = len(project_tile_matches[project_name])
                
                print(f"📁 {project_name}:")
                print(f"  Expected slides: {expected_slides}")
                print(f"  Slides with tiles: {matched_tiles}")
                print(f"  Feature files: {len(feature_files)}")
                
                if len(feature_files) != matched_tiles:
                    print(f"  ⚠️  ISSUE: Feature count doesn't match tile count")
                
                print()
    
    print("="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    print("1. Check for duplicate slide names across projects")
    print("2. Verify that tile directory names exactly match slide names from server.json")
    print("3. Consider implementing project-aware tile organization")
    print("4. Clean up any unmatched tile directories")

if __name__ == "__main__":
    main() 