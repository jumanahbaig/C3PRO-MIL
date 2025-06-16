#!/usr/bin/env python3
"""
Reorganize feature extraction output by project based on slide prefixes.
"""

import os
import shutil
from pathlib import Path

def get_project_from_slide_name(slide_name):
    """Extract project number from slide name prefix."""
    if slide_name.startswith('00000664-'):
        return 'QuPath_MP_PDAC100'
    elif slide_name.startswith('02000664-'):
        return 'QuPath_MP_PDAC200'
    elif slide_name.startswith('03000664-'):
        return 'QuPath_MP_PDAC300'
    elif slide_name.startswith('04000664-'):
        return 'QuPath_MP_PDAC400'
    elif slide_name.startswith('05000664-'):
        return 'QuPath_MP_PDAC500'
    elif slide_name.startswith('06000664-'):
        return 'QuPath_MP_PDAC600'
    else:
        return 'QuPath_MP_UNKNOWN'

def main():
    features_dir = Path('output/features')
    current_dir = features_dir / 'QuPath_MP_PDAC100'
    
    if not current_dir.exists():
        print(f"Directory {current_dir} does not exist!")
        return
    
    # Create all project directories
    projects = ['QuPath_MP_PDAC100', 'QuPath_MP_PDAC200', 'QuPath_MP_PDAC300', 
                'QuPath_MP_PDAC400', 'QuPath_MP_PDAC500', 'QuPath_MP_PDAC600', 'QuPath_MP_UNKNOWN']
    
    for project in projects:
        project_dir = features_dir / project
        project_dir.mkdir(exist_ok=True)
        print(f"Created directory: {project_dir}")
    
    # Process all feature files
    moved_count = {project: 0 for project in projects}
    
    for feature_file in current_dir.glob('*_features.csv'):
        # Extract slide name (remove _features.csv suffix)
        slide_name = feature_file.stem.replace('_features', '')
        
        # Determine correct project
        correct_project = get_project_from_slide_name(slide_name)
        
        # Move file to correct directory
        target_dir = features_dir / correct_project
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