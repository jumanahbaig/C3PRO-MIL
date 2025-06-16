#!/usr/bin/env python3
"""
Verify which feature files correspond to slides that actually have tiles.
"""

from pathlib import Path

def main():
    features_dir = Path('output/features/QuPath_MP_PDAC100')
    tiles_dir = Path('output/tiles')
    
    if not features_dir.exists():
        print(f"Features directory not found: {features_dir}")
        return
    
    if not tiles_dir.exists():
        print(f"Tiles directory not found: {tiles_dir}")
        return
    
    # Get all feature files
    feature_files = list(features_dir.glob('*_features.csv'))
    print(f"Found {len(feature_files)} feature files in PDAC100")
    
    # Check which ones have corresponding tile directories
    has_tiles = []
    no_tiles = []
    
    for feature_file in feature_files:
        slide_name = feature_file.stem.replace('_features', '')
        tile_dir = tiles_dir / slide_name
        
        if tile_dir.exists():
            # Count tiles in the directory
            tile_count = 0
            for search_dir in [tile_dir, tile_dir / 'all_cells']:
                if search_dir.exists():
                    tile_count += len(list(search_dir.glob('*.jpg')))
                    tile_count += len(list(search_dir.glob('*.jpeg')))
                    tile_count += len(list(search_dir.glob('*.png')))
            
            has_tiles.append((slide_name, tile_count))
        else:
            no_tiles.append(slide_name)
    
    print(f"\n=== TILE VERIFICATION ===")
    print(f"Feature files with tiles: {len(has_tiles)}")
    print(f"Feature files WITHOUT tiles: {len(no_tiles)}")
    
    if no_tiles:
        print(f"\nSlides with features but NO tiles:")
        for slide in no_tiles:
            print(f"  {slide}")
    
    if has_tiles:
        print(f"\nSlides with both features and tiles (first 10):")
        for slide, count in has_tiles[:10]:
            print(f"  {slide}: {count} tiles")
    
    # Summary
    print(f"\n=== SUMMARY ===")
    print(f"Total feature files: {len(feature_files)}")
    print(f"With tiles: {len(has_tiles)}")
    print(f"Without tiles: {len(no_tiles)}")
    print(f"Expected (from earlier analysis): 78 slides should have tiles")

if __name__ == '__main__':
    main() 