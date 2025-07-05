#!/usr/bin/env python3
"""
Sample Cluster Tiles Script
Select representative tiles from each cluster for visual inspection

Usage:
    python sample_cluster_tiles.py --clustering-results clustering_results.csv --tiles-base-dir /path/to/tiles --output-dir cluster_samples

Features:
    - Samples 10 tiles per cluster (configurable)
    - Searches across multiple tile directories
    - Creates organized directory structure
    - Generates summary report with cluster statistics
"""

import pandas as pd
import numpy as np
import shutil
import os
from pathlib import Path
import argparse
import json
from collections import defaultdict
import random

def find_tile_files(tiles_base_dir, tile_filename, subdirectory=None):
    """Find a tile file using subdirectory hint for speed"""
    tiles_base_path = Path(tiles_base_dir)
    
    # If we have subdirectory info, search there first (MUCH faster!)
    if subdirectory and subdirectory != 'unknown':
        target_dir = tiles_base_path / subdirectory
        if target_dir.exists():
            # Quick search in the specific subdirectory
            for root, dirs, files in os.walk(target_dir):
                if tile_filename in files:
                    return Path(root) / tile_filename
    
    # Fallback: quick check in common locations only (no deep search)
    quick_dirs = [
        tiles_base_path / 'tiles',
        tiles_base_path / 'tiles_Cancer100',
        tiles_base_path / 'tiles_Cancer200', 
        tiles_base_path / 'tiles_Cancer300',
        tiles_base_path / 'tiles_NoCancer100',
        tiles_base_path / 'tiles_NoCancer200'
    ]
    
    for dir_path in quick_dirs:
        if dir_path.exists():
            # Only check immediate subdirectories (2 levels max)
            try:
                for subdir in dir_path.iterdir():
                    if subdir.is_dir():
                        for subsubdir in subdir.iterdir():
                            if subsubdir.is_dir():
                                potential_file = subsubdir / tile_filename
                                if potential_file.exists():
                                    return potential_file
            except (PermissionError, OSError):
                continue
    
    return None

def load_clustering_results(clustering_file):
    """Load clustering results and prepare for sampling"""
    print(f"📂 Loading clustering results from {clustering_file}...")
    
    df = pd.read_csv(clustering_file)
    
    print(f"   📊 Total cells: {len(df):,}")
    print(f"   📊 Unique clusters: {df['cluster'].nunique()}")
    
    # Check available columns
    print(f"   📋 Available columns: {list(df.columns)}")
    
    # Handle different column names for slide identification
    slide_col = None
    if 'slide_name' in df.columns:
        slide_col = 'slide_name'
    elif 'slide' in df.columns:
        slide_col = 'slide'
    elif any('slide' in col.lower() for col in df.columns):
        slide_col = [col for col in df.columns if 'slide' in col.lower()][0]
    
    if slide_col:
        print(f"   📊 Unique slides: {df[slide_col].nunique()}")
    else:
        print(f"   ⚠️  No slide column found")
    
    # Check for diagnostic column
    diagnostic_col = None
    if 'diagnostic' in df.columns:
        diagnostic_col = 'diagnostic'
    elif 'diagnosis' in df.columns:
        diagnostic_col = 'diagnosis'
    elif any('diag' in col.lower() for col in df.columns):
        diagnostic_col = [col for col in df.columns if 'diag' in col.lower()][0]
    
    if diagnostic_col:
        print(f"   📊 Diagnostic column: {diagnostic_col}")
        print(f"   📊 Unique diagnostics: {df[diagnostic_col].unique().tolist()}")
    else:
        print(f"   ⚠️  No diagnostic column found - will use placeholder")
    
    # Group by cluster
    cluster_groups = df.groupby('cluster')
    
    cluster_stats = []
    for cluster_id, group in cluster_groups:
        stats = {
            'cluster': cluster_id,
            'total_cells': len(group),
        }
        
        # Add slide info if available
        if slide_col:
            stats['unique_slides'] = group[slide_col].nunique()
        else:
            stats['unique_slides'] = 'N/A'
        
        # Add diagnostic info if available
        if diagnostic_col:
            stats['diagnostics'] = group[diagnostic_col].unique().tolist()
        else:
            stats['diagnostics'] = ['Unknown']
        
        cluster_stats.append(stats)
    
    cluster_stats_df = pd.DataFrame(cluster_stats)
    cluster_stats_df = cluster_stats_df.sort_values('total_cells', ascending=False)
    
    print(f"\n📊 Cluster Statistics:")
    for _, row in cluster_stats_df.head(10).iterrows():
        print(f"   Cluster {row['cluster']:2d}: {row['total_cells']:6,} cells, {row['unique_slides']} slides, {row['diagnostics']}")
    
    return df, cluster_stats_df

def sample_tiles_per_cluster(df, n_samples=10, random_seed=42):
    """Sample n tiles from each cluster"""
    print(f"\n🎯 Sampling {n_samples} tiles per cluster...")
    
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    sampled_tiles = []
    
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        
        # Sample tiles (with replacement if cluster has fewer than n_samples)
        if len(cluster_data) >= n_samples:
            sampled = cluster_data.sample(n=n_samples, random_state=random_seed)
        else:
            # If cluster has fewer tiles, take all of them
            sampled = cluster_data.copy()
            print(f"   ⚠️  Cluster {cluster_id} has only {len(cluster_data)} tiles (taking all)")
        
        sampled_tiles.append(sampled)
        print(f"   ✅ Cluster {cluster_id:2d}: sampled {len(sampled):2d} tiles")
    
    sampled_df = pd.concat(sampled_tiles, ignore_index=True)
    
    print(f"\n📊 Total sampled tiles: {len(sampled_df):,}")
    return sampled_df

def copy_sampled_tiles(sampled_df, tiles_base_dir, output_dir):
    """Copy sampled tiles to organized directory structure"""
    print(f"\n📁 Copying tiles to {output_dir}...")
    
    # First, let's examine what's in the columns to understand the path structure
    print(f"   🔍 Examining path structure...")
    sample_rows = sampled_df.head(3)
    for idx, row in sample_rows.iterrows():
        print(f"   📋 Sample {idx+1}:")
        if 'tile_filename' in row:
            print(f"      tile_filename: {row['tile_filename']}")
        if 'subdirectory' in row:
            print(f"      subdirectory: {row['subdirectory']}")
        if 'slide_name' in row:
            print(f"      slide_name: {row['slide_name']}")
        print()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create directory structure
    clusters_dir = output_path / "clusters"
    clusters_dir.mkdir(exist_ok=True)
    
    # Track statistics
    copy_stats = defaultdict(int)
    failed_copies = []
    total_tiles = len(sampled_df)
    
    print(f"   🚀 Processing {total_tiles} tiles with direct path construction...")
    
    for idx, row in sampled_df.iterrows():
        # Progress indicator every 50 tiles
        if (idx + 1) % 50 == 0 or idx == 0:
            print(f"   📊 Progress: {idx + 1}/{total_tiles} tiles ({(idx + 1)/total_tiles*100:.1f}%)")
        cluster_id = row['cluster']
        
        # Get tile filename (handle different column names)
        tile_filename = 'unknown.jpg'
        if 'tile_filename' in row:
            tile_filename = row['tile_filename']
        elif 'filename' in row:
            tile_filename = row['filename']
        elif any('filename' in col.lower() for col in sampled_df.columns):
            filename_col = [col for col in sampled_df.columns if 'filename' in col.lower()][0]
            tile_filename = row[filename_col]
        
        # Get slide name (handle different column names)
        slide_name = 'unknown'
        if 'slide_name' in row:
            slide_name = row['slide_name']
        elif 'slide' in row:
            slide_name = row['slide']
        elif any('slide' in col.lower() for col in sampled_df.columns):
            slide_col = [col for col in sampled_df.columns if 'slide' in col.lower()][0]
            slide_name = row[slide_col]
        
        # Get diagnostic (handle missing column)
        diagnostic = 'unknown'
        if 'diagnostic' in row:
            diagnostic = row['diagnostic']
        elif 'diagnosis' in row:
            diagnostic = row['diagnosis']
        elif any('diag' in col.lower() for col in sampled_df.columns):
            diag_col = [col for col in sampled_df.columns if 'diag' in col.lower()][0]
            diagnostic = row[diag_col]
        
        # Get subdirectory info
        subdirectory = None
        if 'subdirectory' in row:
            subdirectory = row['subdirectory']
        
        # Create cluster directory
        cluster_dir = clusters_dir / f"cluster_{cluster_id:02d}"
        cluster_dir.mkdir(exist_ok=True)
        
        # Construct direct path based on what we see in the data!
        source_file = None
        
        # Debug: show what we're trying for first few files
        if idx < 3:
            print(f"   🔧 Debug {idx+1}: Looking for {tile_filename}")
            print(f"       Current working dir: {Path.cwd()}")
        
        # From the examples, tile_filename contains full path: "output/tiles_Cancer200/slide/all_cells/file.jpg"
        if tile_filename.startswith('output/'):
            # tile_filename already has the full path from project root
            direct_path = Path('.') / tile_filename  # ./output/tiles_Cancer200/...
            if idx < 3:
                print(f"       Method 1 trying: {direct_path.absolute()}")
                print(f"       Exists: {direct_path.exists()}")
                if direct_path.parent.exists():
                    print(f"       Parent dir exists, checking files...")
                    try:
                        files_in_dir = list(direct_path.parent.iterdir())[:5]  # First 5 files
                        print(f"       Files in parent: {[f.name for f in files_in_dir]}")
                    except:
                        print(f"       Cannot list parent directory")
            
            if direct_path.exists():
                source_file = direct_path
                if idx < 3:
                    print(f"   ✅ Method 1: Found {tile_filename}")
        
        # If that doesn't work, try removing 'output/' prefix and using tiles_base_dir
        if source_file is None and tile_filename.startswith('output/'):
            relative_path = tile_filename[7:]  # Remove 'output/' prefix
            direct_path = Path(tiles_base_dir) / relative_path
            if idx < 3:
                print(f"       Method 2 trying: {direct_path.absolute()}")
                print(f"       Exists: {direct_path.exists()}")
            
            if direct_path.exists():
                source_file = direct_path
                if idx < 3:
                    print(f"   ✅ Method 2: Found {relative_path}")
        
        # Try the tile_filename as-is (maybe it's relative to tiles_base_dir)
        if source_file is None:
            direct_path = Path(tiles_base_dir) / tile_filename
            if idx < 3:
                print(f"       Method 3 trying: {direct_path.absolute()}")
                print(f"       Exists: {direct_path.exists()}")
            
            if direct_path.exists():
                source_file = direct_path
                if idx < 3:
                    print(f"   ✅ Method 3: Found with base path")
        
        # Last resort: use old search method
        if source_file is None:
            source_file = find_tile_files(tiles_base_dir, Path(tile_filename).name, subdirectory)
            if source_file and idx < 3:
                print(f"   ✅ Method 4: Found via search")
        
        # Final debug for first few files
        if idx < 3 and source_file is None:
            print(f"   ❌ Debug {idx+1}: All methods failed for {Path(tile_filename).name}")
        
        if source_file and source_file.exists():
            # Create descriptive filename
            new_filename = f"{slide_name}_{diagnostic}_{tile_filename}"
            dest_file = cluster_dir / new_filename
            
            # Copy the file
            try:
                shutil.copy2(source_file, dest_file)
                copy_stats[cluster_id] += 1
                
                # Only show first copy per cluster to reduce spam
                if copy_stats[cluster_id] == 1:
                    print(f"   ✅ Cluster {cluster_id:2d}: Found tiles in {subdirectory or 'multiple dirs'}")
                    
            except Exception as e:
                failed_copies.append({
                    'cluster': cluster_id,
                    'tile': tile_filename,
                    'error': str(e)
                })
                if len(failed_copies) <= 10:  # Only show first 10 errors
                    print(f"   ❌ Failed to copy {tile_filename}: {e}")
        else:
            failed_copies.append({
                'cluster': cluster_id,
                'tile': tile_filename,
                'error': 'File not found'
            })
            if len(failed_copies) <= 10:  # Only show first 10 missing files
                print(f"   ❌ File not found: {tile_filename}")
    
    # Print summary
    print(f"\n📊 Copy Summary:")
    total_copied = sum(copy_stats.values())
    print(f"   ✅ Successfully copied: {total_copied:,} tiles")
    print(f"   ❌ Failed copies: {len(failed_copies)}")
    print(f"   🎯 Success rate: {total_copied/total_tiles*100:.1f}%")
    
    if len(failed_copies) > 10:
        print(f"   ⚠️  Only showing first 10 errors (total: {len(failed_copies)})")
    
    # Show cluster summary (only clusters with issues)
    print(f"\n📊 Cluster Copy Status:")
    for cluster_id in sorted(copy_stats.keys()):
        expected = len(sampled_df[sampled_df['cluster'] == cluster_id])
        actual = copy_stats[cluster_id]
        if actual != expected:
            print(f"   Cluster {cluster_id:2d}: {actual:2d}/{expected:2d} tiles ({'⚠️ INCOMPLETE' if actual < expected else '✅'})")
        elif cluster_id % 10 == 0:  # Show every 10th cluster if complete
            print(f"   Cluster {cluster_id:2d}: {actual:2d}/{expected:2d} tiles ✅")
    
    return copy_stats, failed_copies

def create_cluster_overview(sampled_df, output_dir, copy_stats):
    """Create an overview of sampled clusters"""
    print(f"\n📋 Creating cluster overview...")
    
    output_path = Path(output_dir)
    
    # Create overview CSV
    overview_data = []
    for cluster_id in sorted(sampled_df['cluster'].unique()):
        cluster_data = sampled_df[sampled_df['cluster'] == cluster_id]
        
        # Handle slide column
        slide_col = None
        if 'slide_name' in cluster_data.columns:
            slide_col = 'slide_name'
        elif 'slide' in cluster_data.columns:
            slide_col = 'slide'
        elif any('slide' in col.lower() for col in cluster_data.columns):
            slide_col = [col for col in cluster_data.columns if 'slide' in col.lower()][0]
        
        # Handle diagnostic column
        diagnostic_col = None
        if 'diagnostic' in cluster_data.columns:
            diagnostic_col = 'diagnostic'
        elif 'diagnosis' in cluster_data.columns:
            diagnostic_col = 'diagnosis'
        elif any('diag' in col.lower() for col in cluster_data.columns):
            diagnostic_col = [col for col in cluster_data.columns if 'diag' in col.lower()][0]
        
        overview_data.append({
            'cluster': cluster_id,
            'sampled_tiles': len(cluster_data),
            'copied_tiles': copy_stats.get(cluster_id, 0),
            'unique_slides': cluster_data[slide_col].nunique() if slide_col else 'N/A',
            'diagnostics': ', '.join(cluster_data[diagnostic_col].unique()) if diagnostic_col else 'Unknown',
            'slides': ', '.join(cluster_data[slide_col].unique()[:3]) if slide_col else 'N/A'  # First 3 slides
        })
    
    overview_df = pd.DataFrame(overview_data)
    overview_df.to_csv(output_path / 'cluster_overview.csv', index=False)
    
    # Create detailed sample list
    sampled_df.to_csv(output_path / 'sampled_tiles_detailed.csv', index=False)
    
    # Create summary report
    summary = {
        'analysis_date': pd.Timestamp.now().isoformat(),
        'total_clusters': len(overview_df),
        'total_sampled_tiles': len(sampled_df),
        'total_copied_tiles': sum(copy_stats.values()),
        'clusters_with_samples': len([c for c in copy_stats.values() if c > 0]),
        'directory_structure': 'clusters/cluster_XX/',
        'files_generated': [
            'cluster_overview.csv',
            'sampled_tiles_detailed.csv',
            'clusters/ (directory with tile images)'
        ]
    }
    
    with open(output_path / 'sampling_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"   ✅ Overview saved to {output_path}")
    print(f"   📊 {len(overview_df)} clusters processed")
    print(f"   📊 {summary['total_copied_tiles']} tiles copied")

def main():
    parser = argparse.ArgumentParser(description="Sample representative tiles from each cluster")
    parser.add_argument('--clustering-results', required=True, help='Path to clustering results CSV')
    parser.add_argument('--tiles-base-dir', required=True, help='Base directory containing tile folders')
    parser.add_argument('--output-dir', default='cluster_tile_samples', help='Output directory for sampled tiles')
    parser.add_argument('--n-samples', type=int, default=10, help='Number of tiles to sample per cluster')
    parser.add_argument('--random-seed', type=int, default=42, help='Random seed for reproducible sampling')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🎯 CLUSTER TILE SAMPLING")
    print("="*70)
    print(f"Clustering results: {args.clustering_results}")
    print(f"Tiles base directory: {args.tiles_base_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Samples per cluster: {args.n_samples}")
    print("="*70)
    
    # Load clustering results
    df, cluster_stats = load_clustering_results(args.clustering_results)
    
    # Sample tiles per cluster
    sampled_df = sample_tiles_per_cluster(df, args.n_samples, args.random_seed)
    
    # Copy sampled tiles
    copy_stats, failed_copies = copy_sampled_tiles(sampled_df, args.tiles_base_dir, args.output_dir)
    
    # Create overview
    create_cluster_overview(sampled_df, args.output_dir, copy_stats)
    
    print("\n" + "="*70)
    print("✅ CLUSTER TILE SAMPLING COMPLETED!")
    print("="*70)
    print(f"📁 Results saved to: {args.output_dir}")
    print(f"📊 Directory structure:")
    print(f"   {args.output_dir}/")
    print(f"   ├── clusters/")
    print(f"   │   ├── cluster_00/")
    print(f"   │   ├── cluster_01/")
    print(f"   │   └── ...")
    print(f"   ├── cluster_overview.csv")
    print(f"   ├── sampled_tiles_detailed.csv")
    print(f"   └── sampling_summary.json")
    print("="*70)

if __name__ == "__main__":
    main() 