#!/usr/bin/env python3
"""
Diversified Cluster Sampling - Script 11

Samples tiles from each global cluster using strict spatial sampling to ensure:
1. Diversity across different slides
2. Minimum spatial distance between sampled tiles
3. Balanced representation per cluster

Usage:
    # Full sampling (1000 tiles per cluster)
    python 11_diversified_cluster_sampling.py \
        --projected-tiles tile_projection_results/projected_tiles.csv \
        --tiles-base-dir output \
        --output-dir cluster_samples \
        --samples-per-cluster 1000

    # Test mode (10 tiles per cluster, 3 clusters max)
    python 11_diversified_cluster_sampling.py \
        --projected-tiles tile_projection_results/projected_tiles.csv \
        --tiles-base-dir output \
        --output-dir cluster_samples_test \
        --test-mode \
        --samples-per-cluster 10 \
        --max-clusters 3

    # Filter clusters by minimum size (only clusters with >= 1000 tiles)
    python 11_diversified_cluster_sampling.py \
        --projected-tiles tile_projection_results/projected_tiles.csv \
        --tiles-base-dir output \
        --output-dir cluster_samples_large \
        --samples-per-cluster 1000 \
        --min-cluster-size 1000

Dependencies:
    pip install numpy pandas scipy tqdm
"""

import numpy as np
import pandas as pd
import sys
import time
import json
import argparse
import os
import re
import shutil
from pathlib import Path
import warnings
from collections import defaultdict
from tqdm import tqdm
from scipy.spatial.distance import cdist

warnings.filterwarnings("ignore")

def extract_coordinates_from_filename(filename):
    """Extract spatial coordinates from tile filename (cell_X_Y_counter.jpg)"""
    basename = os.path.basename(str(filename))
    pattern = r'cell_(\d+)_(\d+)_(\d+)\.jpg'
    match = re.match(pattern, basename)
    
    if match:
        return int(match.group(1)), int(match.group(2))
    
    # Fallback
    numbers = re.findall(r'\d+', basename)
    if len(numbers) >= 3:
        return int(numbers[-3]), int(numbers[-2])
    
    return np.nan, np.nan

def load_projected_tiles(projected_tiles_path):
    """Load and validate projected tiles CSV"""
    if not Path(projected_tiles_path).exists():
        sys.exit(f"Error: File not found: {projected_tiles_path}")
    
    df = pd.read_csv(projected_tiles_path)
    required_cols = ['tile_filename', 'slide_name', 'projected_global_cluster_id']
    
    if missing := [col for col in required_cols if col not in df.columns]:
        sys.exit(f"Error: Missing columns: {missing}")
    
    # Filter valid clusters
    df = df[df['projected_global_cluster_id'] != -1].copy()
    print(f"Loaded {len(df):,} valid tiles")
    
    return df

def extract_spatial_coordinates(df):
    """Extract coordinates from filenames and add to dataframe"""
    print("Extracting coordinates...")
    coords = [extract_coordinates_from_filename(fn) for fn in tqdm(df['tile_filename'], desc="Processing")]
    df['centroid_x'], df['centroid_y'] = zip(*coords)
    df = df.dropna(subset=['centroid_x', 'centroid_y']).copy()
    print(f"Extracted coordinates for {len(df):,} tiles")
    return df

def strict_spatial_sampling(cluster_data, n_samples, min_spatial_distance=200):
    """
    Strict spatial sampling using Farthest Point Sampling.
    Ensures minimum distance between all selected tiles.
    """
    if len(cluster_data) <= n_samples:
        return cluster_data.copy()

    all_coords = cluster_data[['centroid_x', 'centroid_y']].values
    available_indices = np.arange(len(cluster_data))
    selected_indices = []

    # Select first point randomly
    np.random.seed(42)
    first_idx_pos = np.random.randint(0, len(available_indices))
    selected_indices.append(available_indices[first_idx_pos])
    available_indices = np.delete(available_indices, first_idx_pos)

    # Iteratively select farthest points
    pbar = tqdm(total=n_samples, desc="  Spatial sampling", initial=1, leave=False)
    
    while len(selected_indices) < n_samples and len(available_indices) > 0:
        selected_coords = all_coords[selected_indices]
        available_coords = all_coords[available_indices]
        
        # Calculate distances
        dist_matrix = cdist(available_coords, selected_coords, 'euclidean')
        min_dist_to_selected = dist_matrix.min(axis=1)
        
        # Filter valid points
        valid_mask = min_dist_to_selected >= min_spatial_distance
        
        if not np.any(valid_mask):
            break
            
        # Select farthest valid point
        valid_indices = available_indices[valid_mask]
        valid_distances = min_dist_to_selected[valid_mask]
        next_idx = valid_indices[np.argmax(valid_distances)]
        
        selected_indices.append(next_idx)
        available_indices = available_indices[available_indices != next_idx]
        pbar.update(1)

    pbar.close()
    return cluster_data.iloc[selected_indices].reset_index(drop=True)

def diversified_sampling_per_cluster(df, cluster_id, n_samples, max_tiles_per_slide=None, 
                                   min_spatial_distance=200):
    """Apply diversified sampling with slide stratification and spatial constraints"""
    cluster_data = df[df['projected_global_cluster_id'] == cluster_id].copy()
    
    if len(cluster_data) == 0:
        return pd.DataFrame()
    
    if len(cluster_data) <= n_samples:
        return cluster_data
    
    print(f"Cluster {cluster_id}: {len(cluster_data):,} → {n_samples:,} tiles")
    
    # Slide stratification
    slide_counts = cluster_data['slide_name'].value_counts()
    n_slides = len(slide_counts)
    
    if max_tiles_per_slide is None:
        max_tiles_per_slide = max(10, n_samples // n_slides + 50)
    
    # Proportional allocation per slide
    slide_proportions = slide_counts / len(cluster_data)
    slide_targets = (slide_proportions * n_samples).round().astype(int)
    slide_targets = np.minimum(slide_targets, max_tiles_per_slide)
    slide_targets = np.minimum(slide_targets, slide_counts.values)
    
    # Distribute remaining samples if needed
    if (total_targeted := slide_targets.sum()) < n_samples:
        remaining = n_samples - total_targeted
        for i, slide_name in enumerate(slide_counts.index):
            if remaining <= 0:
                break
            capacity = min(slide_counts[slide_name] - slide_targets[i], 
                          max_tiles_per_slide - slide_targets[i])
            if capacity > 0:
                add = min(remaining, capacity)
                slide_targets[i] += add
                remaining -= add
    
    # Sample from each slide with spatial diversity
    sampled_tiles_list = []
    for i, slide_name in enumerate(slide_counts.index):
        if slide_targets[i] > 0:
            slide_data = cluster_data[cluster_data['slide_name'] == slide_name]
            slide_sampled = strict_spatial_sampling(slide_data, slide_targets[i], min_spatial_distance)
            sampled_tiles_list.append(slide_sampled)
    
    if not sampled_tiles_list:
        return pd.DataFrame()
    
    final_sampled = pd.concat(sampled_tiles_list, ignore_index=True)
    
    # Adjust to exact n_samples
    if len(final_sampled) > n_samples:
        final_sampled = final_sampled.sample(n=n_samples, random_state=42)
    elif len(final_sampled) < n_samples:
        remaining_tiles = cluster_data[~cluster_data.index.isin(final_sampled.index)]
        if len(remaining_tiles) > 0:
            additional = min(n_samples - len(final_sampled), len(remaining_tiles))
            final_sampled = pd.concat([final_sampled, remaining_tiles.sample(n=additional, random_state=42)])
    
    return final_sampled.reset_index(drop=True)

def copy_tiles_to_cluster_dirs(sampled_tiles_df, tiles_base_dir, output_dir):
    """Copy sampled tiles to organized cluster subdirectories"""
    print("Copying tiles...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    tiles_base_path = Path(tiles_base_dir)
    
    if not tiles_base_path.exists():
        sys.exit(f"ERROR: Tiles base directory not found: {tiles_base_path}")
    
    successful, failed = 0, 0
    
    for cluster_id, cluster_group in tqdm(sampled_tiles_df.groupby('projected_global_cluster_id'), 
                                         desc="Copying"):
        cluster_dir = output_path / f"cluster_{cluster_id:03d}"
        cluster_dir.mkdir(exist_ok=True)
        
        for _, tile_row in cluster_group.iterrows():
            source_path = tiles_base_path / tile_row['tile_filename']
            
            if source_path.exists():
                try:
                    shutil.copy2(source_path, cluster_dir / Path(tile_row['tile_filename']).name)
                    successful += 1
                except:
                    failed += 1
            else:
                failed += 1
    
    print(f"Copied {successful:,} tiles ({failed} failed)")
    return successful, failed

def save_sampling_results(sampled_tiles_df, output_dir, args, total_time):
    """Save sampling results with metadata"""
    output_path = Path(output_dir)
    
    # Save sampled tiles CSV
    sampled_tiles_df.to_csv(output_path / 'sampled_tiles.csv', index=False)
    
    # Save metadata
    metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'parameters': {
            'samples_per_cluster': args.samples_per_cluster,
            'min_spatial_distance': args.min_spatial_distance,
            'max_tiles_per_slide': args.max_tiles_per_slide,
            'min_cluster_size': args.min_cluster_size,
            'test_mode': args.test_mode
        },
        'results': {
            'n_clusters': int(sampled_tiles_df['projected_global_cluster_id'].nunique()),
            'total_tiles': len(sampled_tiles_df),
            'n_slides': int(sampled_tiles_df['slide_name'].nunique())
        },
        'processing_time_minutes': total_time / 60
    }
    
    with open(output_path / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")
    print(f"  • sampled_tiles.csv")
    print(f"  • metadata.json")
    print(f"  • cluster_XXX/ directories")

def main():
    parser = argparse.ArgumentParser(description="Diversified Cluster Sampling - Script 11")
    
    parser.add_argument('--projected-tiles', required=True, 
                       help='Path to projected_tiles.csv from script 07')
    parser.add_argument('--tiles-base-dir', required=True,
                       help='Base directory containing tile images')
    parser.add_argument('--output-dir', default='cluster_samples',
                       help='Output directory (default: cluster_samples)')
    parser.add_argument('--samples-per-cluster', type=int, default=1000,
                       help='Tiles per cluster (default: 1000)')
    parser.add_argument('--min-spatial-distance', type=int, default=200,
                       help='Minimum distance between tiles (default: 200)')
    parser.add_argument('--max-tiles-per-slide', type=int, default=None,
                       help='Max tiles per slide (default: auto)')
    parser.add_argument('--test-mode', action='store_true',
                       help='Test mode: process only a few clusters')
    parser.add_argument('--max-clusters', type=int, default=3,
                       help='Max clusters in test mode (default: 3)')
    parser.add_argument('--min-cluster-size', type=int, default=0,
                       help='Minimum cluster size to process (default: 0)')
    
    args = parser.parse_args()
    
    print("Diversified Cluster Sampling - Script 11")
    print(f"Samples per cluster: {args.samples_per_cluster}")
    print(f"Min spatial distance: {args.min_spatial_distance}")
    print(f"Min cluster size: {args.min_cluster_size}")
    print(f"Test mode: {args.test_mode}")
    
    start_time = time.time()
    
    # Load and process
    df = load_projected_tiles(args.projected_tiles)
    df = extract_spatial_coordinates(df)
    
    # Filter clusters by size
    cluster_counts = df['projected_global_cluster_id'].value_counts().sort_index()
    valid_clusters = cluster_counts[cluster_counts >= args.min_cluster_size].index
    df = df[df['projected_global_cluster_id'].isin(valid_clusters)]
    
    if args.min_cluster_size > 0:
        print(f"Filtered to {len(valid_clusters)} clusters with size >= {args.min_cluster_size}")
        print(f"Remaining tiles: {len(df):,}")
    
    # Test mode filtering
    if args.test_mode:
        top_clusters = valid_clusters[:args.max_clusters]
        df = df[df['projected_global_cluster_id'].isin(top_clusters)]
        print(f"Test mode: {len(df):,} tiles from {len(top_clusters)} clusters")
    
    # Sample from each cluster
    clusters = df['projected_global_cluster_id'].unique()
    print(f"\nSampling {len(clusters)} clusters...")
    
    sampled_tiles_list = []
    for cluster_id in tqdm(sorted(clusters), desc="Processing"):
        cluster_sampled = diversified_sampling_per_cluster(
            df, cluster_id, args.samples_per_cluster,
            max_tiles_per_slide=args.max_tiles_per_slide,
            min_spatial_distance=args.min_spatial_distance
        )
        if len(cluster_sampled) > 0:
            sampled_tiles_list.append(cluster_sampled)
    
    if not sampled_tiles_list:
        sys.exit("Error: No tiles sampled")
    
    sampled_tiles_df = pd.concat(sampled_tiles_list, ignore_index=True)
    print(f"\nSampled {len(sampled_tiles_df):,} tiles total")
    
    # Copy tiles
    copy_tiles_to_cluster_dirs(sampled_tiles_df, args.tiles_base_dir, args.output_dir)
    
    # Save results
    total_time = time.time() - start_time
    save_sampling_results(sampled_tiles_df, args.output_dir, args, total_time)
    
    print(f"\nCompleted in {total_time/60:.1f} minutes")

if __name__ == "__main__":
    main()
