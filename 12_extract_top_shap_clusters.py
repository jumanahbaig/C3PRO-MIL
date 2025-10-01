#!/usr/bin/env python3
"""
Extract Top SHAP Clusters for Slide Illustration - Script 12

Extracts tiles from the most important clusters (highest/lowest SHAP scores)
for one or multiple slides, using diversified spatial sampling.

Usage:
    # Single slide
    python 12_extract_top_shap_clusters.py \
        --slide-names SLIDE_001 \
        --spatial-scores spatial_analysis/tile_scores.csv \
        --tiles-base-dir output

    # Multiple slides
    python 12_extract_top_shap_clusters.py \
        --slide-names SLIDE_001,SLIDE_002,SLIDE_003 \
        --spatial-scores spatial_analysis/tile_scores.csv \
        --tiles-base-dir output \
        --n-tiles-per-cluster 100 \
        --n-top-clusters 10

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
import shutil
from pathlib import Path
from tqdm import tqdm
from scipy.spatial.distance import cdist

def load_scores(spatial_scores_path):
    """Load spatial scores CSV once"""
    if not Path(spatial_scores_path).exists():
        sys.exit(f"Error: File not found: {spatial_scores_path}")
    
    print(f"Loading spatial scores from: {spatial_scores_path}")
    df = pd.read_csv(spatial_scores_path)
    
    # Check required columns
    required_cols = ['slide_name', 'tile_filename', 'global_cluster_id', 'shap_value', 
                     'centroid_x', 'centroid_y']
    if missing := [col for col in required_cols if col not in df.columns]:
        sys.exit(f"Error: Missing columns: {missing}")
    
    print(f"Loaded {len(df):,} tiles from {df['slide_name'].nunique()} slides")
    return df

def filter_for_slide(df, slide_identifier):
    """Filter data for a specific slide using flexible matching"""
    # Try exact match first
    df_slide = df[df['slide_name'] == slide_identifier].copy()
    
    # If no exact match, try partial match (contains)
    if len(df_slide) == 0:
        df_slide = df[df['slide_name'].str.contains(slide_identifier, case=False, na=False)].copy()
    
    if len(df_slide) == 0:
        print(f"Warning: No tiles found for slide identifier: {slide_identifier}")
        return None
    
    # Get actual slide name(s) found
    actual_slides = df_slide['slide_name'].unique()
    if len(actual_slides) > 1:
        print(f"\nWarning: Identifier '{slide_identifier}' matched multiple slides:")
        for slide in actual_slides:
            print(f"  - {slide}")
        print("Processing all matches together")
    
    actual_slide = actual_slides[0] if len(actual_slides) == 1 else slide_identifier
    print(f"\nSlide '{slide_identifier}' → {len(df_slide):,} tiles")
    
    return df_slide, actual_slide

def identify_top_clusters(df, n_top_clusters):
    """Identify top positive and negative SHAP clusters"""
    
    # Group by cluster and get unique SHAP value (should be same for all tiles in cluster)
    cluster_shap = df.groupby('global_cluster_id')['shap_value'].first().sort_values()
    
    print(f"\nCluster SHAP scores (total {len(cluster_shap)} clusters):")
    print(f"  Range: [{cluster_shap.min():.4f}, {cluster_shap.max():.4f}]")
    
    # Top negative (lowest SHAP)
    top_negative = cluster_shap.head(n_top_clusters)
    print(f"\nTop {n_top_clusters} NEGATIVE SHAP clusters:")
    for cluster_id, shap_val in top_negative.items():
        n_tiles = len(df[df['global_cluster_id'] == cluster_id])
        print(f"  Cluster {cluster_id}: SHAP={shap_val:.4f} ({n_tiles:,} tiles)")
    
    # Top positive (highest SHAP)
    top_positive = cluster_shap.tail(n_top_clusters)
    print(f"\nTop {n_top_clusters} POSITIVE SHAP clusters:")
    for cluster_id, shap_val in top_positive.items():
        n_tiles = len(df[df['global_cluster_id'] == cluster_id])
        print(f"  Cluster {cluster_id}: SHAP={shap_val:.4f} ({n_tiles:,} tiles)")
    
    return top_positive, top_negative

def identify_largest_clusters(df, n_largest=3):
    """Identify the largest clusters by tile count"""
    cluster_sizes = df.groupby('global_cluster_id').size().sort_values(ascending=False)
    
    largest_clusters = cluster_sizes.head(n_largest)
    print(f"\nTop {n_largest} LARGEST clusters:")
    for cluster_id, n_tiles in largest_clusters.items():
        shap_val = df[df['global_cluster_id'] == cluster_id]['shap_value'].iloc[0]
        print(f"  Cluster {cluster_id}: {n_tiles:,} tiles (SHAP={shap_val:.4f})")
    
    return largest_clusters

def strict_spatial_sampling(cluster_data, n_samples, min_spatial_distance=300):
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
    pbar = tqdm(total=n_samples, desc="  Sampling", initial=1, leave=False)
    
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

def sample_cluster_tiles(df, cluster_id, shap_value, n_tiles_per_cluster, min_spatial_distance):
    """Sample tiles from a specific cluster"""
    cluster_data = df[df['global_cluster_id'] == cluster_id].copy()
    
    n_available = len(cluster_data)
    n_to_sample = min(n_tiles_per_cluster, n_available)
    
    print(f"Cluster {cluster_id} (SHAP={shap_value:.4f}): {n_available:,} tiles → {n_to_sample:,}")
    
    sampled = strict_spatial_sampling(cluster_data, n_to_sample, min_spatial_distance)
    
    return sampled

def copy_tiles_to_output(sampled_tiles, tiles_base_dir, output_dir, slide_name, 
                         cluster_id, shap_value, category):
    """Copy sampled tiles to organized directory structure"""
    
    # Create output directory
    cluster_dir_name = f"cluster_{cluster_id:03d}_shap_{shap_value:.4f}"
    output_path = Path(output_dir) / slide_name / category / cluster_dir_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    tiles_base_path = Path(tiles_base_dir)
    
    successful = 0
    failed = 0
    
    for _, tile_row in sampled_tiles.iterrows():
        source_path = tiles_base_path / tile_row['tile_filename']
        
        if source_path.exists():
            try:
                dest_path = output_path / Path(tile_row['tile_filename']).name
                shutil.copy2(source_path, dest_path)
                successful += 1
            except:
                failed += 1
        else:
            failed += 1
    
    return successful, failed

def process_slide(df_slide, top_positive, top_negative, largest_clusters, tiles_base_dir, 
                  output_dir, slide_name, n_tiles_per_cluster, min_spatial_distance):
    """Process all top clusters for the slide"""
    
    results = {
        'slide_name': slide_name,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_tiles_in_slide': len(df_slide),
        'high_positive_SHAP': {},
        'high_negative_SHAP': {},
        'largest_clusters': {},
        'copy_stats': {'successful': 0, 'failed': 0}
    }
    
    all_sampled_tiles = []
    
    # Process positive SHAP clusters
    print("\n" + "="*60)
    print("Processing HIGH POSITIVE SHAP clusters")
    print("="*60)
    
    for cluster_id, shap_value in top_positive.items():
        sampled = sample_cluster_tiles(df_slide, cluster_id, shap_value, 
                                       n_tiles_per_cluster, min_spatial_distance)
        
        if len(sampled) > 0:
            sampled['category'] = 'high_positive_SHAP'
            all_sampled_tiles.append(sampled)
            
            success, fail = copy_tiles_to_output(sampled, tiles_base_dir, output_dir, 
                                                 slide_name, cluster_id, shap_value, 
                                                 'high_positive_SHAP')
            
            results['high_positive_SHAP'][int(cluster_id)] = {
                'shap_value': float(shap_value),
                'n_tiles_sampled': len(sampled),
                'n_tiles_copied': success
            }
            results['copy_stats']['successful'] += success
            results['copy_stats']['failed'] += fail
    
    # Process negative SHAP clusters
    print("\n" + "="*60)
    print("Processing HIGH NEGATIVE SHAP clusters")
    print("="*60)
    
    for cluster_id, shap_value in top_negative.items():
        sampled = sample_cluster_tiles(df_slide, cluster_id, shap_value, 
                                       n_tiles_per_cluster, min_spatial_distance)
        
        if len(sampled) > 0:
            sampled['category'] = 'high_negative_SHAP'
            all_sampled_tiles.append(sampled)
            
            success, fail = copy_tiles_to_output(sampled, tiles_base_dir, output_dir, 
                                                 slide_name, cluster_id, shap_value, 
                                                 'high_negative_SHAP')
            
            results['high_negative_SHAP'][int(cluster_id)] = {
                'shap_value': float(shap_value),
                'n_tiles_sampled': len(sampled),
                'n_tiles_copied': success
            }
            results['copy_stats']['successful'] += success
            results['copy_stats']['failed'] += fail
    
    # Process largest clusters
    print("\n" + "="*60)
    print("Processing LARGEST clusters (1000 tiles each)")
    print("="*60)
    
    for cluster_id, n_tiles_total in largest_clusters.items():
        shap_value = df_slide[df_slide['global_cluster_id'] == cluster_id]['shap_value'].iloc[0]
        sampled = sample_cluster_tiles(df_slide, cluster_id, shap_value, 
                                       1000, min_spatial_distance)
        
        if len(sampled) > 0:
            sampled['category'] = 'largest_clusters'
            all_sampled_tiles.append(sampled)
            
            success, fail = copy_tiles_to_output(sampled, tiles_base_dir, output_dir, 
                                                 slide_name, cluster_id, shap_value, 
                                                 'largest_clusters')
            
            results['largest_clusters'][int(cluster_id)] = {
                'total_tiles_in_cluster': int(n_tiles_total),
                'shap_value': float(shap_value),
                'n_tiles_sampled': len(sampled),
                'n_tiles_copied': success
            }
            results['copy_stats']['successful'] += success
            results['copy_stats']['failed'] += fail
    
    # Combine all sampled tiles
    sampled_tiles_df = pd.concat(all_sampled_tiles, ignore_index=True) if all_sampled_tiles else pd.DataFrame()
    
    return results, sampled_tiles_df

def save_results(results, sampled_tiles_df, output_dir, slide_name, args):
    """Save metadata and sampled tiles list"""
    
    output_path = Path(output_dir) / slide_name
    
    # Save metadata JSON
    metadata_file = output_path / 'metadata.json'
    metadata = {
        **results,
        'parameters': {
            'n_tiles_per_cluster': args.n_tiles_per_cluster,
            'n_top_clusters': args.n_top_clusters,
            'min_spatial_distance': args.min_spatial_distance
        },
        'summary': {
            'total_tiles_in_slide': results['total_tiles_in_slide'],
            'total_clusters_processed': len(results['high_positive_SHAP']) + len(results['high_negative_SHAP']) + len(results['largest_clusters']),
            'total_tiles_sampled': len(sampled_tiles_df),
            'total_tiles_copied': results['copy_stats']['successful']
        }
    }
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Save sampled tiles CSV
    if len(sampled_tiles_df) > 0:
        csv_file = output_path / 'sampled_tiles.csv'
        sampled_tiles_df.to_csv(csv_file, index=False)
    
    print(f"\nResults saved:")
    print(f"  • {metadata_file}")
    if len(sampled_tiles_df) > 0:
        print(f"  • {csv_file}")

def main():
    parser = argparse.ArgumentParser(description="Extract Top SHAP Clusters - Script 12")
    
    parser.add_argument('--slide-names', required=True,
                       help='Comma-separated list of slide names to process')
    parser.add_argument('--spatial-scores', required=True,
                       help='Path to spatial scores CSV from script 09')
    parser.add_argument('--tiles-base-dir', required=True,
                       help='Base directory containing tile images')
    parser.add_argument('--output-dir', default='illustration_samples',
                       help='Output directory (default: illustration_samples)')
    parser.add_argument('--n-tiles-per-cluster', type=int, default=100,
                       help='Number of tiles per cluster (default: 100)')
    parser.add_argument('--n-top-clusters', type=int, default=10,
                       help='Number of top clusters to extract (default: 10)')
    parser.add_argument('--min-spatial-distance', type=int, default=300,
                       help='Minimum distance between tiles (default: 300)')
    
    args = parser.parse_args()
    
    # Parse slide names
    slide_names = [s.strip() for s in args.slide_names.split(',')]
    
    print("Extract Top SHAP Clusters - Script 12")
    print(f"Slides to process: {len(slide_names)}")
    for slide_name in slide_names:
        print(f"  - {slide_name}")
    print(f"Tiles per cluster: {args.n_tiles_per_cluster}")
    print(f"Top clusters: {args.n_top_clusters}")
    print(f"Min spatial distance: {args.min_spatial_distance}")
    
    # Check tiles base directory
    if not Path(args.tiles_base_dir).exists():
        sys.exit(f"Error: Tiles directory not found: {args.tiles_base_dir}")
    
    # Load spatial scores once
    start_time = time.time()
    df_all = load_scores(args.spatial_scores)
    
    # Process each slide
    total_tiles_sampled = 0
    total_tiles_copied = 0
    
    for slide_identifier in slide_names:
        print(f"\n{'='*60}")
        print(f"Processing slide: {slide_identifier}")
        print(f"{'='*60}")
        
        # Filter for this slide
        result = filter_for_slide(df_all, slide_identifier)
        if result is None:
            continue
        
        df_slide, actual_slide_name = result
        
        # Identify top clusters
        top_positive, top_negative = identify_top_clusters(df_slide, args.n_top_clusters)
        
        # Identify largest clusters
        largest_clusters = identify_largest_clusters(df_slide, n_largest=3)
        
        # Process and copy tiles
        results, sampled_tiles_df = process_slide(
            df_slide, top_positive, top_negative, largest_clusters,
            args.tiles_base_dir, args.output_dir, actual_slide_name,
            args.n_tiles_per_cluster, args.min_spatial_distance
        )
        
        # Save results
        save_results(results, sampled_tiles_df, args.output_dir, actual_slide_name, args)
        
        total_tiles_sampled += len(sampled_tiles_df)
        total_tiles_copied += results['copy_stats']['successful']
    
    total_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print(f"ALL SLIDES COMPLETED")
    print(f"{'='*60}")
    print(f"Total time: {total_time:.1f} seconds")
    print(f"Slides processed: {len(slide_names)}")
    print(f"Total tiles sampled: {total_tiles_sampled:,}")
    print(f"Total tiles copied: {total_tiles_copied:,}")
    print(f"Output directory: {args.output_dir}/")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

