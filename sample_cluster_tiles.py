#!/usr/bin/env python3
"""
Sample Cluster Tiles Script - SIMPLIFIED VERSION
Extract representative tiles from each cluster for visual inspection

Usage:
    python sample_cluster_tiles.py --clustering-results clustering_results.csv --output-dir cluster_samples --n-samples 10
"""

import pandas as pd
import shutil
import os
from pathlib import Path
import argparse
import random

def main():
    parser = argparse.ArgumentParser(description="Sample representative tiles from each cluster")
    parser.add_argument('--clustering-results', required=True, help='Path to clustering results CSV')
    parser.add_argument('--output-dir', default='cluster_tile_samples', help='Output directory for sampled tiles')
    parser.add_argument('--n-samples', type=int, default=10, help='Number of tiles to sample per cluster')
    parser.add_argument('--random-seed', type=int, default=42, help='Random seed for reproducible sampling')
    
    args = parser.parse_args()
    
    print("🎯 CLUSTER TILE SAMPLING (SIMPLIFIED)")
    print("="*50)
    print(f"📂 Input: {args.clustering_results}")
    print(f"📁 Output: {args.output_dir}")
    print(f"🎲 Samples per cluster: {args.n_samples}")
    
    # Set random seed
    random.seed(args.random_seed)
    
    # Load data
    print("\n📊 Loading clustering results...")
    df = pd.read_csv(args.clustering_results)
    print(f"   Total rows: {len(df):,}")
    print(f"   Clusters: {df['cluster'].nunique()}")
    print(f"   Columns: {list(df.columns)}")
    
    # Check if tile_filename column exists
    if 'tile_filename' not in df.columns:
        print("❌ ERROR: 'tile_filename' column not found in CSV!")
        return
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Sample tiles per cluster
    print("\n🎯 Sampling tiles per cluster...")
    
    total_copied = 0
    total_failed = 0
    
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        
        # Sample tiles
        n_to_sample = min(args.n_samples, len(cluster_data))
        sampled = cluster_data.sample(n=n_to_sample, random_state=args.random_seed)
        
        # Create cluster directory
        cluster_dir = output_path / f"cluster_{cluster_id:02d}"
        cluster_dir.mkdir(exist_ok=True)
        
        # Copy tiles
        copied = 0
        for idx, row in sampled.iterrows():
            tile_path = Path(row['tile_filename'])
            
            # Create destination filename
            dest_filename = f"cluster_{cluster_id:02d}_{tile_path.name}"
            dest_path = cluster_dir / dest_filename
            
            # Copy file
            if tile_path.exists():
                try:
                    shutil.copy2(tile_path, dest_path)
                    copied += 1
                except Exception as e:
                    print(f"   ❌ Failed to copy {tile_path.name}: {e}")
                    total_failed += 1
            else:
                print(f"   ❌ File not found: {tile_path}")
                total_failed += 1
        
        total_copied += copied
        print(f"   ✅ Cluster {cluster_id:2d}: {copied:2d}/{n_to_sample:2d} tiles copied")
    
    # Create summary
    summary_data = []
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        cluster_dir = output_path / f"cluster_{cluster_id:02d}"
        actual_files = len(list(cluster_dir.glob("*.jpg"))) if cluster_dir.exists() else 0
        
        summary_data.append({
            'cluster': cluster_id,
            'total_cells': len(cluster_data),
            'sampled': min(args.n_samples, len(cluster_data)),
            'copied': actual_files
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(output_path / 'cluster_summary.csv', index=False)
    
    print(f"\n📊 SUMMARY:")
    print(f"   ✅ Total copied: {total_copied}")
    print(f"   ❌ Total failed: {total_failed}")
    print(f"   📁 Output: {args.output_dir}")
    print(f"   📄 Summary: {args.output_dir}/cluster_summary.csv")
    print("="*50)

if __name__ == "__main__":
    main() 