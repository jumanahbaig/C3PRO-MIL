"""
Cluster Sampling Module

Diversified spatial sampling of tiles from clusters to ensure:
1. Diversity across different slides
2. Minimum spatial distance between sampled tiles
3. Balanced representation per cluster

Classes:
    ClusterSampler: Main class for diversified cluster sampling
    
Functions:
    sample_clusters: One-liner convenience function
"""

import numpy as np
import pandas as pd
import sys
import os
import re
import shutil
from pathlib import Path
from tqdm import tqdm
from scipy.spatial.distance import cdist
from typing import Optional, Dict, List, Tuple

class ClusterSampler:
    """
    Perform diversified spatial sampling of tiles from clusters.
    
    Uses Farthest Point Sampling to ensure spatial diversity within clusters
    while maintaining slide-level stratification.
    
    Args:
        min_spatial_distance: Minimum distance between sampled tiles in pixels (default: 200)
        max_tiles_per_slide: Maximum tiles from any single slide (default: None for no limit)
        verbose: Enable verbose output (default: True)
    
    Example:
        >>> sampler = ClusterSampler(min_spatial_distance=200)
        >>> results = sampler.sample_clusters(
        ...     projected_tiles='tile_projection_results/projected_tiles.csv',
        ...     output_dir='cluster_samples',
        ...     samples_per_cluster=1000
        ... )
    """
    
    def __init__(
        self,
        min_spatial_distance: int = 200,
        max_tiles_per_slide: Optional[int] = None,
        verbose: bool = True
    ):
        self.min_spatial_distance = min_spatial_distance
        self.max_tiles_per_slide = max_tiles_per_slide
        self.verbose = verbose
    
    def extract_coordinates_from_filename(self, filename: str) -> Tuple[int, int]:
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
    
    def load_projected_tiles(self, projected_tiles_path: str) -> pd.DataFrame:
        """Load and validate projected tiles CSV"""
        if not Path(projected_tiles_path).exists():
            raise FileNotFoundError(f"File not found: {projected_tiles_path}")
        
        df = pd.read_csv(projected_tiles_path)
        required_cols = ['tile_filename', 'slide_name', 'projected_global_cluster_id']
        
        if missing := [col for col in required_cols if col not in df.columns]:
            raise ValueError(f"Missing columns: {missing}")
        
        # Filter valid clusters
        df = df[df['projected_global_cluster_id'] != -1].copy()
        
        if self.verbose:
            print(f"✅ Loaded {len(df):,} valid tiles")
        
        return df
    
    def extract_spatial_coordinates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract coordinates from filenames and add to dataframe"""
        if self.verbose:
            print("📍 Extracting coordinates...")
        
        coords = [self.extract_coordinates_from_filename(fn) 
                  for fn in tqdm(df['tile_filename'], desc="Processing", disable=not self.verbose)]
        df['centroid_x'], df['centroid_y'] = zip(*coords)
        df = df.dropna(subset=['centroid_x', 'centroid_y']).copy()
        
        if self.verbose:
            print(f"   ✅ Extracted coordinates for {len(df):,} tiles")
        
        return df
    
    def strict_spatial_sampling(
        self,
        cluster_data: pd.DataFrame,
        n_samples: int
    ) -> pd.DataFrame:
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
        pbar = tqdm(total=n_samples, desc="  Spatial sampling", initial=1, leave=False, 
                   disable=not self.verbose)
        
        while len(selected_indices) < n_samples and len(available_indices) > 0:
            selected_coords = all_coords[selected_indices]
            available_coords = all_coords[available_indices]
            
            # Calculate distances
            dist_matrix = cdist(available_coords, selected_coords, 'euclidean')
            min_dist_to_selected = dist_matrix.min(axis=1)
            
            # Filter valid points
            valid_mask = min_dist_to_selected >= self.min_spatial_distance
            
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
    
    def diversified_sampling_per_cluster(
        self,
        df: pd.DataFrame,
        cluster_id: int,
        n_samples: int
    ) -> pd.DataFrame:
        """Apply diversified sampling with slide stratification and spatial constraints"""
        cluster_data = df[df['projected_global_cluster_id'] == cluster_id].copy()
        
        if len(cluster_data) == 0:
            return pd.DataFrame()
        
        if len(cluster_data) <= n_samples:
            return cluster_data
        
        # Slide stratification
        slides = cluster_data['slide_name'].unique()
        tiles_per_slide = n_samples // len(slides)
        remainder = n_samples % len(slides)
        
        sampled_tiles = []
        
        for i, slide in enumerate(slides):
            slide_data = cluster_data[cluster_data['slide_name'] == slide]
            
            # Allocate samples
            n_slide_samples = tiles_per_slide + (1 if i < remainder else 0)
            
            # Apply max tiles per slide constraint
            if self.max_tiles_per_slide:
                n_slide_samples = min(n_slide_samples, self.max_tiles_per_slide)
            
            n_slide_samples = min(n_slide_samples, len(slide_data))
            
            # Spatial sampling
            if n_slide_samples > 0:
                slide_sampled = self.strict_spatial_sampling(slide_data, n_slide_samples)
                sampled_tiles.append(slide_sampled)
        
        if not sampled_tiles:
            return pd.DataFrame()
        
        result = pd.concat(sampled_tiles, ignore_index=True)
        return result
    
    def copy_tiles_to_cluster_dirs(
        self,
        sampled_tiles_df: pd.DataFrame,
        tiles_base_dir: str,
        output_dir: str
    ):
        """Copy sampled tiles to cluster-specific directories"""
        if self.verbose:
            print("📁 Copying tiles to cluster directories...")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        clusters = sampled_tiles_df['projected_global_cluster_id'].unique()
        
        for cluster_id in tqdm(clusters, desc="Copying tiles", disable=not self.verbose):
            cluster_tiles = sampled_tiles_df[
                sampled_tiles_df['projected_global_cluster_id'] == cluster_id
            ]
            
            cluster_dir = output_path / f"cluster_{cluster_id}"
            cluster_dir.mkdir(exist_ok=True)
            
            for _, row in cluster_tiles.iterrows():
                # Construct source path
                src = Path(tiles_base_dir) / row['slide_name'] / row['tile_filename']
                dst = cluster_dir / row['tile_filename']
                
                if src.exists():
                    shutil.copy2(src, dst)
        
        if self.verbose:
            print(f"   ✅ Copied tiles to: {output_dir}")
    
    def sample_clusters(
        self,
        projected_tiles: str,
        output_dir: str,
        samples_per_cluster: int = 1000,
        tiles_base_dir: Optional[str] = None,
        min_cluster_size: Optional[int] = None,
        max_clusters: Optional[int] = None,
        copy_tiles: bool = True
    ) -> Dict:
        """
        Run complete cluster sampling pipeline.
        
        Args:
            projected_tiles: Path to projected tiles CSV
            output_dir: Output directory for sampled tiles
            samples_per_cluster: Number of tiles to sample per cluster
            tiles_base_dir: Base directory containing tile images (for copying)
            min_cluster_size: Minimum cluster size to include
            max_clusters: Maximum number of clusters to process (for testing)
            copy_tiles: Whether to copy tile files (requires tiles_base_dir)
        
        Returns:
            Dictionary with sampling results and metadata
        """
        if self.verbose:
            print(f"\n🔬 Diversified Cluster Sampling")
            print(f"   Samples per cluster: {samples_per_cluster}")
            print(f"   Min spatial distance: {self.min_spatial_distance} px")
        
        # Load data
        df = self.load_projected_tiles(projected_tiles)
        df = self.extract_spatial_coordinates(df)
        
        # Filter by cluster size
        if min_cluster_size:
            cluster_sizes = df['projected_global_cluster_id'].value_counts()
            valid_clusters = cluster_sizes[cluster_sizes >= min_cluster_size].index
            df = df[df['projected_global_cluster_id'].isin(valid_clusters)].copy()
            
            if self.verbose:
                print(f"   Filtered to {len(valid_clusters)} clusters (>= {min_cluster_size} tiles)")
        
        # Get clusters to process
        clusters = sorted(df['projected_global_cluster_id'].unique())
        
        if max_clusters:
            clusters = clusters[:max_clusters]
            if self.verbose:
                print(f"   Test mode: Processing {len(clusters)} clusters")
        
        # Sample each cluster
        if self.verbose:
            print(f"\n📊 Sampling {len(clusters)} clusters...")
        
        sampled_tiles = []
        
        for cluster_id in tqdm(clusters, desc="Sampling clusters", disable=not self.verbose):
            cluster_sampled = self.diversified_sampling_per_cluster(
                df, cluster_id, samples_per_cluster
            )
            
            if len(cluster_sampled) > 0:
                sampled_tiles.append(cluster_sampled)
        
        sampled_tiles_df = pd.concat(sampled_tiles, ignore_index=True) if sampled_tiles else pd.DataFrame()
        
        # Save results
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        sampled_tiles_df.to_csv(output_path / 'sampled_tiles.csv', index=False)
        
        # Copy tiles if requested
        if copy_tiles and tiles_base_dir:
            self.copy_tiles_to_cluster_dirs(sampled_tiles_df, tiles_base_dir, output_dir)
        
        # Summary
        results = {
            'n_clusters': len(clusters),
            'n_tiles_sampled': len(sampled_tiles_df),
            'samples_per_cluster': samples_per_cluster,
            'min_spatial_distance': self.min_spatial_distance,
            'output_dir': output_dir
        }
        
        if self.verbose:
            print(f"\n✅ Sampling complete!")
            print(f"   Clusters processed: {results['n_clusters']}")
            print(f"   Total tiles sampled: {results['n_tiles_sampled']:,}")
            print(f"   Results saved to: {output_dir}")
        
        return results


# Convenience function
def sample_clusters(
    projected_tiles: str,
    output_dir: str,
    samples_per_cluster: int = 1000,
    min_spatial_distance: int = 200,
    **kwargs
) -> Dict:
    """
    Convenience function for cluster sampling.
    
    Args:
        projected_tiles: Path to projected tiles CSV
        output_dir: Output directory for sampled tiles
        samples_per_cluster: Number of tiles to sample per cluster
        min_spatial_distance: Minimum distance between sampled tiles
        **kwargs: Additional arguments passed to ClusterSampler.sample_clusters()
    
    Returns:
        Dictionary with sampling results
    
    Example:
        >>> results = sample_clusters(
        ...     projected_tiles='tile_projection_results/projected_tiles.csv',
        ...     output_dir='cluster_samples',
        ...     samples_per_cluster=1000
        ... )
    """
    sampler = ClusterSampler(min_spatial_distance=min_spatial_distance)
    
    return sampler.sample_clusters(
        projected_tiles=projected_tiles,
        output_dir=output_dir,
        samples_per_cluster=samples_per_cluster,
        **kwargs
    )
