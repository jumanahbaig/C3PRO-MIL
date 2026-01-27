"""
SHAP Cluster Extraction Module

Extract tiles from the most important clusters (highest/lowest SHAP scores)
for slide illustration using diversified spatial sampling.

Classes:
    ShapClusterExtractor: Main class for extracting top SHAP clusters
    
Functions:
    extract_shap_clusters: One-liner convenience function
"""

import numpy as np
import pandas as pd
import sys
import os
import shutil
from pathlib import Path
from tqdm import tqdm
from scipy.spatial.distance import cdist
from typing import Optional, Dict, List, Tuple


class ShapClusterExtractor:
    """
    Extract tiles from top SHAP-ranked clusters for slide illustration.
    
    Identifies clusters with highest/lowest SHAP contributions and samples
    diverse tiles using spatial constraints.
    
    Args:
        n_tiles_per_cluster: Number of tiles to sample per cluster (default: 100)
        n_top_clusters: Number of top/bottom clusters to extract (default: 10)
        n_largest_clusters: Number of largest clusters to include (default: 3)
        min_spatial_distance: Minimum distance between sampled tiles (default: 300)
        verbose: Enable verbose output (default: True)
    
    Example:
        >>> extractor = ShapClusterExtractor(n_tiles_per_cluster=100)
        >>> results = extractor.extract_for_slides(
        ...     slide_names=['SLIDE_001'],
        ...     spatial_scores='spatial_analysis/tile_scores.csv',
        ...     tiles_base_dir='output'
        ... )
    """
    
    def __init__(
        self,
        n_tiles_per_cluster: int = 100,
        n_top_clusters: int = 10,
        n_largest_clusters: int = 3,
        min_spatial_distance: int = 300,
        verbose: bool = True
    ):
        self.n_tiles_per_cluster = n_tiles_per_cluster
        self.n_top_clusters = n_top_clusters
        self.n_largest_clusters = n_largest_clusters
        self.min_spatial_distance = min_spatial_distance
        self.verbose = verbose
    
    def load_scores(self, spatial_scores_path: str) -> pd.DataFrame:
        """Load spatial scores CSV"""
        if not Path(spatial_scores_path).exists():
            raise FileNotFoundError(f"File not found: {spatial_scores_path}")
        
        if self.verbose:
            print(f"📂 Loading spatial scores from: {spatial_scores_path}")
        
        df = pd.read_csv(spatial_scores_path)
        
        # Check required columns
        required_cols = ['slide_name', 'tile_filename', 'global_cluster_id', 
                        'spatial_score', 'centroid_x', 'centroid_y']
        
        if missing := [col for col in required_cols if col not in df.columns]:
            raise ValueError(f"Missing columns: {missing}")
        
        if self.verbose:
            print(f"   ✅ Loaded {len(df):,} tiles from {df['slide_name'].nunique()} slides")
        
        return df
    
    def filter_for_slide(
        self,
        df: pd.DataFrame,
        slide_identifier: str
    ) -> Tuple[Optional[pd.DataFrame], str]:
        """Filter data for a specific slide using flexible matching"""
        # Try exact match first
        df_slide = df[df['slide_name'] == slide_identifier].copy()
        
        # If no exact match, try partial match (contains)
        if len(df_slide) == 0:
            df_slide = df[df['slide_name'].str.contains(slide_identifier, case=False, na=False)].copy()
        
        if len(df_slide) == 0:
            if self.verbose:
                print(f"⚠️  No tiles found for slide identifier: {slide_identifier}")
            return None, slide_identifier
        
        # Get actual slide name(s) found
        actual_slides = df_slide['slide_name'].unique()
        if len(actual_slides) > 1:
            if self.verbose:
                print(f"\n⚠️  Identifier '{slide_identifier}' matched multiple slides:")
                for slide in actual_slides:
                    print(f"  - {slide}")
                print("Processing all matches together")
        
        actual_slide = actual_slides[0] if len(actual_slides) == 1 else slide_identifier
        
        if self.verbose:
            print(f"\n🎯 Slide '{slide_identifier}' → {len(df_slide):,} tiles")
        
        return df_slide, actual_slide
    
    def identify_top_clusters(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.Series, pd.Series]:
        """Identify top positive and negative SHAP clusters"""
        # Group by cluster and get unique SHAP value
        cluster_shap = df.groupby('global_cluster_id')['spatial_score'].first().sort_values()
        
        if self.verbose:
            print(f"\n📊 Cluster SHAP scores (total {len(cluster_shap)} clusters):")
            print(f"   Range: [{cluster_shap.min():.4f}, {cluster_shap.max():.4f}]")
        
        # Top negative (lowest SHAP)
        top_negative = cluster_shap.head(self.n_top_clusters)
        if self.verbose:
            print(f"\n🔵 Top {self.n_top_clusters} NEGATIVE SHAP clusters:")
            for cluster_id, shap_val in top_negative.items():
                n_tiles = len(df[df['global_cluster_id'] == cluster_id])
                print(f"   Cluster {cluster_id}: SHAP={shap_val:.4f} ({n_tiles:,} tiles)")
        
        # Top positive (highest SHAP)
        top_positive = cluster_shap.tail(self.n_top_clusters)
        if self.verbose:
            print(f"\n🔴 Top {self.n_top_clusters} POSITIVE SHAP clusters:")
            for cluster_id, shap_val in top_positive.items():
                n_tiles = len(df[df['global_cluster_id'] == cluster_id])
                print(f"   Cluster {cluster_id}: SHAP={shap_val:.4f} ({n_tiles:,} tiles)")
        
        return top_positive, top_negative
    
    def identify_largest_clusters(self, df: pd.DataFrame) -> pd.Series:
        """Identify the largest clusters by tile count"""
        cluster_sizes = df.groupby('global_cluster_id').size().sort_values(ascending=False)
        
        largest_clusters = cluster_sizes.head(self.n_largest_clusters)
        
        if self.verbose:
            print(f"\n📈 Top {self.n_largest_clusters} LARGEST clusters:")
            for cluster_id, n_tiles in largest_clusters.items():
                shap_val = df[df['global_cluster_id'] == cluster_id]['spatial_score'].iloc[0]
                print(f"   Cluster {cluster_id}: {n_tiles:,} tiles (SHAP={shap_val:.4f})")
        
        return largest_clusters
    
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
        pbar = tqdm(total=n_samples, desc="  Sampling", initial=1, leave=False,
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
    
    def sample_cluster_tiles(
        self,
        df: pd.DataFrame,
        cluster_id: int,
        shap_value: float
    ) -> pd.DataFrame:
        """Sample tiles from a specific cluster"""
        cluster_data = df[df['global_cluster_id'] == cluster_id].copy()
        
        if len(cluster_data) == 0:
            return pd.DataFrame()
        
        sampled = self.strict_spatial_sampling(cluster_data, self.n_tiles_per_cluster)
        
        # Add metadata
        sampled['cluster_shap_value'] = shap_value
        
        return sampled
    
    def copy_tiles_to_output(
        self,
        sampled_tiles: pd.DataFrame,
        tiles_base_dir: str,
        output_dir: str,
        slide_name: str,
        cluster_type: str,
        cluster_id: int
    ):
        """Copy sampled tiles to output directory"""
        output_path = Path(output_dir) / slide_name / cluster_type / f"cluster_{cluster_id}"
        output_path.mkdir(parents=True, exist_ok=True)
        
        for _, row in sampled_tiles.iterrows():
            src = Path(tiles_base_dir) / row['slide_name'] / row['tile_filename']
            dst = output_path / row['tile_filename']
            
            if src.exists():
                shutil.copy2(src, dst)
    
    def extract_for_slide(
        self,
        df_slide: pd.DataFrame,
        slide_name: str,
        tiles_base_dir: Optional[str] = None,
        output_dir: Optional[str] = None
    ) -> Dict:
        """Extract top SHAP clusters for a single slide"""
        # Identify clusters
        top_positive, top_negative = self.identify_top_clusters(df_slide)
        largest_clusters = self.identify_largest_clusters(df_slide)
        
        # Sample tiles
        if self.verbose:
            print(f"\n🔬 Sampling tiles...")
        
        sampled_tiles = []
        cluster_info = []
        
        # Process positive clusters
        for cluster_id, shap_val in top_positive.items():
            sampled = self.sample_cluster_tiles(df_slide, cluster_id, shap_val)
            if len(sampled) > 0:
                sampled['cluster_type'] = 'positive'
                sampled_tiles.append(sampled)
                cluster_info.append({
                    'cluster_id': cluster_id,
                    'cluster_type': 'positive',
                    'shap_value': shap_val,
                    'n_tiles_sampled': len(sampled)
                })
                
                if tiles_base_dir and output_dir:
                    self.copy_tiles_to_output(
                        sampled, tiles_base_dir, output_dir, slide_name, 'positive', cluster_id
                    )
        
        # Process negative clusters
        for cluster_id, shap_val in top_negative.items():
            sampled = self.sample_cluster_tiles(df_slide, cluster_id, shap_val)
            if len(sampled) > 0:
                sampled['cluster_type'] = 'negative'
                sampled_tiles.append(sampled)
                cluster_info.append({
                    'cluster_id': cluster_id,
                    'cluster_type': 'negative',
                    'shap_value': shap_val,
                    'n_tiles_sampled': len(sampled)
                })
                
                if tiles_base_dir and output_dir:
                    self.copy_tiles_to_output(
                        sampled, tiles_base_dir, output_dir, slide_name, 'negative', cluster_id
                    )
        
        # Process largest clusters
        for cluster_id, _ in largest_clusters.items():
            shap_val = df_slide[df_slide['global_cluster_id'] == cluster_id]['spatial_score'].iloc[0]
            sampled = self.sample_cluster_tiles(df_slide, cluster_id, shap_val)
            if len(sampled) > 0:
                sampled['cluster_type'] = 'largest'
                sampled_tiles.append(sampled)
                cluster_info.append({
                    'cluster_id': cluster_id,
                    'cluster_type': 'largest',
                    'shap_value': shap_val,
                    'n_tiles_sampled': len(sampled)
                })
                
                if tiles_base_dir and output_dir:
                    self.copy_tiles_to_output(
                        sampled, tiles_base_dir, output_dir, slide_name, 'largest', cluster_id
                    )
        
        sampled_tiles_df = pd.concat(sampled_tiles, ignore_index=True) if sampled_tiles else pd.DataFrame()
        
        return {
            'slide_name': slide_name,
            'n_tiles_sampled': len(sampled_tiles_df),
            'cluster_info': cluster_info,
            'sampled_tiles': sampled_tiles_df
        }
    
    def extract_for_slides(
        self,
        slide_names: List[str],
        spatial_scores: str,
        tiles_base_dir: Optional[str] = None,
        output_dir: Optional[str] = None
    ) -> Dict:
        """
        Extract top SHAP clusters for multiple slides.
        
        Args:
            slide_names: List of slide names to process
            spatial_scores: Path to spatial scores CSV
            tiles_base_dir: Base directory containing tile images (for copying)
            output_dir: Output directory for extracted tiles
        
        Returns:
            Dictionary with extraction results for all slides
        """
        # Load scores
        df = self.load_scores(spatial_scores)
        
        results = {}
        
        for slide_name in slide_names:
            if self.verbose:
                print(f"\n{'='*60}")
                print(f"Processing slide: {slide_name}")
                print(f"{'='*60}")
            
            df_slide, actual_slide = self.filter_for_slide(df, slide_name)
            
            if df_slide is None:
                continue
            
            result = self.extract_for_slide(
                df_slide=df_slide,
                slide_name=actual_slide,
                tiles_base_dir=tiles_base_dir,
                output_dir=output_dir
            )
            
            results[actual_slide] = result
        
        # Save summary
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save per-slide summaries
            for slide_name, result in results.items():
                slide_output = output_path / slide_name
                slide_output.mkdir(exist_ok=True)
                
                if len(result['sampled_tiles']) > 0:
                    result['sampled_tiles'].to_csv(
                        slide_output / 'sampled_tiles.csv', index=False
                    )
        
        if self.verbose:
            print(f"\n✅ Extraction complete!")
            print(f"   Slides processed: {len(results)}")
            print(f"   Total tiles extracted: {sum(r['n_tiles_sampled'] for r in results.values()):,}")
            if output_dir:
                print(f"   Results saved to: {output_dir}")
        
        return results


# Convenience function
def extract_shap_clusters(
    slide_names: List[str],
    spatial_scores: str,
    n_tiles_per_cluster: int = 100,
    n_top_clusters: int = 10,
    **kwargs
) -> Dict:
    """
    Convenience function for extracting top SHAP clusters.
    
    Args:
        slide_names: List of slide names to process
        spatial_scores: Path to spatial scores CSV
        n_tiles_per_cluster: Number of tiles to sample per cluster
        n_top_clusters: Number of top/bottom clusters to extract
        **kwargs: Additional arguments passed to ShapClusterExtractor.extract_for_slides()
    
    Returns:
        Dictionary with extraction results
    
    Example:
        >>> results = extract_shap_clusters(
        ...     slide_names=['SLIDE_001', 'SLIDE_002'],
        ...     spatial_scores='spatial_analysis/tile_scores.csv',
        ...     n_tiles_per_cluster=100,
        ...     tiles_base_dir='output'
        ... )
    """
    extractor = ShapClusterExtractor(
        n_tiles_per_cluster=n_tiles_per_cluster,
        n_top_clusters=n_top_clusters
    )
    
    return extractor.extract_for_slides(
        slide_names=slide_names,
        spatial_scores=spatial_scores,
        **kwargs
    )
