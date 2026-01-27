"""
Spatial Scoring Module

Generate tile-level scores for spatial interpretation analysis.
Takes slide-level XGBoost model and clustering results to generate a score 
(e.g., SHAP value) for every tile.

The key insight is that each tile's "importance" is determined by:
1. Which cluster the tile belongs to
2. How much that cluster contributes to the diagnosis prediction for that specific slide

Classes:
    SpatialScoring: Main class for generating tile-level spatial scores
    
Functions:
    generate_spatial_scores: One-liner convenience function
"""

import pandas as pd
import numpy as np
import sys
import re
import os
from pathlib import Path
from tqdm import tqdm
from typing import Optional, Dict, List, Tuple

# SHAP and model loading
try:
    import shap
    import joblib
    ANALYSIS_AVAILABLE = True
except ImportError:
    ANALYSIS_AVAILABLE = False


class SpatialScoring:
    """
    Generate tile-level spatial scores from clustering results and trained model.
    
    For each tile, computes a spatial score based on:
    - The cluster assignment of the tile
    - The SHAP contribution of that cluster to the slide's diagnosis prediction
    
    Args:
        verbose: Enable verbose output (default: True)
    
    Example:
        >>> scorer = SpatialScoring()
        >>> results = scorer.generate_scores(
        ...     clustering_file='global_clustering_results/final_clusters.csv',
        ...     model_file='diagnosis_stats_results/slide_level_model.joblib',
        ...     output_file='spatial_analysis/tile_scores.csv'
        ... )
    """
    
    def __init__(self, verbose: bool = True):
        if not ANALYSIS_AVAILABLE:
            raise ImportError("shap and joblib are required for spatial scoring")
        
        self.verbose = verbose
    
    def extract_coordinates_from_filename(self, filename: str) -> Dict[str, int]:
        """
        Extract centroid coordinates from tile filename.
        
        Format: cell_{centroidX}_{centroidY}_{counter}.jpg
        Example: cell_10000_22120_025127.jpg -> X=10000, Y=22120, counter=25127
        
        Args:
            filename: Tile filename
        
        Returns:
            Dictionary with centroid_x, centroid_y, tile_counter
        """
        basename = os.path.basename(str(filename))
        pattern = r'cell_(\d+)_(\d+)_(\d+)\.jpg'
        match = re.match(pattern, basename)
        
        if match:
            return {
                'centroid_x': int(match.group(1)),
                'centroid_y': int(match.group(2)),
                'tile_counter': int(match.group(3))
            }
        else:
            if self.verbose:
                print(f"⚠️  Could not extract coordinates from filename: {filename}")
            return {
                'centroid_x': np.nan,
                'centroid_y': np.nan,
                'tile_counter': np.nan
            }
    
    def load_data_and_model(
        self,
        clustering_file: str,
        model_file: str
    ) -> Tuple[pd.DataFrame, any]:
        """
        Load clustering data and the trained XGBoost model.
        
        Args:
            clustering_file: Path to clustering results CSV
            model_file: Path to trained model file (joblib)
        
        Returns:
            Tuple of (DataFrame with clustering + coordinates, model)
        """
        if self.verbose:
            print("📂 Loading clustering results...")
        
        df = pd.read_csv(clustering_file)
        
        # Extract coordinates from filenames
        if self.verbose:
            print("📍 Extracting coordinates from tile filenames...")
        
        coords_data = []
        for filename in tqdm(df['tile_filename'], desc="Processing filenames", disable=not self.verbose):
            coords = self.extract_coordinates_from_filename(filename)
            coords_data.append(coords)
        
        coords_df = pd.DataFrame(coords_data)
        df = pd.concat([df, coords_df], axis=1)
        
        if self.verbose:
            print(f"   ✅ Loaded {len(df):,} tiles from {df['slide_name'].nunique()} slides")
        
        # Load the trained model
        if self.verbose:
            print("🧠 Loading trained model...")
        
        try:
            model_data = joblib.load(model_file)
            if isinstance(model_data, dict):
                model = model_data['model']
                if self.verbose:
                    print("   ✅ Loaded model from dictionary format")
            else:
                model = model_data
                if self.verbose:
                    print("   ✅ Loaded model directly")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            sys.exit(1)
        
        return df, model
    
    def aggregate_for_slides(
        self,
        df: pd.DataFrame,
        target_slides: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Aggregate tile data to slide-level proportions.
        
        Args:
            df: DataFrame with clustering results
            target_slides: List of slide names to process (None = all slides)
        
        Returns:
            Tuple of (filtered DataFrame, slide-level proportions)
        """
        if self.verbose:
            print("📊 Aggregating data to slide level...")
        
        # Filter to target slides if specified
        if target_slides:
            df_filtered = df[df['slide_name'].isin(target_slides)].copy()
            if self.verbose:
                print(f"   🔍 Filtering to {len(target_slides)} specified slides")
                print(f"   ✅ Found {len(df_filtered):,} tiles from {df_filtered['slide_name'].nunique()} slides")
        else:
            df_filtered = df.copy()
        
        if len(df_filtered) == 0:
            print("❌ Error: No tiles found for the specified slides")
            sys.exit(1)
        
        # Create slide-level cluster proportions
        # Check which cluster column exists in the data
        cluster_col = None
        if 'global_cluster_id' in df_filtered.columns:
            cluster_col = 'global_cluster_id'
        elif 'projected_global_cluster_id' in df_filtered.columns:
            cluster_col = 'projected_global_cluster_id'
        else:
            print("❌ Error: Neither 'global_cluster_id' nor 'projected_global_cluster_id' column found")
            print(f"Available columns: {list(df_filtered.columns)}")
            sys.exit(1)
        
        if self.verbose:
            print(f"   📌 Using cluster column: {cluster_col}")
        
        # Store cluster column for later use
        self.cluster_col = cluster_col
        
        slide_cluster_counts = df_filtered.groupby(['slide_name', cluster_col]).size().unstack(fill_value=0)
        slide_proportions = slide_cluster_counts.div(slide_cluster_counts.sum(axis=1), axis=0)
        
        # Ensure column names match model's expected feature names
        slide_proportions.columns = [f"Cluster_{int(col)}" for col in slide_proportions.columns]
        
        if self.verbose:
            print(f"   ✅ Created slide-level features: {slide_proportions.shape[0]} slides, {slide_proportions.shape[1]} features")
        
        return df_filtered, slide_proportions
    
    def generate_tile_scores(
        self,
        df_filtered: pd.DataFrame,
        slide_proportions: pd.DataFrame,
        model: any
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate SHAP scores for every tile.
        
        Args:
            df_filtered: Filtered DataFrame with tile data
            slide_proportions: Slide-level cluster proportions
            model: Trained XGBoost model
        
        Returns:
            Tuple of (results DataFrame, SHAP values DataFrame)
        """
        if self.verbose:
            print("🔬 Initializing SHAP explainer...")
        
        try:
            explainer = shap.TreeExplainer(model)
        except Exception as e:
            print(f"❌ Error initializing SHAP explainer: {e}")
            sys.exit(1)
        
        # Align model features with data
        model_features = model.get_booster().feature_names
        missing_cols = set(model_features) - set(slide_proportions.columns)
        for col in missing_cols:
            slide_proportions[col] = 0.0
        slide_proportions = slide_proportions[model_features]
        
        if self.verbose:
            print("📈 Computing SHAP values for all slides...")
        
        # Compute SHAP values
        shap_values = explainer.shap_values(slide_proportions)
        
        # Handle multi-output SHAP values (binary classification)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Cancer class
        
        # Create SHAP DataFrame
        shap_df = pd.DataFrame(
            shap_values,
            index=slide_proportions.index,
            columns=slide_proportions.columns
        )
        
        if self.verbose:
            print("🎯 Assigning scores to individual tiles...")
        
        # For each tile, assign the SHAP value of its cluster for its slide
        tile_scores = []
        
        for idx, row in tqdm(df_filtered.iterrows(), total=len(df_filtered), desc="Processing tiles", disable=not self.verbose):
            slide_name = row['slide_name']
            cluster_id = row[self.cluster_col]
            cluster_feature_name = f"Cluster_{int(cluster_id)}"
            
            # Get SHAP value for this cluster on this slide
            if slide_name in shap_df.index and cluster_feature_name in shap_df.columns:
                shap_score = shap_df.loc[slide_name, cluster_feature_name]
            else:
                shap_score = 0.0
            
            tile_scores.append(shap_score)
        
        df_filtered['spatial_score'] = tile_scores
        
        if self.verbose:
            print(f"   ✅ Assigned scores to {len(df_filtered):,} tiles")
            print(f"   📊 Score range: [{df_filtered['spatial_score'].min():.4f}, {df_filtered['spatial_score'].max():.4f}]")
        
        return df_filtered, shap_df
    
    def save_results(
        self,
        results_df: pd.DataFrame,
        shap_df: pd.DataFrame,
        output_file: str
    ):
        """
        Save results to CSV file.
        
        Args:
            results_df: DataFrame with tile-level scores
            shap_df: DataFrame with slide-level SHAP values
            output_file: Output file path
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save tile-level scores
        results_df.to_csv(output_file, index=False)
        
        if self.verbose:
            print(f"💾 Tile scores saved to: {output_file}")
        
        # Save slide-level SHAP values
        shap_output = output_path.parent / f"{output_path.stem}_slide_shap.csv"
        shap_df.to_csv(shap_output)
        
        if self.verbose:
            print(f"💾 Slide-level SHAP values saved to: {shap_output}")
    
    def generate_scores(
        self,
        clustering_file: str,
        model_file: str,
        output_file: str,
        slides_subset: Optional[List[str]] = None
    ) -> Dict:
        """
        Run complete spatial scoring pipeline.
        
        Args:
            clustering_file: Path to clustering results CSV
            model_file: Path to trained model file
            output_file: Output file path for tile scores
            slides_subset: List of slide names to process (None = all)
        
        Returns:
            Dictionary with results DataFrame and SHAP values
        """
        # Load data and model
        df, model = self.load_data_and_model(clustering_file, model_file)
        
        # Aggregate to slide level
        df_filtered, slide_proportions = self.aggregate_for_slides(df, slides_subset)
        
        # Generate tile scores
        results_df, shap_df = self.generate_tile_scores(df_filtered, slide_proportions, model)
        
        # Save results
        self.save_results(results_df, shap_df, output_file)
        
        if self.verbose:
            print("\n✅ Spatial scoring complete!")
        
        return {
            'results_df': results_df,
            'shap_df': shap_df,
            'model': model
        }


# Convenience function
def generate_spatial_scores(
    clustering_file: str,
    model_file: str,
    output_file: str,
    slides_subset: Optional[List[str]] = None,
    verbose: bool = True
) -> Dict:
    """
    Convenience function for generating spatial scores.
    
    Args:
        clustering_file: Path to clustering results CSV
        model_file: Path to trained model file
        output_file: Output file path for tile scores
        slides_subset: List of slide names to process (None = all)
        verbose: Enable verbose output
    
    Returns:
        Dictionary with results DataFrame and SHAP values
    
    Example:
        >>> results = generate_spatial_scores(
        ...     clustering_file='global_clustering_results/final_clusters.csv',
        ...     model_file='diagnosis_stats_results/slide_level_model.joblib',
        ...     output_file='spatial_analysis/tile_scores.csv'
        ... )
    """
    scorer = SpatialScoring(verbose=verbose)
    
    return scorer.generate_scores(
        clustering_file=clustering_file,
        model_file=model_file,
        output_file=output_file,
        slides_subset=slides_subset
    )
