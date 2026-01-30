#!/usr/bin/env python3
"""
Generate Tile-Level Scores for Spatial Interpretation Analysis

This script takes the slide-level XGBoost model and clustering results
to generate a CSV file containing a score (e.g., SHAP value) for every
tile. This output is designed for spatial heatmap generation.

The key insight is that each tile's "importance" is determined by:
1. Which cluster the tile belongs to
2. How much that cluster contributes to the diagnosis prediction for that specific slide

Usage:
    python 09_generate_spatial_scores.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --model-path diagnosis_stats_results/slide_level_model.joblib \
        --output-file spatial_analysis/tile_scores.csv \
        --slides-subset slide1,slide2,slide3
"""

import pandas as pd
import numpy as np
import sys
import time
import argparse
import re
import os
from pathlib import Path
from tqdm import tqdm

# SHAP and model loading
try:
    import shap
    import joblib
    ANALYSIS_AVAILABLE = True
except ImportError:
    ANALYSIS_AVAILABLE = False
    print("Error: shap and joblib are required")
    print("Install with: pip install shap joblib")
    sys.exit(1)

def extract_coordinates_from_filename(filename):
    """
    Extract centroid coordinates from tile filename
    Format: cell_{centroidX}_{centroidY}_{counter}.jpg
    Example: cell_10000_22120_025127.jpg -> X=10000, Y=22120, counter=25127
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
        print(f"Warning: Could not extract coordinates from filename: {filename}")
        return {
            'centroid_x': np.nan,
            'centroid_y': np.nan,
            'tile_counter': np.nan
        }

def load_data_and_model(clustering_file, model_file):
    """Load clustering data and the trained XGBoost model"""
    print("Loading clustering results...")
    df = pd.read_csv(clustering_file)
    
    # Extract coordinates from filenames
    print("Extracting coordinates from tile filenames...")
    coords_data = []
    for filename in tqdm(df['tile_filename'], desc="Processing filenames"):
        coords = extract_coordinates_from_filename(filename)
        coords_data.append(coords)
    
    coords_df = pd.DataFrame(coords_data)
    df = pd.concat([df, coords_df], axis=1)
    
    print(f"Loaded {len(df):,} tiles from {df['slide_name'].nunique()} slides")
    
    # Load the trained model
    print("Loading trained model...")
    try:
        model_data = joblib.load(model_file)
        if isinstance(model_data, dict):
            model = model_data['model']
            print("Loaded model from dictionary format")
        else:
            model = model_data
            print("Loaded model directly")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    return df, model

def aggregate_for_slides(df, target_slides=None):
    """Aggregate tile data to slide-level proportions"""
    print("Aggregating data to slide level...")
    
    # Filter to target slides if specified
    if target_slides:
        df_filtered = df[df['slide_name'].isin(target_slides)].copy()
        print(f"Filtering to {len(target_slides)} specified slides")
        print(f"Found {len(df_filtered):,} tiles from {df_filtered['slide_name'].nunique()} slides")
    else:
        df_filtered = df.copy()
    
    if len(df_filtered) == 0:
        print("Error: No tiles found for the specified slides")
        sys.exit(1)
    
    # Create slide-level cluster proportions
    # Check which cluster column exists in the data
    cluster_col = None
    if 'global_cluster_id' in df_filtered.columns:
        cluster_col = 'global_cluster_id'
    elif 'projected_global_cluster_id' in df_filtered.columns:
        cluster_col = 'projected_global_cluster_id'
    else:
        print("Error: Neither 'global_cluster_id' nor 'projected_global_cluster_id' column found")
        print(f"Available columns: {list(df_filtered.columns)}")
        sys.exit(1)
    
    print(f"Using cluster column: {cluster_col}")
    slide_cluster_counts = df_filtered.groupby(['slide_name', cluster_col]).size().unstack(fill_value=0)
    slide_proportions = slide_cluster_counts.div(slide_cluster_counts.sum(axis=1), axis=0)
    
    # Ensure column names match model's expected feature names
    slide_proportions.columns = [f"Cluster_{int(col)}" for col in slide_proportions.columns]
    
    print(f"Created slide-level features: {slide_proportions.shape[0]} slides, {slide_proportions.shape[1]} features")
    
    return df_filtered, slide_proportions

def generate_tile_scores(df_filtered, slide_proportions, model):
    """Generate SHAP scores for every tile"""
    print("Initializing SHAP explainer...")
    try:
        explainer = shap.TreeExplainer(model)
    except Exception as e:
        print(f"Error initializing SHAP explainer: {e}")
        sys.exit(1)
    
    # Align model features with data
    model_features = model.get_booster().feature_names
    missing_cols = set(model_features) - set(slide_proportions.columns)
    for col in missing_cols:
        slide_proportions[col] = 0
    slide_proportions = slide_proportions[model_features]
    
    print(f"Aligned features: {len(model_features)} features for {len(slide_proportions)} slides")
    
    print("Calculating SHAP values for all slides...")
    try:
        shap_values = explainer(slide_proportions)
    except Exception as e:
        print(f"Error computing SHAP values: {e}")
        sys.exit(1)
    
    # Create a DataFrame for slide-level SHAP values
    shap_df = pd.DataFrame(
        shap_values.values,
        index=slide_proportions.index,
        columns=slide_proportions.columns
    )
    
    print("Mapping slide-level SHAP values back to individual tiles...")
    
    # Determine which cluster column to use
    cluster_col = None
    if 'global_cluster_id' in df_filtered.columns:
        cluster_col = 'global_cluster_id'
    elif 'projected_global_cluster_id' in df_filtered.columns:
        cluster_col = 'projected_global_cluster_id'
    else:
        print("Error: No cluster column found in filtered data")
        sys.exit(1)
    
    # Prepare the mapping
    # 1. Create feature name mapping for each tile
    df_filtered['feature_name'] = df_filtered[cluster_col].apply(lambda cid: f"Cluster_{int(cid)}")
    
    # 2. Create a mapping dictionary for efficient lookup
    shap_lookup = {}
    for slide_name in shap_df.index:
        for feature_name in shap_df.columns:
            shap_lookup[(slide_name, feature_name)] = shap_df.loc[slide_name, feature_name]
    
    # 3. Apply the mapping to get SHAP values for each tile
    tile_shap_values = []
    for _, row in tqdm(df_filtered.iterrows(), total=len(df_filtered), desc="Mapping SHAP values"):
        slide_name = row['slide_name']
        feature_name = row['feature_name']
        shap_value = shap_lookup.get((slide_name, feature_name), 0.0)
        tile_shap_values.append(shap_value)
    
    # Create the final results DataFrame with flexible cluster column name
    results_data = {
        'slide_name': df_filtered['slide_name'],
        'tile_filename': df_filtered['tile_filename'],
        'centroid_x': df_filtered['centroid_x'],
        'centroid_y': df_filtered['centroid_y'],
        'tile_counter': df_filtered['tile_counter'],
        'shap_value': tile_shap_values
    }
    
    # Add cluster column with standardized name for output
    results_data['global_cluster_id'] = df_filtered[cluster_col]
    
    # Add tile_index_in_slide if it exists
    if 'tile_index_in_slide' in df_filtered.columns:
        results_data['tile_index_in_slide'] = df_filtered['tile_index_in_slide']
    
    results_df = pd.DataFrame(results_data)
    
    print(f"Generated SHAP scores for {len(results_df):,} tiles")
    
    # Print some statistics
    print(f"SHAP value statistics:")
    print(f"  • Min: {np.min(tile_shap_values):.4f}")
    print(f"  • Max: {np.max(tile_shap_values):.4f}")
    print(f"  • Mean: {np.mean(tile_shap_values):.4f}")
    print(f"  • Std: {np.std(tile_shap_values):.4f}")
    
    return results_df, shap_df

def save_results(results_df, shap_df, output_file):
    """Save the tile-level scores and slide-level SHAP values"""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save tile-level scores
    print(f"Saving tile-level scores to {output_file}...")
    results_df.to_csv(output_file, index=False)
    
    # Save slide-level SHAP values for reference
    slide_shap_file = output_path.parent / f"{output_path.stem}_slide_level_shap.csv"
    print(f"Saving slide-level SHAP values to {slide_shap_file}...")
    shap_df.to_csv(slide_shap_file)
    
    # Save summary statistics
    summary_file = output_path.parent / f"{output_path.stem}_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("Tile-Level SHAP Score Generation Summary\n")
        f.write("=" * 50 + "\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total tiles: {len(results_df):,}\n")
        f.write(f"Unique slides: {results_df['slide_name'].nunique()}\n")
        f.write(f"Unique clusters: {results_df['global_cluster_id'].nunique()}\n")
        f.write(f"SHAP value range: [{np.min(results_df['shap_value']):.4f}, {np.max(results_df['shap_value']):.4f}]\n")
        f.write(f"SHAP value mean: {np.mean(results_df['shap_value']):.4f}\n")
        f.write(f"SHAP value std: {np.std(results_df['shap_value']):.4f}\n")
        
        # Per-slide statistics
        f.write("\nPer-slide statistics:\n")
        slide_stats = results_df.groupby('slide_name')['shap_value'].agg(['count', 'mean', 'std', 'min', 'max'])
        for slide_name, stats in slide_stats.iterrows():
            f.write(f"  {slide_name}: {int(stats['count'])} tiles, "
                   f"mean={stats['mean']:.4f}, std={stats['std']:.4f}, "
                   f"range=[{stats['min']:.4f}, {stats['max']:.4f}]\n")
    
    print(f"Summary saved to {summary_file}")
    print("Done!")

def main():
    parser = argparse.ArgumentParser(description="Generate Tile-Level SHAP scores for spatial analysis")
    parser.add_argument('--clustering-results', required=True, 
                       help='Path to the final_clusters.csv file')
    parser.add_argument('--model-path', required=True, 
                       help='Path to the saved XGBoost model file (e.g., .joblib)')
    parser.add_argument('--output-file', required=True, 
                       help='Path to save the output CSV file')
    parser.add_argument('--slides-subset', 
                       help='Comma-separated list of slide names to process (optional, processes all if not specified)')
    
    args = parser.parse_args()
    
    print("Tile-Level SHAP Score Generation")
    print("=" * 50)
    print(f"Clustering results: {args.clustering_results}")
    print(f"Model path: {args.model_path}")
    print(f"Output file: {args.output_file}")
    if args.slides_subset:
        print(f"Processing subset: {args.slides_subset}")
    print()
    
    # Parse slides subset if provided
    target_slides = None
    if args.slides_subset:
        target_slides = [s.strip() for s in args.slides_subset.split(',')]
        print(f"Target slides: {target_slides}")
    
    # Load data
    df, model = load_data_and_model(args.clustering_results, args.model_path)
    
    # Get slide-level features
    df_filtered, slide_proportions = aggregate_for_slides(df, target_slides)
    
    # Generate scores
    results_df, shap_df = generate_tile_scores(df_filtered, slide_proportions, model)
    
    # Save results
    save_results(results_df, shap_df, args.output_file)

if __name__ == "__main__":
    main()
