#!/usr/bin/env python3
"""
Diversified Cluster Sampling - Script 11

This script samples tiles from each global cluster in a diversified and spatially representative manner.
It takes the projected tiles from script 07 and creates a balanced sample that:

1. Ensures diversity across different slides (lames d'origine)
2. Maintains spatial representativeness (avoids adjacent/overlapping tiles)
3. Samples exactly N tiles per cluster (default: 1000)
4. Copies sampled tiles to organized directory structure
5. Generates average images for each cluster

Key Features:
- GPU-accelerated spatial clustering for efficient processing
- Intelligent spatial sampling to avoid redundant adjacent tiles
- Slide-based stratification for balanced representation
- Quality control visualizations and statistics
- Test mode for quick validation
- Automatic average image generation per cluster

Workflow:
1. Load projected tiles results from script 07
2. Extract spatial coordinates from tile filenames
3. Analyze distribution per cluster and slide
4. Apply diversified sampling strategy per cluster:
   - Stratify by slide (lame d'origine)
   - Apply spatial clustering to avoid adjacent tiles
   - Select representative tiles from spatial clusters
5. Copy selected tiles to organized directory structure
6. Generate average images for each cluster
7. Create quality control reports and visualizations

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

    # Custom spatial parameters with strict sampling
    python 11_diversified_cluster_sampling.py \
        --projected-tiles tile_projection_results/projected_tiles.csv \
        --tiles-base-dir output \
        --output-dir cluster_samples \
        --samples-per-cluster 500 \
        --min-spatial-distance 500 \
        --max-tiles-per-slide 100 \
        --sampling-method strict

    # Use legacy GPU clustering method (faster but approximate)
    python 11_diversified_cluster_sampling.py \
        --projected-tiles tile_projection_results/projected_tiles.csv \
        --tiles-base-dir output \
        --output-dir cluster_samples \
        --samples-per-cluster 1000 \
        --sampling-method clustering \
        --use-legacy-gpu

Dependencies:
    pip install numpy pandas scikit-learn scipy tqdm pillow
    pip install cupy-cuda12x cuml  # GPU acceleration (optional)
    pip install matplotlib seaborn plotly  # Visualizations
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
import gc
from collections import defaultdict, Counter
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")

# Core ML libraries
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

# GPU acceleration
try:
    import cupy as cp
    from cuml.cluster import KMeans as cuKMeans
    from cuml.preprocessing import StandardScaler as cuStandardScaler
    GPU_AVAILABLE = True
    print("GPU acceleration available (CuPy/CuML)")
except ImportError:
    GPU_AVAILABLE = False
    print("GPU acceleration not available, using CPU")

# Image processing
try:
    from PIL import Image
    import matplotlib.pyplot as plt
    IMAGE_PROCESSING_AVAILABLE = True
except ImportError:
    IMAGE_PROCESSING_AVAILABLE = False
    print("Warning: PIL not available, image processing disabled")

# Visualization libraries
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

class GPUMemoryManager:
    @staticmethod
    def cleanup_gpu_memory():
        if GPU_AVAILABLE:
            try:
                cp.get_default_memory_pool().free_all_blocks()
                cp.cuda.runtime.deviceSynchronize()
                gc.collect()
            except:
                pass

def extract_coordinates_from_filename(filename):
    """
    Extract spatial coordinates from tile filename
    Format: cell_{centroidX}_{centroidY}_{counter}.jpg
    Example: cell_10271_33584_000000.jpg -> X=10271, Y=33584, counter=0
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
        # Fallback: try to extract numbers from filename
        numbers = re.findall(r'\d+', basename)
        if len(numbers) >= 3:
            return {
                'centroid_x': int(numbers[-3]),
                'centroid_y': int(numbers[-2]),
                'tile_counter': int(numbers[-1])
            }
        else:
            print(f"Warning: Could not extract coordinates from filename: {filename}")
            return {
                'centroid_x': np.nan,
                'centroid_y': np.nan,
                'tile_counter': np.nan
            }

def load_projected_tiles(projected_tiles_path):
    """Load projected tiles results from script 07"""
    
    print(f"Loading projected tiles from: {projected_tiles_path}")
    
    if not Path(projected_tiles_path).exists():
        print(f"Error: Projected tiles file not found: {projected_tiles_path}")
        sys.exit(1)
    
    df = pd.read_csv(projected_tiles_path)
    
    # Check required columns
    required_cols = ['tile_filename', 'slide_name', 'projected_global_cluster_id']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"Error: Missing required columns: {missing_cols}")
        sys.exit(1)
    
    print(f"Loaded {len(df):,} projected tiles")
    
    # Filter out tiles with invalid cluster assignments
    valid_tiles = df[df['projected_global_cluster_id'] != -1].copy()
    invalid_count = len(df) - len(valid_tiles)
    
    if invalid_count > 0:
        print(f"Filtered out {invalid_count:,} tiles with invalid cluster assignments")
    
    print(f"Valid tiles for sampling: {len(valid_tiles):,}")
    
    return valid_tiles

def extract_spatial_coordinates(df):
    """Extract spatial coordinates from all tile filenames"""
    
    print("Extracting spatial coordinates from tile filenames...")
    
    coordinates_list = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting coordinates"):
        coords = extract_coordinates_from_filename(row['tile_filename'])
        coordinates_list.append(coords)
    
    # Add coordinates to dataframe
    coords_df = pd.DataFrame(coordinates_list)
    df_with_coords = pd.concat([df.reset_index(drop=True), coords_df], axis=1)
    
    # Filter out tiles with invalid coordinates
    valid_coords = df_with_coords.dropna(subset=['centroid_x', 'centroid_y']).copy()
    invalid_coords_count = len(df_with_coords) - len(valid_coords)
    
    if invalid_coords_count > 0:
        print(f"Warning: {invalid_coords_count:,} tiles had invalid coordinates")
    
    print(f"Successfully extracted coordinates for {len(valid_coords):,} tiles")
    
    return valid_coords

def analyze_cluster_distribution(df):
    """Analyze distribution of tiles per cluster and slide"""
    
    print("Analyzing cluster and slide distribution...")
    
    # Overall cluster distribution
    cluster_counts = df['projected_global_cluster_id'].value_counts().sort_index()
    print(f"Found {len(cluster_counts)} unique clusters")
    print(f"Cluster sizes: min={cluster_counts.min():,}, max={cluster_counts.max():,}, mean={cluster_counts.mean():.1f}")
    
    # Distribution per slide
    slide_counts = df['slide_name'].value_counts()
    print(f"Found {len(slide_counts)} unique slides")
    print(f"Tiles per slide: min={slide_counts.min():,}, max={slide_counts.max():,}, mean={slide_counts.mean():.1f}")
    
    # Cluster-slide distribution
    cluster_slide_dist = df.groupby(['projected_global_cluster_id', 'slide_name']).size().unstack(fill_value=0)
    
    analysis_results = {
        'cluster_counts': cluster_counts,
        'slide_counts': slide_counts,
        'cluster_slide_distribution': cluster_slide_dist,
        'n_clusters': len(cluster_counts),
        'n_slides': len(slide_counts),
        'total_tiles': len(df)
    }
    
    return analysis_results

def strict_spatial_sampling(cluster_data, n_samples, min_spatial_distance=200):
    """
    Applies a strict spatial sampling to ensure a minimum distance between selected tiles.
    Uses a greedy iterative approach (Farthest Point Sampling).

    Args:
        cluster_data (pd.DataFrame): DataFrame containing tiles for a single cluster. 
                                     Must have 'centroid_x' and 'centroid_y'.
        n_samples (int): The target number of samples.
        min_spatial_distance (int): The minimum required distance between the centroids of any two sampled tiles.

    Returns:
        pd.DataFrame: The sampled tiles.
    """
    # Si nous avons moins de tuiles que demandé, on retourne tout
    if len(cluster_data) <= n_samples:
        return cluster_data.copy()

    # Extraire les coordonnées en un array NumPy pour la performance
    all_coords = cluster_data[['centroid_x', 'centroid_y']].values
    
    # Garder une trace des indices disponibles
    available_indices = np.arange(len(cluster_data))
    
    # Initialiser la liste des indices sélectionnés
    selected_indices = []

    # 1. Choisir le premier point au hasard
    np.random.seed(42)  # Pour la reproductibilité
    first_idx_pos = np.random.randint(0, len(available_indices))
    first_idx = available_indices[first_idx_pos]
    selected_indices.append(first_idx)
    
    # Retirer l'indice choisi des indices disponibles
    available_indices = np.delete(available_indices, first_idx_pos)

    # 2. Itérer jusqu'à atteindre n_samples
    pbar = tqdm(total=n_samples, desc="  Strict Spatial Sampling", initial=1, leave=False)
    
    while len(selected_indices) < n_samples and len(available_indices) > 0:
        
        # Coordonnées des points déjà sélectionnés
        selected_coords = all_coords[selected_indices]
        
        # Coordonnées des points encore disponibles
        available_coords = all_coords[available_indices]

        # Calculer la distance de chaque point disponible à TOUS les points déjà sélectionnés
        # `dist_matrix` aura une forme de (n_available, n_selected)
        dist_matrix = cdist(available_coords, selected_coords, 'euclidean')

        # Pour chaque point disponible, trouver sa distance minimale à un point sélectionné
        # C'est la distance qui nous intéresse pour le critère de `min_spatial_distance`
        min_dist_to_selected = dist_matrix.min(axis=1)

        # 3. Filtrer les points disponibles en ne gardant que ceux qui respectent la distance minimale
        valid_mask = min_dist_to_selected >= min_spatial_distance
        
        # Si aucun point ne respecte la condition, on doit arrêter
        if not np.any(valid_mask):
            print(f"\n    Warning: Could not find any more tiles respecting min_distance={min_spatial_distance}. Stopping at {len(selected_indices)} samples.")
            break
            
        valid_available_indices = available_indices[valid_mask]
        valid_min_distances = min_dist_to_selected[valid_mask]

        # 4. Choisir le prochain point : celui qui est le plus loin possible des points déjà sélectionnés
        # Cela maximise la "dispersion" de notre échantillonnage.
        next_idx_pos_in_valid = np.argmax(valid_min_distances)
        next_idx = valid_available_indices[next_idx_pos_in_valid]
        
        selected_indices.append(next_idx)
        
        # Trouver la position de `next_idx` dans `available_indices` pour le supprimer
        original_pos_to_remove = np.where(available_indices == next_idx)[0]
        available_indices = np.delete(available_indices, original_pos_to_remove)
        
        pbar.update(1)

    pbar.close()
    
    final_sampled_df = cluster_data.iloc[selected_indices].copy()
    
    print(f"  Strict spatial sampling: {len(cluster_data):,} → {len(final_sampled_df):,} tiles (min_dist={min_spatial_distance})")
    
    return final_sampled_df.reset_index(drop=True)

def spatial_clustering_sampling(cluster_data, n_samples, min_spatial_distance=200, use_gpu=True):
    """
    DEPRECATED: Use strict_spatial_sampling instead for guaranteed minimum distance.
    
    Apply spatial clustering to sample representative tiles from a cluster
    Avoids selecting adjacent/overlapping tiles
    """
    
    print("  Warning: Using deprecated spatial_clustering_sampling. Consider using strict_spatial_sampling for guaranteed minimum distance.")
    
    if len(cluster_data) <= n_samples:
        # If we have fewer tiles than requested, return all
        return cluster_data.copy()
    
    # Extract coordinates
    coords = cluster_data[['centroid_x', 'centroid_y']].values.astype(np.float32)
    
    # Determine number of spatial clusters
    # We want more spatial clusters than samples to have good spatial coverage
    n_spatial_clusters = min(max(n_samples * 2, 50), len(cluster_data))
    
    try:
        if use_gpu and GPU_AVAILABLE and len(coords) > 1000:
            # GPU-accelerated clustering for large datasets
            coords_gpu = cp.asarray(coords)
            scaler = cuStandardScaler()
            coords_scaled = scaler.fit_transform(coords_gpu)
            
            kmeans = cuKMeans(n_clusters=n_spatial_clusters, random_state=42)
            spatial_labels = kmeans.fit_predict(coords_scaled)
            spatial_labels = cp.asnumpy(spatial_labels)
            
            # Cleanup GPU memory
            del coords_gpu, coords_scaled
            GPUMemoryManager.cleanup_gpu_memory()
            
        else:
            # CPU clustering
            scaler = StandardScaler()
            coords_scaled = scaler.fit_transform(coords)
            
            kmeans = KMeans(n_clusters=n_spatial_clusters, random_state=42, n_init=10)
            spatial_labels = kmeans.fit_predict(coords_scaled)
    
    except Exception as e:
        print(f"Spatial clustering failed: {e}, using random sampling")
        # Fallback to random sampling
        return cluster_data.sample(n=n_samples, random_state=42)
    
    # Sample one representative tile from each spatial cluster
    cluster_data_with_spatial = cluster_data.copy()
    cluster_data_with_spatial['spatial_cluster'] = spatial_labels
    
    sampled_tiles = []
    
    # Sample from each spatial cluster
    for spatial_cluster_id in range(n_spatial_clusters):
        spatial_cluster_tiles = cluster_data_with_spatial[
            cluster_data_with_spatial['spatial_cluster'] == spatial_cluster_id
        ]
        
        if len(spatial_cluster_tiles) > 0:
            # Sample one tile from this spatial cluster (preferably from center)
            if len(spatial_cluster_tiles) == 1:
                selected_tile = spatial_cluster_tiles.iloc[0]
            else:
                # Find tile closest to spatial cluster center
                spatial_coords = spatial_cluster_tiles[['centroid_x', 'centroid_y']].values
                center = np.mean(spatial_coords, axis=0)
                distances = np.sum((spatial_coords - center) ** 2, axis=1)
                closest_idx = np.argmin(distances)
                selected_tile = spatial_cluster_tiles.iloc[closest_idx]
            
            sampled_tiles.append(selected_tile)
    
    # Convert to DataFrame
    sampled_df = pd.DataFrame(sampled_tiles)
    
    # If we have more samples than requested, randomly select n_samples
    if len(sampled_df) > n_samples:
        sampled_df = sampled_df.sample(n=n_samples, random_state=42)
    
    # If we have fewer samples than requested, fill with additional random samples
    elif len(sampled_df) < n_samples:
        remaining_tiles = cluster_data[~cluster_data.index.isin(sampled_df.index)]
        if len(remaining_tiles) > 0:
            additional_samples = min(n_samples - len(sampled_df), len(remaining_tiles))
            additional_df = remaining_tiles.sample(n=additional_samples, random_state=42)
            sampled_df = pd.concat([sampled_df, additional_df], ignore_index=True)
    
    print(f"  Spatial clustering: {len(cluster_data):,} → {len(sampled_df):,} tiles")
    
    return sampled_df.reset_index(drop=True)

def diversified_sampling_per_cluster(df, cluster_id, n_samples, max_tiles_per_slide=None, 
                                   min_spatial_distance=200, use_gpu=True):
    """
    Apply diversified sampling strategy for a single cluster
    """
    
    cluster_data = df[df['projected_global_cluster_id'] == cluster_id].copy()
    
    if len(cluster_data) == 0:
        print(f"Warning: No tiles found for cluster {cluster_id}")
        return pd.DataFrame()
    
    if len(cluster_data) <= n_samples:
        print(f"Cluster {cluster_id}: {len(cluster_data):,} tiles (taking all)")
        return cluster_data
    
    print(f"Cluster {cluster_id}: {len(cluster_data):,} tiles → sampling {n_samples:,}")
    
    # Step 1: Slide-based stratification
    slide_counts = cluster_data['slide_name'].value_counts()
    n_slides = len(slide_counts)
    
    if max_tiles_per_slide is None:
        max_tiles_per_slide = max(10, n_samples // n_slides + 50)  # Allow some flexibility
    
    # Calculate target samples per slide (proportional to slide contribution)
    slide_proportions = slide_counts / len(cluster_data)
    slide_targets = (slide_proportions * n_samples).round().astype(int)
    
    # Adjust for max_tiles_per_slide constraint
    slide_targets = np.minimum(slide_targets, max_tiles_per_slide)
    slide_targets = np.minimum(slide_targets, slide_counts.values)
    
    # If total is less than n_samples, distribute remaining samples
    total_targeted = slide_targets.sum()
    if total_targeted < n_samples:
        remaining = n_samples - total_targeted
        # Add remaining samples to slides with capacity
        for i, slide_name in enumerate(slide_counts.index):
            if remaining <= 0:
                break
            available_capacity = min(slide_counts[slide_name] - slide_targets[i], 
                                   max_tiles_per_slide - slide_targets[i])
            if available_capacity > 0:
                add_samples = min(remaining, available_capacity)
                slide_targets[i] += add_samples
                remaining -= add_samples
    
    # Step 2: Sample from each slide with spatial diversity
    sampled_tiles_list = []
    
    for i, slide_name in enumerate(slide_counts.index):
        slide_data = cluster_data[cluster_data['slide_name'] == slide_name]
        target_samples = slide_targets[i]
        
        if target_samples > 0:
            # Apply selected spatial sampling method within this slide
            if use_gpu and hasattr(diversified_sampling_per_cluster, '_use_legacy_gpu') and diversified_sampling_per_cluster._use_legacy_gpu:
                # Use legacy GPU clustering method
                slide_sampled = spatial_clustering_sampling(
                    slide_data, target_samples, min_spatial_distance, use_gpu
                )
            else:
                # Use strict spatial sampling (default)
                slide_sampled = strict_spatial_sampling(
                    slide_data, target_samples, min_spatial_distance
                )
            sampled_tiles_list.append(slide_sampled)
    
    # Combine all sampled tiles
    if sampled_tiles_list:
        final_sampled = pd.concat(sampled_tiles_list, ignore_index=True)
        
        # Final adjustment to exact n_samples if needed
        if len(final_sampled) > n_samples:
            final_sampled = final_sampled.sample(n=n_samples, random_state=42)
        elif len(final_sampled) < n_samples:
            # Add more samples if possible
            remaining_tiles = cluster_data[~cluster_data.index.isin(final_sampled.index)]
            if len(remaining_tiles) > 0:
                additional_needed = n_samples - len(final_sampled)
                additional_samples = min(additional_needed, len(remaining_tiles))
                additional_df = remaining_tiles.sample(n=additional_samples, random_state=42)
                final_sampled = pd.concat([final_sampled, additional_df], ignore_index=True)
        
        print(f"  Final sample: {len(final_sampled):,} tiles from {len(sampled_tiles_list)} slides")
        return final_sampled.reset_index(drop=True)
    
    else:
        print(f"  Warning: No tiles sampled for cluster {cluster_id}")
        return pd.DataFrame()

def copy_tiles_to_cluster_dirs(sampled_tiles_df, tiles_base_dir, output_dir):
    """Copy sampled tiles to organized cluster subdirectories"""
    
    print("Copying sampled tiles to cluster directories...")
    print(f"Tiles base directory: {tiles_base_dir}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    tiles_base_path = Path(tiles_base_dir)
    
    # Debug: Check if base directory exists
    if not tiles_base_path.exists():
        print(f"ERROR: Tiles base directory does not exist: {tiles_base_path}")
        print("Please check the --tiles-base-dir parameter")
        return {'successful_copies': 0, 'failed_copies': 0, 'missing_files': len(sampled_tiles_df)}
    
    copy_stats = defaultdict(int)
    failed_copies = []
    
    # Debug: Show first few tile filenames
    print("Sample tile filenames:")
    for i, (_, row) in enumerate(sampled_tiles_df.head(3).iterrows()):
        tile_filename = row['tile_filename']
        source_path = tiles_base_path / tile_filename
        print(f"  {i+1}. {tile_filename}")
        print(f"     → {source_path}")
        print(f"     → Exists: {source_path.exists()}")
    
    # Group by cluster
    for cluster_id, cluster_group in tqdm(sampled_tiles_df.groupby('projected_global_cluster_id'), 
                                        desc="Copying tiles"):
        
        # Create cluster directory
        cluster_dir = output_path / f"cluster_{cluster_id:03d}"
        cluster_dir.mkdir(exist_ok=True)
        
        cluster_copy_count = 0
        
        for _, tile_row in cluster_group.iterrows():
            tile_filename = tile_row['tile_filename']
            
            # Find source tile file
            source_path = tiles_base_path / tile_filename
            
            if source_path.exists():
                # Create destination filename
                dest_filename = Path(tile_filename).name
                dest_path = cluster_dir / dest_filename
                
                try:
                    # Copy tile
                    shutil.copy2(source_path, dest_path)
                    cluster_copy_count += 1
                    copy_stats['successful_copies'] += 1
                    
                except Exception as e:
                    failed_copies.append({
                        'tile_filename': tile_filename,
                        'error': str(e)
                    })
                    copy_stats['failed_copies'] += 1
            else:
                failed_copies.append({
                    'tile_filename': tile_filename,
                    'error': 'Source file not found'
                })
                copy_stats['missing_files'] += 1
        
        copy_stats[f'cluster_{cluster_id}_copies'] = cluster_copy_count
        print(f"  Cluster {cluster_id}: {cluster_copy_count:,} tiles copied")
    
    # Save copy statistics
    copy_report = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'statistics': dict(copy_stats),
        'failed_copies': failed_copies
    }
    
    with open(output_path / 'copy_report.json', 'w') as f:
        json.dump(copy_report, f, indent=2)
    
    print(f"Copy completed: {copy_stats['successful_copies']:,} successful, {copy_stats['failed_copies']:,} failed")
    
    if failed_copies:
        print(f"Warning: {len(failed_copies)} tiles failed to copy (see copy_report.json)")
    
    return copy_stats

def generate_cluster_average_images(output_dir, image_size=(224, 224)):
    """Generate average images for each cluster from sampled tiles"""
    
    if not IMAGE_PROCESSING_AVAILABLE:
        print("Warning: Image processing not available, skipping average image generation")
        return {}
    
    print("Generating average images for each cluster...")
    
    output_path = Path(output_dir)
    average_stats = {}
    
    # Find all cluster directories
    cluster_dirs = [d for d in output_path.iterdir() if d.is_dir() and d.name.startswith('cluster_')]
    
    for cluster_dir in tqdm(cluster_dirs, desc="Generating average images"):
        cluster_name = cluster_dir.name
        cluster_id = int(cluster_name.split('_')[1])
        
        # Find all image files in cluster directory
        image_files = list(cluster_dir.glob('*.jpg')) + list(cluster_dir.glob('*.png'))
        
        if len(image_files) == 0:
            print(f"Warning: No images found in {cluster_name}")
            continue
        
        print(f"  {cluster_name}: Processing {len(image_files)} images...")
        
        try:
            # Load and accumulate images
            accumulated_image = None
            valid_images = 0
            
            for img_file in image_files:
                try:
                    # Load image
                    img = Image.open(img_file)
                    
                    # Convert to RGB if needed
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    
                    # Resize to standard size
                    img = img.resize(image_size, Image.Resampling.LANCZOS)
                    
                    # Convert to numpy array
                    img_array = np.array(img, dtype=np.float64)
                    
                    # Accumulate
                    if accumulated_image is None:
                        accumulated_image = img_array
                    else:
                        accumulated_image += img_array
                    
                    valid_images += 1
                    
                except Exception as e:
                    print(f"    Warning: Failed to process {img_file.name}: {e}")
                    continue
            
            if valid_images > 0 and accumulated_image is not None:
                # Calculate average
                average_image = accumulated_image / valid_images
                average_image = np.clip(average_image, 0, 255).astype(np.uint8)
                
                # Save average image
                avg_img = Image.fromarray(average_image)
                avg_img_path = cluster_dir / f'{cluster_name}_average.jpg'
                avg_img.save(avg_img_path, 'JPEG', quality=95)
                
                # Also save a larger version for better visualization
                large_avg_img = avg_img.resize((448, 448), Image.Resampling.LANCZOS)
                large_avg_img_path = cluster_dir / f'{cluster_name}_average_large.jpg'
                large_avg_img.save(large_avg_img_path, 'JPEG', quality=95)
                
                average_stats[cluster_id] = {
                    'total_images': len(image_files),
                    'valid_images': valid_images,
                    'average_image_path': str(avg_img_path.name),
                    'large_average_image_path': str(large_avg_img_path.name)
                }
                
                print(f"    Generated average from {valid_images} valid images")
            
            else:
                print(f"    Warning: No valid images for averaging in {cluster_name}")
                
        except Exception as e:
            print(f"    Error generating average for {cluster_name}: {e}")
            continue
    
    # Save average image statistics
    avg_report = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'image_size': image_size,
        'cluster_averages': average_stats
    }
    
    with open(output_path / 'average_images_report.json', 'w') as f:
        json.dump(avg_report, f, indent=2)
    
    print(f"Average image generation completed for {len(average_stats)} clusters")
    
    return average_stats

def create_sampling_visualizations(sampled_tiles_df, analysis_results, output_dir):
    """Create quality control visualizations for the sampling process"""
    
    print("Creating sampling quality control visualizations...")
    
    output_path = Path(output_dir)
    viz_dir = output_path / 'sampling_visualizations'
    viz_dir.mkdir(exist_ok=True)
    
    # 1. Cluster size distribution
    plt.figure(figsize=(12, 6))
    cluster_sample_counts = sampled_tiles_df['projected_global_cluster_id'].value_counts().sort_index()
    
    plt.subplot(1, 2, 1)
    plt.bar(range(len(cluster_sample_counts)), cluster_sample_counts.values)
    plt.xlabel('Cluster ID')
    plt.ylabel('Number of Sampled Tiles')
    plt.title('Sampled Tiles per Cluster')
    plt.xticks(range(0, len(cluster_sample_counts), max(1, len(cluster_sample_counts)//20)))
    
    # 2. Slide diversity per cluster
    plt.subplot(1, 2, 2)
    cluster_slide_diversity = sampled_tiles_df.groupby('projected_global_cluster_id')['slide_name'].nunique()
    plt.bar(range(len(cluster_slide_diversity)), cluster_slide_diversity.values)
    plt.xlabel('Cluster ID')
    plt.ylabel('Number of Different Slides')
    plt.title('Slide Diversity per Cluster')
    plt.xticks(range(0, len(cluster_slide_diversity), max(1, len(cluster_slide_diversity)//20)))
    
    plt.tight_layout()
    plt.savefig(viz_dir / 'sampling_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Spatial distribution for top clusters (if we have coordinates)
    if 'centroid_x' in sampled_tiles_df.columns and 'centroid_y' in sampled_tiles_df.columns:
        top_clusters = cluster_sample_counts.head(9).index
        
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        axes = axes.flatten()
        
        for i, cluster_id in enumerate(top_clusters):
            if i >= 9:
                break
                
            cluster_data = sampled_tiles_df[sampled_tiles_df['projected_global_cluster_id'] == cluster_id]
            
            ax = axes[i]
            scatter = ax.scatter(cluster_data['centroid_x'], cluster_data['centroid_y'], 
                               c=cluster_data['slide_name'].astype('category').cat.codes, 
                               s=10, alpha=0.7, cmap='tab20')
            ax.set_title(f'Cluster {cluster_id} Spatial Distribution\n({len(cluster_data)} tiles)')
            ax.set_xlabel('X Coordinate')
            ax.set_ylabel('Y Coordinate')
        
        # Hide unused subplots
        for i in range(len(top_clusters), 9):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(viz_dir / 'spatial_distribution_top_clusters.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # 4. Summary statistics table
    summary_stats = {
        'total_clusters': int(sampled_tiles_df['projected_global_cluster_id'].nunique()),
        'total_sampled_tiles': int(len(sampled_tiles_df)),
        'total_slides_represented': int(sampled_tiles_df['slide_name'].nunique()),
        'avg_tiles_per_cluster': float(sampled_tiles_df['projected_global_cluster_id'].value_counts().mean()),
        'avg_slides_per_cluster': float(cluster_slide_diversity.mean()),
        'min_tiles_per_cluster': int(cluster_sample_counts.min()),
        'max_tiles_per_cluster': int(cluster_sample_counts.max())
    }
    
    with open(viz_dir / 'sampling_summary_stats.json', 'w') as f:
        json.dump(summary_stats, f, indent=2)
    
    print(f"Visualizations saved to: {viz_dir}")
    
    return summary_stats

def save_sampling_results(sampled_tiles_df, analysis_results, summary_stats, output_dir, args, total_time):
    """Save complete sampling results with metadata"""
    
    print("Saving sampling results...")
    
    output_path = Path(output_dir)
    
    # Main sampled tiles CSV
    sampled_tiles_df.to_csv(output_path / 'sampled_tiles_per_cluster.csv', index=False)
    
    # Detailed metadata
    metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'parameters': {
            'projected_tiles_path': args.projected_tiles,
            'tiles_base_dir': args.tiles_base_dir,
            'output_dir': args.output_dir,
            'samples_per_cluster': args.samples_per_cluster,
            'min_spatial_distance': args.min_spatial_distance,
            'max_tiles_per_slide': args.max_tiles_per_slide,
            'test_mode': args.test_mode,
            'max_clusters': args.max_clusters if args.test_mode else None,
            'use_gpu': GPU_AVAILABLE
        },
        'summary_statistics': summary_stats,
        'analysis_results': {
            'n_clusters_total': analysis_results['n_clusters'],
            'n_slides_total': analysis_results['n_slides'],
            'total_tiles_available': analysis_results['total_tiles']
        },
        'processing_time_minutes': total_time / 60
    }
    
    with open(output_path / 'sampling_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Results saved to: {output_dir}")
    print(f"Files created:")
    print(f"  • sampled_tiles_per_cluster.csv - Main results")
    print(f"  • sampling_metadata.json - Complete metadata")
    print(f"  • copy_report.json - File copy statistics")
    print(f"  • average_images_report.json - Average image generation report")
    print(f"  • sampling_visualizations/ - Quality control plots")

def main():
    parser = argparse.ArgumentParser(description="Diversified Cluster Sampling - Script 11")
    
    # Required arguments
    parser.add_argument('--projected-tiles', required=True, 
                       help='Path to projected_tiles.csv from script 07')
    parser.add_argument('--tiles-base-dir', required=True,
                       help='Base directory containing the original tile images')
    parser.add_argument('--output-dir', default='cluster_samples',
                       help='Output directory for sampled tiles (default: cluster_samples)')
    
    # Sampling parameters
    parser.add_argument('--samples-per-cluster', type=int, default=1000,
                       help='Number of tiles to sample per cluster (default: 1000)')
    parser.add_argument('--min-spatial-distance', type=int, default=200,
                       help='Minimum spatial distance between sampled tiles (default: 200 pixels)')
    parser.add_argument('--max-tiles-per-slide', type=int, default=None,
                       help='Maximum tiles per slide per cluster (default: auto)')
    
    # Test mode
    parser.add_argument('--test-mode', action='store_true',
                       help='Test mode: process only a few clusters with small samples')
    parser.add_argument('--max-clusters', type=int, default=3,
                       help='Maximum clusters to process in test mode (default: 3)')
    
    # Processing options
    parser.add_argument('--no-gpu', action='store_true',
                       help='Disable GPU acceleration')
    parser.add_argument('--skip-average-images', action='store_true',
                       help='Skip average image generation')
    parser.add_argument('--skip-visualizations', action='store_true',
                       help='Skip quality control visualizations')
    parser.add_argument('--debug-paths', action='store_true',
                       help='Show debug information about file paths')
    parser.add_argument('--sampling-method', choices=['strict', 'clustering'], default='strict',
                       help='Spatial sampling method: strict (guaranteed min distance) or clustering (faster, approximate)')
    parser.add_argument('--use-legacy-gpu', action='store_true',
                       help='Use legacy GPU clustering method instead of strict sampling')
    
    args = parser.parse_args()
    
    # Override GPU if requested
    global GPU_AVAILABLE
    if args.no_gpu:
        GPU_AVAILABLE = False
    
    print("Diversified Cluster Sampling - Script 11")
    print(f"Projected tiles: {args.projected_tiles}")
    print(f"Tiles base directory: {args.tiles_base_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Samples per cluster: {args.samples_per_cluster}")
    print(f"Minimum spatial distance: {args.min_spatial_distance}")
    print(f"Sampling method: {args.sampling_method}")
    print(f"Test mode: {args.test_mode}")
    print(f"GPU acceleration: {GPU_AVAILABLE}")
    
    # Configure sampling method
    if args.use_legacy_gpu or args.sampling_method == 'clustering':
        diversified_sampling_per_cluster._use_legacy_gpu = True
        print("Using legacy GPU clustering method")
    else:
        diversified_sampling_per_cluster._use_legacy_gpu = False
        print("Using strict spatial sampling (guaranteed minimum distance)")
    
    if args.test_mode:
        print(f"Test mode parameters:")
        print(f"  • Max clusters: {args.max_clusters}")
        print(f"  • Samples per cluster: {args.samples_per_cluster}")
    
    total_start_time = time.time()
    
    # Step 1: Load projected tiles
    df = load_projected_tiles(args.projected_tiles)
    
    # Debug paths if requested
    if args.debug_paths:
        print(f"\nDEBUG: Path analysis")
        print(f"Sample tile filenames from CSV:")
        for i, filename in enumerate(df['tile_filename'].head(5)):
            print(f"  {i+1}. {filename}")
        
        tiles_base_path = Path(args.tiles_base_dir)
        print(f"\nTiles base directory: {tiles_base_path}")
        print(f"Base directory exists: {tiles_base_path.exists()}")
        
        if tiles_base_path.exists():
            print(f"Contents of base directory:")
            try:
                contents = list(tiles_base_path.iterdir())[:10]
                for item in contents:
                    print(f"  - {item.name} ({'dir' if item.is_dir() else 'file'})")
                if len(list(tiles_base_path.iterdir())) > 10:
                    print(f"  ... and {len(list(tiles_base_path.iterdir())) - 10} more items")
            except Exception as e:
                print(f"  Error listing contents: {e}")
    
    # Step 2: Extract spatial coordinates
    df_with_coords = extract_spatial_coordinates(df)
    
    # Step 3: Analyze distribution
    analysis_results = analyze_cluster_distribution(df_with_coords)
    
    # Step 4: Apply test mode filtering if requested
    if args.test_mode:
        print(f"\nTest mode: limiting to {args.max_clusters} clusters")
        top_clusters = analysis_results['cluster_counts'].head(args.max_clusters).index
        df_with_coords = df_with_coords[df_with_coords['projected_global_cluster_id'].isin(top_clusters)]
        print(f"Test dataset: {len(df_with_coords):,} tiles from {len(top_clusters)} clusters")
        
        # Update analysis for test data
        analysis_results = analyze_cluster_distribution(df_with_coords)
    
    # Step 5: Perform diversified sampling for each cluster
    print(f"\nStarting diversified sampling for {analysis_results['n_clusters']} clusters...")
    
    sampled_tiles_list = []
    
    for cluster_id in tqdm(analysis_results['cluster_counts'].index, desc="Sampling clusters"):
        cluster_sampled = diversified_sampling_per_cluster(
            df_with_coords, 
            cluster_id, 
            args.samples_per_cluster,
            max_tiles_per_slide=args.max_tiles_per_slide,
            min_spatial_distance=args.min_spatial_distance,
            use_gpu=GPU_AVAILABLE
        )
        
        if len(cluster_sampled) > 0:
            sampled_tiles_list.append(cluster_sampled)
    
    # Step 6: Combine results
    if sampled_tiles_list:
        sampled_tiles_df = pd.concat(sampled_tiles_list, ignore_index=True)
        print(f"\nTotal sampled tiles: {len(sampled_tiles_df):,}")
    else:
        print("Error: No tiles were sampled")
        sys.exit(1)
    
    # Step 7: Copy tiles to cluster directories
    copy_stats = copy_tiles_to_cluster_dirs(sampled_tiles_df, args.tiles_base_dir, args.output_dir)
    
    # Step 8: Generate average images
    if not args.skip_average_images:
        average_stats = generate_cluster_average_images(args.output_dir)
    else:
        average_stats = {}
    
    # Step 9: Create quality control visualizations
    if not args.skip_visualizations:
        summary_stats = create_sampling_visualizations(sampled_tiles_df, analysis_results, args.output_dir)
    else:
        summary_stats = {
            'total_clusters': int(sampled_tiles_df['projected_global_cluster_id'].nunique()),
            'total_sampled_tiles': int(len(sampled_tiles_df)),
            'total_slides_represented': int(sampled_tiles_df['slide_name'].nunique())
        }
    
    # Step 10: Save results
    total_time = time.time() - total_start_time
    save_sampling_results(sampled_tiles_df, analysis_results, summary_stats, args.output_dir, args, total_time)
    
    print(f"\nDiversified cluster sampling completed!")
    print(f"Total processing time: {total_time/60:.1f} minutes")
    print(f"Sampled {len(sampled_tiles_df):,} tiles from {analysis_results['n_clusters']} clusters")
    print(f"Results saved to: {args.output_dir}")
    
    if GPU_AVAILABLE:
        GPUMemoryManager.cleanup_gpu_memory()

if __name__ == "__main__":
    main()
