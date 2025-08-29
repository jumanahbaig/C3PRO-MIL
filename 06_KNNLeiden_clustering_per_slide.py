#!/usr/bin/env python3
"""
Simple KNN-Leiden Clustering Per Slide

Fixed parameters: K=30, Resolution=0.6
GPU accelerated processing with UMAP visualization
"""

import numpy as np
import pandas as pd
import sys
import time
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
import os
import gc
from collections import defaultdict
import re
warnings.filterwarnings("ignore")

# Core ML libraries
try:
    import scanpy as sc
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors
    SCANPY_AVAILABLE = True
except ImportError as e:
    print(f"Error: {e}")
    print("Install with: pip install scanpy igraph-python leidenalg")
    sys.exit(1)

# UMAP for visualization
try:
    from umap import UMAP
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("Warning: UMAP not available")

# GPU acceleration (optional)
try:
    from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

# GPU Leiden (optional)
try:
    import rapids_singlecell as rsc
    GPU_LEIDEN_AVAILABLE = True
except ImportError:
    GPU_LEIDEN_AVAILABLE = False

class GPUMemoryManager:
    @staticmethod
    def cleanup_gpu_memory():
        if GPU_AVAILABLE:
            try:
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
                cp.cuda.runtime.deviceSynchronize()
                gc.collect()
            except:
                pass

def extract_diagnostic_category(diagnostic_name):
    if diagnostic_name.startswith('Cancer'):
        return 'Cancer'
    elif diagnostic_name.startswith('NoCancer'):
        return 'NoCancer'
    else:
        return 'Unknown'

def extract_diagnostic_subtype(diagnostic_name):
    match = re.search(r'(\d+)$', diagnostic_name)
    return match.group(1) if match else 'Unknown'

def load_csv_features_hierarchical(features_dir, diagnostics_filter=None, slides_filter=None):
    """Load features from hierarchical CSV structure"""
    
    features_path = Path(features_dir)
    if not features_path.exists():
        print(f"Error: Directory not found: {features_dir}")
        sys.exit(1)
    
    start_time = time.time()
    csv_files = []
    
    for diagnostic_dir in features_path.iterdir():
        if diagnostic_dir.is_dir():
            diagnostic_name = diagnostic_dir.name
            
            if diagnostics_filter and diagnostic_name not in diagnostics_filter:
                continue
            
            for csv_file in diagnostic_dir.glob("*.csv"):
                slide_name = csv_file.stem
                
                if slides_filter and slide_name not in slides_filter:
                    continue
                
                csv_files.append({
                    'path': csv_file,
                    'slide_name': slide_name,
                    'diagnostic': diagnostic_name,
                    'diagnostic_category': extract_diagnostic_category(diagnostic_name),
                    'diagnostic_subtype': extract_diagnostic_subtype(diagnostic_name)
                })
    
    if not csv_files:
        print(f"Error: No CSV files found")
        sys.exit(1)
    
    print(f"Loading {len(csv_files)} slides...")
    all_features = []
    all_sample_info = []
    total_cells = 0
    
    for csv_info in csv_files:
        try:
            df = pd.read_csv(csv_info['path'])
            
            feature_cols = [col for col in df.columns if col.startswith('dim_')]
            if not feature_cols:
                continue
            
            features = df[feature_cols].values.astype('float32')
            
            if 'filename' not in df.columns:
                filenames = [f"{csv_info['slide_name']}_tile_{i:06d}" for i in range(len(df))]
            else:
                filenames = df['filename'].values
            
            sample_info = pd.DataFrame({
                'tile_filename': filenames,
                'slide_name': csv_info['slide_name'],
                'diagnostic': csv_info['diagnostic'],
                'diagnostic_category': csv_info['diagnostic_category'],
                'diagnostic_subtype': csv_info['diagnostic_subtype'],
                'cell_index_in_slide': range(len(features)),
                'global_cell_index': range(total_cells, total_cells + len(features))
            })
            
            all_features.append(features)
            all_sample_info.append(sample_info)
            total_cells += len(features)
            
        except Exception as e:
            continue
    
    if not all_features:
        print(f"Error: No valid features loaded")
        sys.exit(1)
    
    combined_features = np.vstack(all_features)
    combined_sample_info = pd.concat(all_sample_info, ignore_index=True)
    
    load_time = time.time() - start_time
    print(f"Loaded {len(combined_features):,} cells in {load_time:.1f}s")
    
    return combined_features, combined_sample_info

def scan_csv_files(features_dir, diagnostics_filter=None, slides_filter=None):
    """Scan CSV files for streaming processing"""
    
    features_path = Path(features_dir)
    if not features_path.exists():
        print(f"Error: Directory not found: {features_dir}")
        sys.exit(1)
    
    csv_files = []
    
    for diagnostic_dir in features_path.iterdir():
        if diagnostic_dir.is_dir():
            diagnostic_name = diagnostic_dir.name
            
            if diagnostics_filter and diagnostic_name not in diagnostics_filter:
                continue
            
            for csv_file in diagnostic_dir.glob("*.csv"):
                slide_name = csv_file.stem
                
                if slides_filter and slide_name not in slides_filter:
                    continue
                
                csv_files.append({
                    'path': csv_file,
                    'slide_name': slide_name,
                    'diagnostic': diagnostic_name,
                    'diagnostic_category': extract_diagnostic_category(diagnostic_name),
                    'diagnostic_subtype': extract_diagnostic_subtype(diagnostic_name)
                })
    
    if not csv_files:
        print(f"Error: No CSV files found")
        sys.exit(1)
    
    return csv_files

def load_single_slide_csv(csv_info):
    """Load a single CSV slide"""
    try:
        df = pd.read_csv(csv_info['path'])
        
        feature_cols = [col for col in df.columns if col.startswith('dim_')]
        if not feature_cols:
            return None, None
        
        features = df[feature_cols].values.astype('float32')
        
        if 'filename' not in df.columns:
            filenames = [f"{csv_info['slide_name']}_tile_{i:06d}" for i in range(len(df))]
        else:
            filenames = df['filename'].values
        
        sample_info = pd.DataFrame({
            'tile_filename': filenames,
            'slide_name': csv_info['slide_name'],
            'diagnostic': csv_info['diagnostic'],
            'diagnostic_category': csv_info['diagnostic_category'],
            'diagnostic_subtype': csv_info['diagnostic_subtype'],
            'cell_index_in_slide': range(len(features)),
        })
        
        return features, sample_info
        
    except Exception as e:
        return None, None

def create_scanpy_object(features, sample_info, k_neighbors, use_gpu=True):
    """Create scanpy AnnData object with KNN neighbors"""
    
    adata = sc.AnnData(X=features.astype('float32'))
    
    for col in sample_info.columns:
        adata.obs[col] = sample_info[col].values
    
    start_time = time.time()
    
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:
            rsc.pp.neighbors(adata, n_neighbors=k_neighbors, metric='euclidean')
        else:
            sc.pp.neighbors(adata, n_neighbors=k_neighbors, method='umap', metric='euclidean', copy=False)
    except Exception:
        sc.pp.neighbors(adata, n_neighbors=k_neighbors, method='umap', metric='euclidean', copy=False)
    
    return adata

def perform_leiden_clustering(adata, resolution, use_gpu=True):
    """Perform Leiden clustering"""
    
    start_time = time.time()
    
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:
            rsc.tl.leiden(adata, resolution=resolution, key_added='leiden')
        else:
            sc.tl.leiden(adata, resolution=resolution, key_added='leiden', n_iterations=10, use_weights=True)
        
        leiden_labels = adata.obs['leiden'].astype(int).values
        clustering_time = time.time() - start_time
        
        unique_clusters, counts = np.unique(leiden_labels, return_counts=True)
        n_clusters = len(unique_clusters)
        
        return leiden_labels, {
            'n_clusters': n_clusters,
            'clustering_time': clustering_time,
            'cluster_sizes': counts.tolist(),
            'resolution': resolution
        }
        
    except Exception as e:
        print(f"Leiden clustering failed: {e}")
        raise

def extract_coordinates_from_filename(filename):
    """Extract coordinates from tile filename: cell_{X}_{Y}_{counter}.jpg"""
    
    basename = os.path.basename(str(filename))
    pattern = r'cell_(\d+)_(\d+)_(\d+)\.jpg'
    match = re.match(pattern, basename)
    
    if match:
        return {
            'centroid_x': int(match.group(1)),
            'centroid_y': int(match.group(2)),
            'counter': int(match.group(3))
        }
    else:
        numbers = re.findall(r'\d+', basename)
        if len(numbers) >= 3:
            return {
                'centroid_x': int(numbers[-3]),
                'centroid_y': int(numbers[-2]),
                'counter': int(numbers[-1])
            }
        else:
            return {
                'centroid_x': -1,
                'centroid_y': -1,
                'counter': -1
            }

def detect_adjacent_tiles_cluster(cluster_info, adjacency_threshold=50):
    """Detect if cluster contains adjacent tiles"""
    
    n_tiles = len(cluster_info)
    
    if n_tiles < 3:
        return {
            'is_adjacent_cluster': False,
            'adjacency_ratio': 0.0,
            'n_tiles': n_tiles,
            'reason': 'insufficient_tiles'
        }
    
    coords = None
    
    if 'centroid_x' in cluster_info.columns and 'centroid_y' in cluster_info.columns:
        coords = cluster_info[['centroid_x', 'centroid_y']].values
    elif 'tile_filename' in cluster_info.columns:
        extracted_coords = []
        for filename in cluster_info['tile_filename']:
            coord_data = extract_coordinates_from_filename(filename)
            if coord_data['centroid_x'] != -1 and coord_data['centroid_y'] != -1:
                extracted_coords.append([coord_data['centroid_x'], coord_data['centroid_y']])
            else:
                extracted_coords = None
                break
        
        if extracted_coords and len(extracted_coords) == n_tiles:
            coords = np.array(extracted_coords)
    
    if coords is not None:
        try:
            from scipy.spatial.distance import pdist, squareform
            distances = squareform(pdist(coords, metric='euclidean'))
        except ImportError:
            distances = np.zeros((n_tiles, n_tiles))
            for i in range(n_tiles):
                for j in range(i + 1, n_tiles):
                    dist = np.linalg.norm(coords[i] - coords[j])
                    distances[i, j] = distances[j, i] = dist
        
        adjacent_pairs = 0
        total_pairs = 0
        
        for i in range(n_tiles):
            for j in range(i + 1, n_tiles):
                total_pairs += 1
                if distances[i, j] <= adjacency_threshold:
                    adjacent_pairs += 1
        
        adjacency_ratio = adjacent_pairs / total_pairs if total_pairs > 0 else 0
        mean_distance = np.mean(distances[np.triu_indices(len(distances), k=1)])
        is_adjacent = adjacency_ratio > 0.7
        
        return {
            'is_adjacent_cluster': is_adjacent,
            'adjacency_ratio': adjacency_ratio,
            'n_tiles': n_tiles,
            'mean_distance': mean_distance,
            'reason': 'spatial_analysis'
        }
    
    return {
        'is_adjacent_cluster': False,
        'adjacency_ratio': 0.0,
        'n_tiles': n_tiles,
        'reason': 'no_spatial_info'
    }

def spatial_diverse_sampling(cluster_info, cluster_indices, n_samples):
    """Sample tiles with spatial diversity"""
    
    if 'centroid_x' in cluster_info.columns and 'centroid_y' in cluster_info.columns:
        coords = cluster_info[['centroid_x', 'centroid_y']].values
        
        selected_indices = []
        remaining_indices = list(range(len(cluster_indices)))
        
        first_idx = np.random.choice(remaining_indices)
        selected_indices.append(cluster_indices[first_idx])
        remaining_indices.remove(first_idx)
        selected_coords = [coords[first_idx]]
        
        for _ in range(min(n_samples - 1, len(remaining_indices))):
            if len(remaining_indices) == 0:
                break
                
            max_min_distance = -1
            best_idx = None
            best_orig_idx = None
            
            for i, remaining_idx in enumerate(remaining_indices):
                coord = coords[remaining_idx]
                min_distance = min([np.linalg.norm(coord - sel_coord) for sel_coord in selected_coords])
                
                if min_distance > max_min_distance:
                    max_min_distance = min_distance
                    best_idx = i
                    best_orig_idx = remaining_idx
            
            if best_idx is not None:
                selected_indices.append(cluster_indices[best_orig_idx])
                selected_coords.append(coords[best_orig_idx])
                remaining_indices.remove(best_orig_idx)
        
        while len(selected_indices) < n_samples and len(remaining_indices) > 0:
            random_idx = np.random.choice(remaining_indices)
            selected_indices.append(cluster_indices[random_idx])
            remaining_indices.remove(random_idx)
            
        return np.array(selected_indices)
    
    else:
        return np.random.choice(cluster_indices, n_samples, replace=False)

def sample_tiles_per_cluster(leiden_labels, sample_info_slide, features_slide, n_samples=200):
    """Sample representative tiles from each cluster"""
    
    n_labels = len(leiden_labels)
    n_features = len(features_slide)
    n_info = len(sample_info_slide)
    
    if not (n_labels == n_features == n_info):
        raise ValueError(f"Dimension mismatch: {n_labels}, {n_features}, {n_info}")
    
    unique_clusters = np.unique(leiden_labels)
    sampled_data = {}
    cluster_adjacency_stats = {}
    
    for cluster_id in unique_clusters:
        cluster_mask = leiden_labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        cluster_size = len(cluster_indices)
        
        cluster_info = sample_info_slide.iloc[cluster_indices].copy()
        adjacency_analysis = detect_adjacent_tiles_cluster(cluster_info)
        cluster_adjacency_stats[cluster_id] = adjacency_analysis
        
        if cluster_size >= n_samples:
            sampled_indices = spatial_diverse_sampling(cluster_info, cluster_indices, n_samples)
        else:
            sampled_indices = np.random.choice(cluster_indices, n_samples, replace=True)
        
        sampled_features = features_slide[sampled_indices]
        sampled_info = sample_info_slide.iloc[sampled_indices].copy()
        sampled_info['cluster'] = cluster_id
        sampled_info['cluster_size'] = cluster_size
        
        sampled_data[cluster_id] = {
            'features': sampled_features,
            'sample_info': sampled_info,
            'cluster_size': cluster_size,
            'n_sampled': len(sampled_indices),
            'adjacency_analysis': adjacency_analysis
        }
    
    return sampled_data, cluster_adjacency_stats

def create_umap_visualization(adata, slide_name, output_dir):
    """Create UMAP visualization"""
    
    if not UMAP_AVAILABLE:
        return
    
    try:
        # Check if connectivities exist and are properly formatted for UMAP
        if 'connectivities' not in adata.obsp or adata.obsp['connectivities'] is None:
            # Recompute neighbors with standard scanpy method for UMAP compatibility
            print(f"Recomputing neighbors for UMAP visualization...")
            sc.pp.neighbors(adata, n_neighbors=15, method='umap', metric='euclidean', copy=False)
        
        sc.tl.umap(adata)
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        sc.pl.umap(adata, color='leiden', ax=ax, show=False, frameon=False)
        ax.set_title(f'{slide_name} - Leiden Clusters')
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{slide_name}_umap.png', dpi=150, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"UMAP visualization failed: {e}")

def convert_numpy_types(obj):
    """Convert numpy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj

def save_slide_results(slide_name, sampled_data, slide_metrics, args):
    """Save results for a single slide"""
    
    slide_dir = Path(args.output_dir) / slide_name
    slide_dir.mkdir(parents=True, exist_ok=True)
    
    all_sampled_tiles = []
    cluster_summaries = []
    
    for cluster_id, cluster_data in sampled_data.items():
        cluster_dir = slide_dir / f"cluster_{cluster_id:03d}"
        cluster_dir.mkdir(exist_ok=True)
        
        cluster_features = cluster_data['features']
        cluster_info = cluster_data['sample_info']
        
        np.savez_compressed(
            cluster_dir / 'cluster_data.npz',
            features=cluster_features,
            sample_info=cluster_info.to_dict('records')
        )
        
        cluster_info.to_csv(cluster_dir / 'cluster_metadata.csv', index=False)
        
        cluster_info_copy = cluster_info.copy()
        cluster_info_copy['slide_name'] = slide_name
        cluster_info_copy['cluster_id'] = cluster_id
        all_sampled_tiles.append(cluster_info_copy)
        
        cluster_summaries.append({
            'cluster_id': cluster_id,
            'cluster_size': cluster_data['cluster_size'],
            'n_sampled': cluster_data['n_sampled'],
            'percentage': (cluster_data['cluster_size'] / slide_metrics['total_cells']) * 100
        })
    
    # Extract diagnostic metadata
    diagnostic_metadata = {}
    if all_sampled_tiles and len(all_sampled_tiles) > 0:
        first_tile_info = all_sampled_tiles[0]
        if 'diagnostic' in first_tile_info.columns:
            diagnostic_metadata = {
                'diagnostic': first_tile_info['diagnostic'].iloc[0],
                'diagnostic_category': first_tile_info['diagnostic_category'].iloc[0],
                'diagnostic_subtype': first_tile_info['diagnostic_subtype'].iloc[0]
            }
    
            slide_metadata = {
            'slide_name': slide_name,
            'total_cells': slide_metrics['total_cells'],
            'n_clusters': slide_metrics['n_clusters'],
            'clustering_time': slide_metrics['clustering_time'],
            'k_neighbors': args.k_neighbors,
            'resolution': args.resolution,
            'clusters': cluster_summaries,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            **diagnostic_metadata
        }
    
    # Convert numpy types to JSON-serializable types
    slide_metadata_json = convert_numpy_types(slide_metadata)
    
    with open(slide_dir / 'slide_metadata.json', 'w') as f:
        json.dump(slide_metadata_json, f, indent=2)
    
    if all_sampled_tiles:
        slide_tiles_df = pd.concat(all_sampled_tiles, ignore_index=True)
        slide_tiles_df.to_csv(slide_dir / 'sampled_tiles_index.csv', index=False)
    
    return slide_tiles_df

def process_single_slide(slide_name, features_slide, sample_info_slide, args, slide_idx, total_slides):
    """Process a single slide"""
    
    print(f"Processing slide {slide_idx}/{total_slides}: {slide_name} ({len(features_slide):,} cells)")
    slide_start_time = time.time()
    
    try:
        # Configurable parameters with defaults: K=30, Resolution=0.6
        adata = create_scanpy_object(features_slide, sample_info_slide, k_neighbors=args.k_neighbors, use_gpu=args.gpu_mode)
        leiden_labels, clustering_metrics = perform_leiden_clustering(adata, resolution=args.resolution, use_gpu=args.gpu_mode)
        
        # Sample tiles
        sampled_data, cluster_adjacency_stats = sample_tiles_per_cluster(
            leiden_labels, sample_info_slide, features_slide, n_samples=args.samples_per_cluster
        )
        
        # Create UMAP visualization
        create_umap_visualization(adata, slide_name, Path(args.output_dir))
        
        slide_time = time.time() - slide_start_time
        
        slide_metrics = {
            'total_cells': len(features_slide),
            'n_clusters': clustering_metrics['n_clusters'],
            'clustering_time': slide_time
        }
        
        slide_tiles_df = save_slide_results(slide_name, sampled_data, slide_metrics, args)
        
        print(f"Completed: {slide_metrics['n_clusters']} clusters, {len(slide_tiles_df):,} tiles, {slide_time:.1f}s")
        
        return {
            'slide_name': slide_name,
            'success': True,
            'metrics': slide_metrics,
            'processing_time': slide_time,
            'sampled_tiles': len(slide_tiles_df),
            'tiles_df': slide_tiles_df
        }
        
    except Exception as e:
        slide_time = time.time() - slide_start_time
        print(f"Failed: {str(e)}")
        
        return {
            'slide_name': slide_name,
            'success': False,
            'error': str(e),
            'processing_time': slide_time,
            'sampled_tiles': 0,
            'tiles_df': None
        }

def process_slides_streaming(args):
    """Process slides in streaming mode"""
    
    csv_files = scan_csv_files(args.features_dir, diagnostics_filter=args.diagnostics, slides_filter=args.slides_subset)
    print(f"Processing {len(csv_files)} slides...")
    
    all_results = []
    
    for slide_idx, csv_info in enumerate(csv_files, 1):
        features_slide, sample_info_slide = load_single_slide_csv(csv_info)
        
        if features_slide is None:
            all_results.append({
                'slide_name': csv_info['slide_name'],
                'success': False,
                'error': 'Failed to load CSV',
                'processing_time': 0,
                'sampled_tiles': 0,
                'tiles_df': None
            })
            continue
        
        result = process_single_slide(
            csv_info['slide_name'], features_slide, sample_info_slide,
            args, slide_idx, len(csv_files)
        )
        all_results.append(result)
        
        # Memory cleanup
        del features_slide, sample_info_slide
        gc.collect()
        if GPU_AVAILABLE:
            GPUMemoryManager.cleanup_gpu_memory()
    
    return all_results

def save_global_results(all_results, args, total_time):
    """Save global results"""
    
    output_dir = Path(args.output_dir)
    
    all_tiles_dfs = []
    successful_slides = []
    failed_slides = []
    
    for result in all_results:
        if result['success']:
            successful_slides.append(result)
            if result['tiles_df'] is not None:
                all_tiles_dfs.append(result['tiles_df'])
        else:
            failed_slides.append(result)
    
    if all_tiles_dfs:
        global_tiles_df = pd.concat(all_tiles_dfs, ignore_index=True)
        global_tiles_df['global_tile_id'] = range(len(global_tiles_df))
        global_tiles_df.to_csv(output_dir / 'sampled_tiles_index.csv', index=False)
    else:
        global_tiles_df = pd.DataFrame()
    
    metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_processing_time': total_time,
        'parameters': {
            'k_neighbors': args.k_neighbors,
            'resolution': args.resolution,
            'samples_per_cluster': args.samples_per_cluster,
            'gpu_mode': args.gpu_mode
        },
        'results_summary': {
            'total_slides_processed': len(all_results),
            'successful_slides': len(successful_slides),
            'failed_slides': len(failed_slides),
            'total_sampled_tiles': len(global_tiles_df),
            'total_clusters_found': sum(r['metrics']['n_clusters'] for r in successful_slides),
            'average_clusters_per_slide': np.mean([r['metrics']['n_clusters'] for r in successful_slides]) if successful_slides else 0
        }
    }
    
    # Convert numpy types to JSON-serializable types
    metadata_json = convert_numpy_types(metadata)
    
    with open(output_dir / 'results_metadata.json', 'w') as f:
        json.dump(metadata_json, f, indent=2)
    
    print(f"\nResults: {len(successful_slides)}/{len(all_results)} slides successful")
    print(f"Total tiles: {len(global_tiles_df):,}")
    print(f"Total time: {total_time/60:.1f} minutes")
    
    return metadata

def main():
    parser = argparse.ArgumentParser(description="Simple KNN-Leiden Clustering Per Slide")
    
    parser.add_argument('--features-dir', required=True, help='Directory with CSV files')
    parser.add_argument('--diagnostics', nargs='+', help='Filter diagnostics')
    parser.add_argument('--slides-subset', nargs='+', help='Filter slides')
    parser.add_argument('--k-neighbors', type=int, default=30, help='KNN neighbors (default: 30)')
    parser.add_argument('--resolution', type=float, default=0.6, help='Leiden resolution (default: 0.6)')
    parser.add_argument('--samples-per-cluster', type=int, default=200, help='Tiles per cluster (default: 200)')
    parser.add_argument('--output-dir', default='clustering_results', help='Output directory')
    parser.add_argument('--gpu-mode', action='store_true', help='Enable GPU acceleration')
    
    args = parser.parse_args()
    
    print(f"KNN-Leiden Clustering (K={args.k_neighbors}, Resolution={args.resolution})")
    print(f"Features: {args.features_dir}")
    print(f"Output: {args.output_dir}")
    print(f"GPU: {args.gpu_mode}")
    print(f"Samples per cluster: {args.samples_per_cluster}")
    
    total_start_time = time.time()
    
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    all_results = process_slides_streaming(args)
    
    total_time = time.time() - total_start_time
    save_global_results(all_results, args, total_time)
    
    print("Completed!")

if __name__ == "__main__":
    main()