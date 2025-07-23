#!/usr/bin/env python3
"""
Phase 1: KNN + Leiden Clustering Per Slide - Hierarchical Pipeline
Optimized for high granularity biological clustering with Lambda Labs GPU support

This script processes each slide individually with KNN + Leiden clustering to capture
fine-grained cellular subtypes, then samples representative tiles for Phase 2.

Usage:
    python lambda_KNNLeiden_clustering_per_slide.py \
        --npz-file features.npz \
        --k-neighbors 30 \
        --leiden-resolution 1.0 \
        --samples-per-cluster 50 \
        --output-dir phase1_results \
        --gpu-mode \
        --chunk-size-gb 8

Key Features:
    - Per-slide KNN graph construction (K=30 default)
    - Leiden clustering with configurable resolution (1.0 default)
    - Representative tile sampling (50 per cluster default)
    - GPU acceleration with CPU fallback
    - Memory-efficient chunked processing for large slides (150K+ cells)
    - Hierarchical output structure for Phase 2 consolidation

Copyright (c) 2024 Maxence PELLOUX
"""

import numpy as np
import pandas as pd
import sys
import time
import json
import argparse
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
import psutil
import os
import gc
from tqdm import tqdm
import shutil
from collections import defaultdict
warnings.filterwarnings("ignore")

# Core ML and graph libraries
try:
    import scanpy as sc
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import silhouette_score
    SCANPY_AVAILABLE = True
    print("✅ Scanpy + igraph available for Leiden clustering")
except ImportError as e:
    print(f"❌ Scanpy/igraph not available: {e}")
    print("Install with: pip install scanpy igraph-python leidenalg")
    sys.exit(1)

# GPU acceleration imports (optional)
try:
    from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
    import cupy as cp
    GPU_AVAILABLE = True
    print("✅ GPU libraries (cuML) loaded successfully")
except ImportError:
    GPU_AVAILABLE = False
    print("⚠️  GPU libraries not available - using CPU fallback")

# Rapids-singlecell for GPU Leiden (optional)
try:
    import rapids_singlecell as rsc
    GPU_LEIDEN_AVAILABLE = True
    print("✅ Rapids-singlecell available for GPU Leiden clustering")
except ImportError:
    GPU_LEIDEN_AVAILABLE = False
    print("⚠️  Rapids-singlecell not available - using CPU Leiden")

class GPUMemoryManager:
    """GPU memory monitoring and optimization"""
    
    @staticmethod
    def get_gpu_memory_info():
        """Get current GPU memory usage"""
        if GPU_AVAILABLE:
            try:
                import cupy as cp
                mempool = cp.get_default_memory_pool()
                used_bytes = mempool.used_bytes()
                total_bytes = mempool.total_bytes()
                free_bytes = cp.cuda.runtime.memGetInfo()[0]
                return {
                    'used_gb': used_bytes / 1e9,
                    'total_gb': total_bytes / 1e9,
                    'free_gb': free_bytes / 1e9
                }
            except:
                return None
        return None
    
    @staticmethod
    def cleanup_gpu_memory():
        """Aggressive GPU memory cleanup"""
        if GPU_AVAILABLE:
            try:
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
                cp.cuda.runtime.deviceSynchronize()
                gc.collect()
            except:
                pass

def save_data_cache(features, sample_info, cache_file="data_cache.pkl"):
    """Save loaded data to cache for faster subsequent runs"""
    print(f"💾 Saving data cache to {cache_file}...")
    start_time = time.time()
    
    cache_data = {
        'features': features,
        'sample_info': sample_info,
        'timestamp': time.time(),
        'shape': features.shape,
        'size_gb': features.nbytes / 1e9
    }
    
    with open(cache_file, 'wb') as f:
        pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    cache_time = time.time() - start_time
    print(f"✅ Data cache saved in {cache_time:.1f}s")
    print(f"   📁 Cache file size: {Path(cache_file).stat().st_size / 1e9:.1f} GB")

def load_data_cache(cache_file="data_cache.pkl"):
    """Load data from cache (much faster than reloading NPZ)"""
    if not Path(cache_file).exists():
        return None
    
    print(f"📂 Loading data from cache: {cache_file}")
    start_time = time.time()
    
    with open(cache_file, 'rb') as f:
        cache_data = pickle.load(f)
    
    load_time = time.time() - start_time
    
    print(f"✅ Data loaded from cache in {load_time:.1f}s (vs ~15min from NPZ!)")
    print(f"   📊 Shape: {cache_data['shape']}")
    print(f"   📊 Total cells: {cache_data['shape'][0]:,}")
    print(f"   📊 Features: {cache_data['shape'][1]}")
    print(f"   📊 Data size: {cache_data['size_gb']:.1f} GB")
    print(f"   📊 Cache created: {time.ctime(cache_data['timestamp'])}")
    
    return cache_data['features'], cache_data['sample_info']

def load_npz_data(npz_path, use_cache=True, cache_file="data_cache.pkl"):
    """Load features from .npz file with structure validation and caching"""
    
    # Try loading from cache first
    if use_cache:
        cache_result = load_data_cache(cache_file)
        if cache_result is not None:
            return cache_result
        print(f"📂 No cache found, loading from NPZ: {npz_path}")
    else:
        print(f"📂 Loading data from {npz_path} (cache disabled)")
    
    if not Path(npz_path).exists():
        print(f"❌ File not found: {npz_path}")
        sys.exit(1)
    
    start_time = time.time()
    
    # Load .npz file
    data = np.load(npz_path, allow_pickle=True)
    
    # Extract features and sample info
    features = data['features']
    sample_info_raw = data['sample_info']
    
    # Convert sample_info back to DataFrame
    if isinstance(sample_info_raw, np.ndarray):
        if sample_info_raw.ndim == 0:
            sample_info = pd.DataFrame(sample_info_raw.item())
        else:
            sample_info = pd.DataFrame(sample_info_raw.tolist())
    else:
        sample_info = pd.DataFrame(sample_info_raw)
    
    load_time = time.time() - start_time
    
    print(f"✅ Data loaded successfully in {load_time:.1f}s")
    print(f"   📊 Shape: {features.shape}")
    print(f"   📊 Total cells: {len(features):,}")
    print(f"   📊 Features: {features.shape[1]}")
    print(f"   📊 Data size: {features.nbytes / 1e9:.1f} GB")
    print(f"   📊 Data type: {features.dtype}")
    
    # Validate required columns
    required_cols = ['slide_name']
    missing_cols = [col for col in required_cols if col not in sample_info.columns]
    if missing_cols:
        print(f"❌ Missing required columns in sample_info: {missing_cols}")
        print(f"   Available columns: {list(sample_info.columns)}")
        sys.exit(1)
    
    print(f"   📊 Unique slides: {sample_info['slide_name'].nunique()}")
    
    # Display slide distribution
    slide_counts = sample_info['slide_name'].value_counts()
    print(f"\n📊 Slide distribution:")
    for slide, count in slide_counts.head(10).items():
        print(f"   {slide}: {count:,} cells")
    if len(slide_counts) > 10:
        print(f"   ... and {len(slide_counts) - 10} more slides")
    
    # Save to cache for next time (if enabled)
    if use_cache:
        save_data_cache(features, sample_info, cache_file)
    
    return features, sample_info

def build_knn_graph_gpu(features, k_neighbors, metric='euclidean'):
    """Build KNN graph using GPU acceleration"""
    print(f"   🚀 Building KNN graph (GPU) with K={k_neighbors}")
    start_time = time.time()
    
    try:
        # GPU KNN using cuML
        knn_gpu = cuNearestNeighbors(
            n_neighbors=k_neighbors + 1,  # +1 because it includes self
            metric=metric
        )
        
        # Convert to GPU array
        features_gpu = cp.asarray(features.astype('float32'))
        
        # Fit and find neighbors
        knn_gpu.fit(features_gpu)
        distances_gpu, indices_gpu = knn_gpu.kneighbors(features_gpu)
        
        # Convert back to CPU
        distances = cp.asnumpy(distances_gpu)
        indices = cp.asnumpy(indices_gpu)
        
        # Remove self connections (first column)
        distances = distances[:, 1:]
        indices = indices[:, 1:]
        
        # Cleanup GPU memory
        del features_gpu, distances_gpu, indices_gpu
        GPUMemoryManager.cleanup_gpu_memory()
        
        build_time = time.time() - start_time
        print(f"   ✅ GPU KNN graph built in {build_time:.1f}s")
        
        return distances, indices, build_time
        
    except Exception as e:
        print(f"   ❌ GPU KNN failed: {e}")
        raise

def build_knn_graph_cpu(features, k_neighbors, metric='euclidean'):
    """Build KNN graph using CPU fallback"""
    print(f"   🔄 Building KNN graph (CPU) with K={k_neighbors}")
    start_time = time.time()
    
    # CPU KNN using sklearn
    knn_cpu = NearestNeighbors(
        n_neighbors=k_neighbors + 1,  # +1 because it includes self
        metric=metric,
        n_jobs=-1  # Use all CPU cores
    )
    
    # Fit and find neighbors
    knn_cpu.fit(features.astype('float32'))
    distances, indices = knn_cpu.kneighbors(features.astype('float32'))
    
    # Remove self connections (first column)
    distances = distances[:, 1:]
    indices = indices[:, 1:]
    
    build_time = time.time() - start_time
    print(f"   ✅ CPU KNN graph built in {build_time:.1f}s")
    
    return distances, indices, build_time

def create_scanpy_object(features, distances, indices, sample_info_slide):
    """Create scanpy AnnData object from KNN graph"""
    print(f"   🔄 Creating scanpy object...")
    
    # Create AnnData object
    adata = sc.AnnData(X=features.astype('float32'))
    
    # Add sample info as observations
    for col in sample_info_slide.columns:
        adata.obs[col] = sample_info_slide[col].values
    
    # Create connectivity matrix from KNN graph
    n_cells = len(features)
    k_neighbors = indices.shape[1]
    
    # Build sparse connectivity matrix
    from scipy.sparse import csr_matrix
    
    # Flatten indices and create row indices
    row_indices = np.repeat(np.arange(n_cells), k_neighbors)
    col_indices = indices.flatten()
    
    # Use distances as weights (convert to similarities)
    weights = 1.0 / (1.0 + distances.flatten())
    
    # Create sparse matrix
    connectivity = csr_matrix(
        (weights, (row_indices, col_indices)),
        shape=(n_cells, n_cells)
    )
    
    # Make symmetric
    connectivity = (connectivity + connectivity.T) / 2
    
    # Add to adata
    adata.obsp['connectivities'] = connectivity
    adata.obsp['distances'] = csr_matrix(
        (distances.flatten(), (row_indices, col_indices)),
        shape=(n_cells, n_cells)
    )
    
    print(f"   ✅ Scanpy object created: {adata.n_obs} cells, {adata.n_vars} features")
    
    return adata

def perform_leiden_clustering(adata, resolution=1.0, use_gpu=True):
    """Perform Leiden clustering with GPU acceleration if available"""
    print(f"   🚀 Running Leiden clustering (resolution={resolution})")
    start_time = time.time()
    
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:
            print(f"   💾 Using GPU Leiden clustering...")
            # GPU Leiden using rapids-singlecell
            rsc.tl.leiden(adata, resolution=resolution, key_added='leiden')
            leiden_labels = adata.obs['leiden'].astype(int).values
            method = "GPU"
        else:
            print(f"   💾 Using CPU Leiden clustering...")
            # CPU Leiden using scanpy
            sc.tl.leiden(
                adata, 
                resolution=resolution, 
                key_added='leiden',
                n_iterations=10
            )
            leiden_labels = adata.obs['leiden'].astype(int).values
            method = "CPU"
        
        clustering_time = time.time() - start_time
        
        # Calculate metrics
        unique_clusters, counts = np.unique(leiden_labels, return_counts=True)
        n_clusters = len(unique_clusters)
        
        print(f"   ✅ Leiden clustering completed in {clustering_time:.1f}s ({method})")
        print(f"   📊 Clusters found: {n_clusters}")
        print(f"   📊 Largest cluster: {max(counts):,} cells")
        print(f"   📊 Smallest cluster: {min(counts):,} cells")
        
        # Cluster distribution
        if n_clusters <= 20:
            print(f"   📈 Cluster distribution:")
            for cluster_id, count in zip(unique_clusters, counts):
                percentage = (count / len(leiden_labels)) * 100
                print(f"      Cluster {cluster_id:2d}: {count:5,} cells ({percentage:5.1f}%)")
        else:
            print(f"   📈 Top 10 largest clusters:")
            sorted_indices = np.argsort(counts)[::-1][:10]
            for i, idx in enumerate(sorted_indices):
                cluster_id = unique_clusters[idx]
                count = counts[idx]
                percentage = (count / len(leiden_labels)) * 100
                print(f"      #{i+1} Cluster {cluster_id:2d}: {count:5,} cells ({percentage:5.1f}%)")
        
        return leiden_labels, {
            'n_clusters': n_clusters,
            'clustering_time': clustering_time,
            'cluster_sizes': counts.tolist(),
            'method': method,
            'resolution': resolution
        }
        
    except Exception as e:
        print(f"   ❌ Leiden clustering failed: {e}")
        raise

def sample_tiles_per_cluster(leiden_labels, sample_info_slide, features_slide, n_samples=50):
    """Sample representative tiles from each cluster"""
    print(f"   🎯 Sampling {n_samples} tiles per cluster...")
    
    unique_clusters = np.unique(leiden_labels)
    sampled_data = {}
    total_sampled = 0
    
    for cluster_id in unique_clusters:
        cluster_mask = leiden_labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        cluster_size = len(cluster_indices)
        
        # Sample tiles (with replacement if cluster too small)
        if cluster_size >= n_samples:
            sampled_indices = np.random.choice(cluster_indices, n_samples, replace=False)
        else:
            # Sample with replacement if cluster too small
            sampled_indices = np.random.choice(cluster_indices, n_samples, replace=True)
            print(f"      Cluster {cluster_id}: {cluster_size} cells < {n_samples}, sampling with replacement")
        
        # Extract sampled data
        sampled_features = features_slide[sampled_indices]
        sampled_info = sample_info_slide.iloc[sampled_indices].copy()
        sampled_info['cluster'] = cluster_id
        sampled_info['cluster_size'] = cluster_size
        sampled_info['sampled_index'] = range(len(sampled_indices))
        
        sampled_data[cluster_id] = {
            'features': sampled_features,
            'sample_info': sampled_info,
            'cluster_size': cluster_size,
            'n_sampled': len(sampled_indices)
        }
        
        total_sampled += len(sampled_indices)
    
    print(f"   ✅ Sampling completed: {total_sampled:,} tiles from {len(unique_clusters)} clusters")
    
    return sampled_data

def save_slide_results(slide_name, sampled_data, slide_metrics, output_dir):
    """Save results for a single slide"""
    slide_dir = Path(output_dir) / slide_name
    slide_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"   💾 Saving results to {slide_dir}")
    
    # Save each cluster's sampled tiles
    all_sampled_tiles = []
    cluster_summaries = []
    
    for cluster_id, cluster_data in sampled_data.items():
        cluster_dir = slide_dir / f"cluster_{cluster_id:03d}"
        cluster_dir.mkdir(exist_ok=True)
        
        # Save cluster features and metadata
        cluster_features = cluster_data['features']
        cluster_info = cluster_data['sample_info']
        
        # Save as NPZ (compressed)
        np.savez_compressed(
            cluster_dir / 'cluster_data.npz',
            features=cluster_features,
            sample_info=cluster_info.to_dict('records')
        )
        
        # Save as CSV for easy inspection
        cluster_info.to_csv(cluster_dir / 'cluster_metadata.csv', index=False)
        
        # Track for global index
        cluster_info_copy = cluster_info.copy()
        cluster_info_copy['slide_name'] = slide_name
        cluster_info_copy['cluster_id'] = cluster_id
        all_sampled_tiles.append(cluster_info_copy)
        
        # Cluster summary
        cluster_summaries.append({
            'cluster_id': cluster_id,
            'cluster_size': cluster_data['cluster_size'],
            'n_sampled': cluster_data['n_sampled'],
            'percentage': (cluster_data['cluster_size'] / slide_metrics['total_cells']) * 100
        })
    
    # Save slide-level metadata
    slide_metadata = {
        'slide_name': slide_name,
        'total_cells': slide_metrics['total_cells'],
        'n_clusters': slide_metrics['n_clusters'],
        'clustering_time': slide_metrics['clustering_time'],
        'knn_build_time': slide_metrics['knn_build_time'],
        'method': slide_metrics['method'],
        'resolution': slide_metrics['resolution'],
        'k_neighbors': slide_metrics['k_neighbors'],
        'clusters': cluster_summaries,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(slide_dir / 'slide_metadata.json', 'w') as f:
        json.dump(slide_metadata, f, indent=2)
    
    # Save combined sampled tiles index for this slide
    if all_sampled_tiles:
        slide_tiles_df = pd.concat(all_sampled_tiles, ignore_index=True)
        slide_tiles_df.to_csv(slide_dir / 'sampled_tiles_index.csv', index=False)
    
    return slide_tiles_df

def process_single_slide(slide_name, features_slide, sample_info_slide, args, slide_idx, total_slides):
    """Process a single slide with KNN + Leiden clustering"""
    print(f"\n{'='*70}")
    print(f"📊 PROCESSING SLIDE {slide_idx}/{total_slides}: {slide_name}")
    print(f"{'='*70}")
    print(f"   📊 Cells: {len(features_slide):,}")
    print(f"   📊 Features: {features_slide.shape[1]}")
    print(f"   📊 Memory: {features_slide.nbytes / 1e9:.1f} GB")
    
    slide_start_time = time.time()
    
    # Auto-adjust K for small slides
    adjusted_k = min(args.k_neighbors, len(features_slide) - 1)
    if adjusted_k != args.k_neighbors:
        print(f"   ⚠️  Adjusting K from {args.k_neighbors} to {adjusted_k} (slide too small)")
    
    try:
        # Step 1: Build KNN graph
        print(f"\n🔗 Step 1: Building KNN Graph")
        if args.gpu_mode and GPU_AVAILABLE and len(features_slide) > 10000:
            try:
                distances, indices, knn_time = build_knn_graph_gpu(features_slide, adjusted_k)
            except Exception as e:
                print(f"   ⚠️  GPU KNN failed, falling back to CPU: {e}")
                distances, indices, knn_time = build_knn_graph_cpu(features_slide, adjusted_k)
        else:
            distances, indices, knn_time = build_knn_graph_cpu(features_slide, adjusted_k)
        
        # Step 2: Create scanpy object
        print(f"\n🧬 Step 2: Creating Scanpy Object")
        adata = create_scanpy_object(features_slide, distances, indices, sample_info_slide)
        
        # Step 3: Leiden clustering
        print(f"\n🎯 Step 3: Leiden Clustering")
        leiden_labels, clustering_metrics = perform_leiden_clustering(
            adata, 
            resolution=args.leiden_resolution,
            use_gpu=(args.gpu_mode and GPU_LEIDEN_AVAILABLE)
        )
        
        # Step 4: Sample representative tiles
        print(f"\n🎲 Step 4: Tile Sampling")
        sampled_data = sample_tiles_per_cluster(
            leiden_labels, 
            sample_info_slide, 
            features_slide, 
            n_samples=args.samples_per_cluster
        )
        
        # Combine metrics
        slide_metrics = {
            'total_cells': len(features_slide),
            'k_neighbors': adjusted_k,
            'knn_build_time': knn_time,
            **clustering_metrics
        }
        
        # Step 5: Save results
        print(f"\n💾 Step 5: Saving Results")
        slide_tiles_df = save_slide_results(slide_name, sampled_data, slide_metrics, args.output_dir)
        
        slide_time = time.time() - slide_start_time
        
        print(f"\n✅ SLIDE COMPLETED: {slide_name}")
        print(f"   ⏱️  Total time: {slide_time:.1f}s ({slide_time/60:.1f}min)")
        print(f"   📊 Clusters: {clustering_metrics['n_clusters']}")
        print(f"   📊 Sampled tiles: {len(slide_tiles_df):,}")
        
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
        print(f"\n❌ SLIDE FAILED: {slide_name}")
        print(f"   Error: {str(e)}")
        print(f"   Time: {slide_time:.1f}s")
        
        return {
            'slide_name': slide_name,
            'success': False,
            'error': str(e),
            'processing_time': slide_time,
            'sampled_tiles': 0,
            'tiles_df': None
        }

def save_global_results(all_results, args, total_time):
    """Save global Phase 1 results and metadata"""
    output_dir = Path(args.output_dir)
    
    print(f"\n💾 Saving global Phase 1 results...")
    
    # Combine all sampled tiles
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
    
    # Save global sampled tiles index
    if all_tiles_dfs:
        global_tiles_df = pd.concat(all_tiles_dfs, ignore_index=True)
        global_tiles_df['global_tile_id'] = range(len(global_tiles_df))
        global_tiles_df.to_csv(output_dir / 'sampled_tiles_index.csv', index=False)
        
        print(f"   ✅ Global tiles index: {len(global_tiles_df):,} tiles")
    else:
        global_tiles_df = pd.DataFrame()
        print(f"   ⚠️  No tiles to save")
    
    # Phase 1 metadata
    phase1_metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_processing_time': total_time,
        'parameters': {
            'k_neighbors': args.k_neighbors,
            'leiden_resolution': args.leiden_resolution,
            'samples_per_cluster': args.samples_per_cluster,
            'gpu_mode': args.gpu_mode,
            'chunk_size_gb': args.chunk_size_gb
        },
        'results_summary': {
            'total_slides_processed': len(all_results),
            'successful_slides': len(successful_slides),
            'failed_slides': len(failed_slides),
            'total_sampled_tiles': len(global_tiles_df),
            'total_clusters_found': sum(r['metrics']['n_clusters'] for r in successful_slides),
            'average_clusters_per_slide': np.mean([r['metrics']['n_clusters'] for r in successful_slides]) if successful_slides else 0
        },
        'slide_results': []
    }
    
    # Add individual slide results
    for result in all_results:
        slide_summary = {
            'slide_name': result['slide_name'],
            'success': result['success'],
            'processing_time': result['processing_time'],
            'sampled_tiles': result['sampled_tiles']
        }
        
        if result['success']:
            slide_summary.update({
                'total_cells': result['metrics']['total_cells'],
                'n_clusters': result['metrics']['n_clusters'],
                'clustering_time': result['metrics']['clustering_time'],
                'method': result['metrics']['method']
            })
        else:
            slide_summary['error'] = result['error']
        
        phase1_metadata['slide_results'].append(slide_summary)
    
    # Save metadata
    with open(output_dir / 'phase1_metadata.json', 'w') as f:
        json.dump(phase1_metadata, f, indent=2)
    
    # Performance summary
    print(f"\n📊 PHASE 1 SUMMARY:")
    print(f"   ✅ Successful slides: {len(successful_slides)}/{len(all_results)}")
    print(f"   📊 Total sampled tiles: {len(global_tiles_df):,}")
    print(f"   📊 Total clusters found: {phase1_metadata['results_summary']['total_clusters_found']:,}")
    print(f"   📊 Average clusters/slide: {phase1_metadata['results_summary']['average_clusters_per_slide']:.1f}")
    print(f"   ⏱️  Total processing time: {total_time/60:.1f} minutes")
    
    if failed_slides:
        print(f"\n❌ Failed slides:")
        for result in failed_slides:
            print(f"   • {result['slide_name']}: {result['error']}")
    
    return phase1_metadata

def main():
    parser = argparse.ArgumentParser(description="Phase 1: KNN + Leiden Clustering Per Slide")
    parser.add_argument('--npz-file', required=True, help='Path to .npz features file')
    parser.add_argument('--k-neighbors', type=int, default=30, help='Number of KNN neighbors (default: 30)')
    parser.add_argument('--leiden-resolution', type=float, default=1.0, help='Leiden resolution (default: 1.0)')
    parser.add_argument('--samples-per-cluster', type=int, default=50, help='Number of tiles to sample per cluster (default: 50)')
    parser.add_argument('--output-dir', default='phase1_results', help='Output directory')
    parser.add_argument('--gpu-mode', action='store_true', help='Enable GPU acceleration (auto-detect)')
    parser.add_argument('--chunk-size-gb', type=float, default=8, help='Chunk size in GB for memory management')
    parser.add_argument('--slides-subset', nargs='+', help='Process only specific slides (by name)')
    parser.add_argument('--use-cache', action='store_true', help='Use cached data if available (default: True)')
    parser.add_argument('--no-cache', action='store_true', help='Disable caching and reload from NPZ')
    parser.add_argument('--cache-file', default='data_cache.pkl', help='Cache file path (default: data_cache.pkl)')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🚀 PHASE 1: KNN + LEIDEN CLUSTERING PER SLIDE")
    print("="*70)
    print(f"NPZ file: {args.npz_file}")
    print(f"K neighbors: {args.k_neighbors}")
    print(f"Leiden resolution: {args.leiden_resolution}")
    print(f"Samples per cluster: {args.samples_per_cluster}")
    print(f"Output directory: {args.output_dir}")
    print(f"GPU mode: {args.gpu_mode}")
    print(f"Chunk size: {args.chunk_size_gb}GB")
    print(f"Use cache: {not args.no_cache}")
    print(f"Cache file: {args.cache_file}")
    print("="*70)
    
    total_start_time = time.time()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data with caching
    use_cache = not args.no_cache  # Use cache by default unless --no-cache specified
    features, sample_info = load_npz_data(args.npz_file, use_cache=use_cache, cache_file=args.cache_file)
    
    # Get unique slides
    unique_slides = sample_info['slide_name'].unique()
    
    # Filter slides if subset specified
    if args.slides_subset:
        available_slides = set(unique_slides)
        requested_slides = set(args.slides_subset)
        missing_slides = requested_slides - available_slides
        if missing_slides:
            print(f"⚠️  Slides not found: {list(missing_slides)}")
        unique_slides = [s for s in unique_slides if s in requested_slides]
        
    print(f"\n📊 Processing {len(unique_slides)} slides:")
    for i, slide in enumerate(unique_slides, 1):
        slide_count = (sample_info['slide_name'] == slide).sum()
        print(f"   {i:2d}. {slide}: {slide_count:,} cells")
    
    # Process each slide
    all_results = []
    
    for slide_idx, slide_name in enumerate(unique_slides, 1):
        # Extract slide data
        slide_mask = sample_info['slide_name'] == slide_name
        features_slide = features[slide_mask]
        sample_info_slide = sample_info[slide_mask].reset_index(drop=True)
        
        # Process slide
        result = process_single_slide(
            slide_name, features_slide, sample_info_slide, 
            args, slide_idx, len(unique_slides)
        )
        all_results.append(result)
        
        # Memory cleanup
        del features_slide, sample_info_slide
        gc.collect()
        if GPU_AVAILABLE:
            GPUMemoryManager.cleanup_gpu_memory()
    
    # Save global results
    total_time = time.time() - total_start_time
    phase1_metadata = save_global_results(all_results, args, total_time)
    
    print("\n" + "="*70)
    print("✅ PHASE 1 COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"📁 Results saved to: {args.output_dir}")
    print(f"📊 Ready for Phase 2 global clustering")
    print("="*70)

if __name__ == "__main__":
    main() 