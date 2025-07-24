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

def extract_diagnostic_category(diagnostic_name):
    """
    Extract diagnostic category from diagnostic name
    Cancer100 → "Cancer"
    NoCancer200 → "NoCancer"
    """
    if diagnostic_name.startswith('Cancer'):
        return 'Cancer'
    elif diagnostic_name.startswith('NoCancer'):
        return 'NoCancer'
    else:
        return 'Unknown'

def extract_diagnostic_subtype(diagnostic_name):
    """
    Extract diagnostic subtype from diagnostic name
    Cancer100 → "100"
    NoCancer200 → "200"
    """
    import re
    match = re.search(r'(\d+)$', diagnostic_name)
    return match.group(1) if match else 'Unknown'

def load_csv_features_hierarchical(features_dir, use_cache=True, cache_file="hierarchical_cache.pkl", 
                                 diagnostics_filter=None, slides_filter=None):
    """
    Load features from hierarchical CSV structure with diagnostic metadata
    
    Structure:
        features_dir/
        ├── diagnostic1/*.csv
        ├── diagnostic2/*.csv
        └── ...
    
    Returns:
        features: np.array (N_total_cells, feature_dim)
        sample_info: pd.DataFrame with slide_name, diagnostic, diagnostic_category, etc.
    """
    
    # Try loading from cache first
    if use_cache:
        cache_result = load_hierarchical_cache(cache_file, features_dir, diagnostics_filter, slides_filter)
        if cache_result is not None:
            return cache_result
        print(f"📂 No suitable cache found, loading from CSV directory: {features_dir}")
    else:
        print(f"📂 Loading data from {features_dir} (cache disabled)")
    
    features_path = Path(features_dir)
    if not features_path.exists():
        print(f"❌ Directory not found: {features_dir}")
        sys.exit(1)
    
    start_time = time.time()
    
    print(f"📂 Scanning features directory: {features_dir}")
    
    # 1. Scanner récursivement features_dir
    csv_files = []
    diagnostic_stats = defaultdict(lambda: {'slides': 0, 'files': []})
    
    for diagnostic_dir in features_path.iterdir():
        if diagnostic_dir.is_dir():
            diagnostic_name = diagnostic_dir.name  # Cancer100, NoCancer200, etc.
            
            # Filter diagnostics if specified
            if diagnostics_filter and diagnostic_name not in diagnostics_filter:
                continue
            
            for csv_file in diagnostic_dir.glob("*.csv"):
                slide_name = csv_file.stem  # Use full filename without extension as slide_name
                
                # Filter slides if specified
                if slides_filter and slide_name not in slides_filter:
                    continue
                
                csv_files.append({
                    'path': csv_file,
                    'slide_name': slide_name,
                    'diagnostic': diagnostic_name,
                    'diagnostic_category': extract_diagnostic_category(diagnostic_name),
                    'diagnostic_subtype': extract_diagnostic_subtype(diagnostic_name)
                })
                
                diagnostic_stats[diagnostic_name]['slides'] += 1
                diagnostic_stats[diagnostic_name]['files'].append(csv_file)
    
    if not csv_files:
        print(f"❌ No CSV files found in {features_dir}")
        if diagnostics_filter:
            print(f"   Diagnostic filter: {diagnostics_filter}")
        if slides_filter:
            print(f"   Slides filter: {slides_filter}")
        sys.exit(1)
    
    # Display scan results
    print(f"   Found diagnostic directories:")
    total_files = 0
    for diag_name, stats in diagnostic_stats.items():
        print(f"     • {diag_name}: {stats['slides']} slides")
        total_files += stats['slides']
    print(f"   Total: {total_files} slides across {len(diagnostic_stats)} diagnostics")
    
    # 2. Chargement parallèle avec métadonnées enrichies
    print(f"\n🔄 Loading {len(csv_files)} CSV files...")
    all_features = []
    all_sample_info = []
    total_cells = 0
    
    for file_idx, csv_info in enumerate(csv_files, 1):
        print(f"   [{file_idx}/{len(csv_files)}] {csv_info['diagnostic']}/{csv_info['slide_name']}.csv", end="")
        
        try:
            df = pd.read_csv(csv_info['path'])
            
            # Séparer features et filename
            feature_cols = [col for col in df.columns if col.startswith('dim_')]
            if not feature_cols:
                print(f" - ❌ No feature columns (dim_*) found")
                continue
            
            features = df[feature_cols].values.astype('float32')
            
            # Vérifier la colonne filename
            if 'filename' not in df.columns:
                print(f" - ⚠️  No 'filename' column, using index")
                filenames = [f"{csv_info['slide_name']}_tile_{i:06d}" for i in range(len(df))]
            else:
                filenames = df['filename'].values
            
            # Créer sample_info enrichi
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
            
            print(f": {len(features):,} cells")
            
        except Exception as e:
            print(f" - ❌ Failed to load: {e}")
            continue
    
    if not all_features:
        print(f"❌ No valid features loaded")
        sys.exit(1)
    
    # Combine all data
    print(f"\n🔗 Combining data from {len(all_features)} files...")
    combined_features = np.vstack(all_features)
    combined_sample_info = pd.concat(all_sample_info, ignore_index=True)
    
    load_time = time.time() - start_time
    
    print(f"✅ Hierarchical CSV data loaded successfully in {load_time:.1f}s")
    print(f"   📊 Shape: {combined_features.shape}")
    print(f"   📊 Total cells: {len(combined_features):,}")
    print(f"   📊 Features: {combined_features.shape[1]}")
    print(f"   📊 Data size: {combined_features.nbytes / 1e9:.1f} GB")
    print(f"   📊 Data type: {combined_features.dtype}")
    
    # Display diagnostic distribution
    print(f"\n📊 Diagnostic distribution:")
    diagnostic_counts = combined_sample_info['diagnostic'].value_counts()
    for diagnostic, count in diagnostic_counts.items():
        category = combined_sample_info[combined_sample_info['diagnostic'] == diagnostic]['diagnostic_category'].iloc[0]
        subtype = combined_sample_info[combined_sample_info['diagnostic'] == diagnostic]['diagnostic_subtype'].iloc[0]
        slides = combined_sample_info[combined_sample_info['diagnostic'] == diagnostic]['slide_name'].nunique()
        print(f"   {diagnostic} ({category}-{subtype}): {count:,} cells from {slides} slides")
    
    # Display slide distribution
    slide_counts = combined_sample_info['slide_name'].value_counts()
    print(f"\n📊 Slide distribution (top 10):")
    for slide, count in slide_counts.head(10).items():
        diagnostic = combined_sample_info[combined_sample_info['slide_name'] == slide]['diagnostic'].iloc[0]
        print(f"   {slide} ({diagnostic}): {count:,} cells")
    if len(slide_counts) > 10:
        print(f"   ... and {len(slide_counts) - 10} more slides")
    
    # Save to cache for next time (if enabled)
    if use_cache:
        save_hierarchical_cache(combined_features, combined_sample_info, features_dir, 
                              diagnostics_filter, slides_filter, cache_file)
    
    return combined_features, combined_sample_info

def save_hierarchical_cache(features, sample_info, features_dir, diagnostics_filter, slides_filter, cache_file="hierarchical_cache.pkl"):
    """Save hierarchical data to cache with metadata for validation"""
    print(f"💾 Saving hierarchical cache to {cache_file}...")
    start_time = time.time()
    
    cache_data = {
        'features': features,
        'sample_info': sample_info,
        'features_dir': str(features_dir),
        'diagnostics_filter': diagnostics_filter,
        'slides_filter': slides_filter,
        'timestamp': time.time(),
        'shape': features.shape,
        'size_gb': features.nbytes / 1e9,
        'n_diagnostics': sample_info['diagnostic'].nunique(),
        'n_slides': sample_info['slide_name'].nunique()
    }
    
    with open(cache_file, 'wb') as f:
        pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    cache_time = time.time() - start_time
    print(f"✅ Hierarchical cache saved in {cache_time:.1f}s")
    print(f"   📁 Cache file size: {Path(cache_file).stat().st_size / 1e9:.1f} GB")

def load_hierarchical_cache(cache_file, features_dir, diagnostics_filter, slides_filter):
    """Load hierarchical data from cache if compatible"""
    if not Path(cache_file).exists():
        return None
    
    try:
        with open(cache_file, 'rb') as f:
            cache_data = pickle.load(f)
        
        # Validate cache compatibility
        if (cache_data['features_dir'] != str(features_dir) or
            cache_data['diagnostics_filter'] != diagnostics_filter or
            cache_data['slides_filter'] != slides_filter):
            print(f"📂 Cache parameters don't match, reloading...")
            return None
        
        print(f"📂 Loading data from hierarchical cache: {cache_file}")
        start_time = time.time()
        
        features = cache_data['features']
        sample_info = cache_data['sample_info']
        
        load_time = time.time() - start_time
        
        print(f"✅ Data loaded from hierarchical cache in {load_time:.1f}s")
        print(f"   📊 Shape: {cache_data['shape']}")
        print(f"   📊 Total cells: {cache_data['shape'][0]:,}")
        print(f"   📊 Features: {cache_data['shape'][1]}")
        print(f"   📊 Data size: {cache_data['size_gb']:.1f} GB")
        print(f"   📊 Diagnostics: {cache_data['n_diagnostics']}")
        print(f"   📊 Slides: {cache_data['n_slides']}")
        print(f"   📊 Cache created: {time.ctime(cache_data['timestamp'])}")
        
        return features, sample_info
        
    except Exception as e:
        print(f"⚠️  Failed to load cache: {e}")
        return None

def load_npz_data(npz_path, use_cache=True, cache_file="data_cache.pkl"):
    """Load features from .npz file with structure validation and caching (LEGACY)"""
    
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
    
    print(f"✅ NPZ data loaded successfully in {load_time:.1f}s")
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

def create_scanpy_object(features, sample_info_slide, k_neighbors, use_gpu=True):
    """Create scanpy AnnData object and compute neighbors properly"""
    print(f"   🔄 Creating scanpy object...")
    
    # Create AnnData object
    adata = sc.AnnData(X=features.astype('float32'))
    
    # Add sample info as observations
    for col in sample_info_slide.columns:
        adata.obs[col] = sample_info_slide[col].values
    
    print(f"   ✅ Scanpy object created: {adata.n_obs} cells, {adata.n_vars} features")
    
    # Compute neighbors using GPU if available
    print(f"   🔗 Computing neighbors graph (K={k_neighbors})...")
    start_time = time.time()
    
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:  # GPU_LEIDEN_AVAILABLE means rapids-singlecell works
            print(f"   🚀 Using GPU neighbors computation...")
            import rapids_singlecell as rsc
            rsc.pp.neighbors(
                adata,
                n_neighbors=k_neighbors,
                metric='euclidean'
            )
            method = "GPU"
        else:
            print(f"   💾 Using CPU neighbors computation...")
            sc.pp.neighbors(
                adata,
                n_neighbors=k_neighbors,
                method='umap',
                metric='euclidean',
                copy=False
            )
            method = "CPU"
        
        neighbors_time = time.time() - start_time
        print(f"   ✅ Neighbors computed in {neighbors_time:.1f}s ({method})")
        
    except Exception as e:
        print(f"   ⚠️  GPU neighbors failed, falling back to CPU: {e}")
        sc.pp.neighbors(
            adata,
            n_neighbors=k_neighbors,
            method='umap',
            metric='euclidean',
            copy=False
        )
        neighbors_time = time.time() - start_time
        print(f"   ✅ CPU neighbors computed in {neighbors_time:.1f}s")
    
    return adata

def perform_leiden_clustering(adata, resolution=1.0, use_gpu=True):
    """Perform Leiden clustering with GPU acceleration if available"""
    n_cells = adata.n_obs
    
    print(f"   🚀 Running Leiden clustering (resolution={resolution:.1f})")
    start_time = time.time()
    
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:
            print(f"   🚀 Using GPU Leiden clustering...")
            # GPU Leiden using rapids-singlecell
            rsc.tl.leiden(adata, resolution=resolution, key_added='leiden')
            leiden_labels = adata.obs['leiden'].astype(int).values
            method = "GPU"
        else:
            if n_cells > 50000:
                print(f"   💾 Using CPU Leiden clustering (large dataset)...")
            else:
                print(f"   💾 Using CPU Leiden clustering...")
            
            # CPU Leiden using scanpy
            sc.tl.leiden(
                adata, 
                resolution=resolution, 
                key_added='leiden',
                n_iterations=10,
                use_weights=True  # Use edge weights for better clustering
            )
            leiden_labels = adata.obs['leiden'].astype(int).values
            method = f"CPU_large" if n_cells > 50000 else "CPU"
        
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
    
    # Extract diagnostic metadata if available
    diagnostic_metadata = {}
    if all_sampled_tiles and len(all_sampled_tiles) > 0:
        first_tile_info = all_sampled_tiles[0]
        if 'diagnostic' in first_tile_info.columns:
            diagnostic_metadata = {
                'diagnostic': first_tile_info['diagnostic'].iloc[0],
                'diagnostic_category': first_tile_info['diagnostic_category'].iloc[0],
                'diagnostic_subtype': first_tile_info['diagnostic_subtype'].iloc[0]
            }
    
    # Save slide-level metadata
    slide_metadata = {
        'slide_name': slide_name,
        'total_cells': slide_metrics['total_cells'],
        'n_clusters': slide_metrics['n_clusters'],
        'clustering_time': slide_metrics['clustering_time'],
        'neighbors_build_time': slide_metrics.get('neighbors_build_time', 0),
        'method': slide_metrics['method'],
        'resolution': slide_metrics['resolution'],
        'k_neighbors': slide_metrics['k_neighbors'],
        'clusters': cluster_summaries,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        **diagnostic_metadata  # Add diagnostic info if available
    }
    
    # Convert numpy types to JSON serializable types
    def convert_numpy_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        return obj
    
    slide_metadata_clean = convert_numpy_types(slide_metadata)
    
    with open(slide_dir / 'slide_metadata.json', 'w') as f:
        json.dump(slide_metadata_clean, f, indent=2)
    
    # Save combined sampled tiles index for this slide
    if all_sampled_tiles:
        slide_tiles_df = pd.concat(all_sampled_tiles, ignore_index=True)
        slide_tiles_df.to_csv(slide_dir / 'sampled_tiles_index.csv', index=False)
    
    return slide_tiles_df

def scan_csv_files(features_dir, diagnostics_filter=None, slides_filter=None):
    """Scan CSV files without loading data - streaming mode"""
    print(f"📂 Scanning CSV files for streaming processing...")
    
    features_path = Path(features_dir)
    if not features_path.exists():
        print(f"❌ Directory not found: {features_dir}")
        sys.exit(1)
    
    csv_files = []
    diagnostic_stats = defaultdict(lambda: {'slides': 0, 'files': []})
    
    for diagnostic_dir in features_path.iterdir():
        if diagnostic_dir.is_dir():
            diagnostic_name = diagnostic_dir.name
            
            # Filter diagnostics if specified
            if diagnostics_filter and diagnostic_name not in diagnostics_filter:
                continue
            
            for csv_file in diagnostic_dir.glob("*.csv"):
                slide_name = csv_file.stem
                
                # Filter slides if specified
                if slides_filter and slide_name not in slides_filter:
                    continue
                
                csv_files.append({
                    'path': csv_file,
                    'slide_name': slide_name,
                    'diagnostic': diagnostic_name,
                    'diagnostic_category': extract_diagnostic_category(diagnostic_name),
                    'diagnostic_subtype': extract_diagnostic_subtype(diagnostic_name)
                })
                
                diagnostic_stats[diagnostic_name]['slides'] += 1
                diagnostic_stats[diagnostic_name]['files'].append(csv_file)
    
    if not csv_files:
        print(f"❌ No CSV files found matching filters")
        sys.exit(1)
    
    # Display scan results
    print(f"   Found diagnostic directories:")
    total_files = 0
    for diag_name, stats in diagnostic_stats.items():
        print(f"     • {diag_name}: {stats['slides']} slides")
        total_files += stats['slides']
    print(f"   Total slides to process: {total_files}")
    
    return csv_files

def load_single_slide_csv(csv_info):
    """Load a single CSV slide efficiently"""
    try:
        df = pd.read_csv(csv_info['path'])
        
        # Separate features and filename
        feature_cols = [col for col in df.columns if col.startswith('dim_')]
        if not feature_cols:
            print(f"❌ No feature columns (dim_*) found in {csv_info['slide_name']}")
            return None, None
        
        features = df[feature_cols].values.astype('float32')
        
        # Check filename column
        if 'filename' not in df.columns:
            filenames = [f"{csv_info['slide_name']}_tile_{i:06d}" for i in range(len(df))]
        else:
            filenames = df['filename'].values
        
        # Create sample_info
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
        print(f"❌ Failed to load {csv_info['slide_name']}: {e}")
        return None, None

def process_slides_streaming(args):
    """Process slides one by one in streaming mode - memory efficient"""
    
    # Step 1: Scan all CSV files (fast, no loading)
    csv_files = scan_csv_files(
        args.features_dir,
        diagnostics_filter=args.diagnostics,
        slides_filter=args.slides_subset
    )
    
    print(f"\n📊 Processing {len(csv_files)} slides in streaming mode:")
    for i, csv_info in enumerate(csv_files[:10], 1):  # Show first 10
        print(f"   {i:2d}. {csv_info['slide_name']} ({csv_info['diagnostic']})")
    if len(csv_files) > 10:
        print(f"   ... and {len(csv_files) - 10} more slides")
    
    # Step 2: Process each slide individually
    all_results = []
    
    for slide_idx, csv_info in enumerate(csv_files, 1):
        print(f"\n🔄 Loading slide {slide_idx}/{len(csv_files)}: {csv_info['slide_name']}")
        
        # Load only this slide's data
        features_slide, sample_info_slide = load_single_slide_csv(csv_info)
        
        if features_slide is None:
            # Skip failed slides
            all_results.append({
                'slide_name': csv_info['slide_name'],
                'success': False,
                'error': 'Failed to load CSV',
                'processing_time': 0,
                'sampled_tiles': 0,
                'tiles_df': None
            })
            continue
        
        print(f"   ✅ Loaded: {len(features_slide):,} cells, {features_slide.shape[1]} features")
        
        # Process this slide
        result = process_single_slide(
            csv_info['slide_name'], features_slide, sample_info_slide,
            args, slide_idx, len(csv_files)
        )
        all_results.append(result)
        
        # Aggressive memory cleanup after each slide
        del features_slide, sample_info_slide
        gc.collect()
        if GPU_AVAILABLE:
            GPUMemoryManager.cleanup_gpu_memory()
        
        # Progress update
        successful = sum(1 for r in all_results if r['success'])
        print(f"   📊 Progress: {slide_idx}/{len(csv_files)} slides processed ({successful} successful)")
    
    return all_results

def smart_subsample_slide(features_slide, sample_info_slide, max_cells, slide_name):
    """Smart subsampling for very large slides to speed up clustering"""
    n_cells = len(features_slide)
    
    if n_cells <= max_cells:
        return features_slide, sample_info_slide, 1.0
    
    # Calculate subsample ratio
    subsample_ratio = max_cells / n_cells
    
    print(f"   ⚡ Large slide detected: {n_cells:,} cells > {max_cells:,}")
    print(f"   📊 Subsampling ratio: {subsample_ratio:.3f} ({max_cells:,} cells selected)")
    
    # Stratified sampling to maintain spatial distribution
    indices = np.random.choice(n_cells, max_cells, replace=False)
    indices = np.sort(indices)  # Keep some spatial order
    
    subsampled_features = features_slide[indices]
    subsampled_info = sample_info_slide.iloc[indices].reset_index(drop=True)
    
    print(f"   ✅ Subsampled slide: {len(subsampled_features):,} cells")
    
    return subsampled_features, subsampled_info, subsample_ratio

def process_single_slide(slide_name, features_slide, sample_info_slide, args, slide_idx, total_slides):
    """Process a single slide with KNN + Leiden clustering"""
    print(f"\n{'='*70}")
    print(f"📊 PROCESSING SLIDE {slide_idx}/{total_slides}: {slide_name}")
    print(f"{'='*70}")
    print(f"   📊 Original cells: {len(features_slide):,}")
    print(f"   📊 Features: {features_slide.shape[1]}")
    print(f"   📊 Memory: {features_slide.nbytes / 1e9:.1f} GB")
    
    slide_start_time = time.time()
    
    # Smart subsampling for very large slides
    if len(features_slide) > args.max_cells_per_slide:
        features_slide, sample_info_slide, subsample_ratio = smart_subsample_slide(
            features_slide, sample_info_slide, args.max_cells_per_slide, slide_name
        )
    else:
        subsample_ratio = 1.0
    
    # Auto-adjust K for small slides
    adjusted_k = min(args.k_neighbors, len(features_slide) - 1)
    if adjusted_k != args.k_neighbors:
        print(f"   ⚠️  Adjusting K from {args.k_neighbors} to {adjusted_k} (slide too small)")
    
    try:
        # Step 1: Create scanpy object and compute neighbors
        print(f"\n🧬 Step 1: Creating Scanpy Object & Computing Neighbors")
        adata = create_scanpy_object(features_slide, sample_info_slide, adjusted_k, use_gpu=args.gpu_mode)
        
        # Step 2: Leiden clustering
        print(f"\n🎯 Step 2: Leiden Clustering")
        leiden_labels, clustering_metrics = perform_leiden_clustering(
            adata, 
            resolution=args.leiden_resolution,
            use_gpu=(args.gpu_mode and GPU_LEIDEN_AVAILABLE)
        )
        
        # Step 3: Sample representative tiles
        print(f"\n🎲 Step 3: Tile Sampling")
        sampled_data = sample_tiles_per_cluster(
            leiden_labels, 
            sample_info_slide, 
            features_slide, 
            n_samples=args.samples_per_cluster
        )
        
        # Combine metrics
        slide_metrics = {
            'total_cells': len(features_slide),
            'original_cells': int(len(features_slide) / subsample_ratio) if subsample_ratio < 1.0 else len(features_slide),
            'subsample_ratio': subsample_ratio,
            'subsampling_used': subsample_ratio < 1.0,
            'k_neighbors': adjusted_k,
            'neighbors_build_time': clustering_metrics.get('clustering_time', 0),  # Use clustering time as neighbors time
            **clustering_metrics
        }
        
        # Step 4: Save results
        print(f"\n💾 Step 4: Saving Results")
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
    
    # Calculate diagnostic statistics if available
    diagnostic_stats = {}
    if not global_tiles_df.empty and 'diagnostic' in global_tiles_df.columns:
        diagnostic_stats = {
            'diagnostic_distribution': global_tiles_df['diagnostic'].value_counts().to_dict(),
            'diagnostic_category_distribution': global_tiles_df['diagnostic_category'].value_counts().to_dict(),
            'slides_per_diagnostic': global_tiles_df.groupby('diagnostic')['slide_name'].nunique().to_dict(),
            'tiles_per_diagnostic': global_tiles_df['diagnostic'].value_counts().to_dict(),
            'unique_diagnostics': global_tiles_df['diagnostic'].nunique(),
            'unique_diagnostic_categories': global_tiles_df['diagnostic_category'].nunique()
        }
    
    # Phase 1 metadata
    phase1_metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_processing_time': total_time,
        'data_source': {
            'type': 'hierarchical_csv' if hasattr(args, 'features_dir') and args.features_dir else 'npz_legacy',
            'path': args.features_dir if hasattr(args, 'features_dir') and args.features_dir else getattr(args, 'npz_file', None),
            'diagnostics_filter': getattr(args, 'diagnostics', None),
            'slides_filter': getattr(args, 'slides_subset', None)
        },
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
            'average_clusters_per_slide': np.mean([r['metrics']['n_clusters'] for r in successful_slides]) if successful_slides else 0,
            **diagnostic_stats  # Add diagnostic statistics if available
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
    
    # Display diagnostic statistics if available
    if diagnostic_stats and 'diagnostic_distribution' in diagnostic_stats:
        print(f"\n📊 DIAGNOSTIC STATISTICS:")
        print(f"   📊 Unique diagnostics: {diagnostic_stats['unique_diagnostics']}")
        print(f"   📊 Diagnostic categories: {diagnostic_stats['unique_diagnostic_categories']}")
        print(f"\n   📈 Tiles per diagnostic:")
        for diagnostic, count in diagnostic_stats['tiles_per_diagnostic'].items():
            category = next(iter(global_tiles_df[global_tiles_df['diagnostic'] == diagnostic]['diagnostic_category']))
            slides = diagnostic_stats['slides_per_diagnostic'][diagnostic]
            print(f"      {diagnostic} ({category}): {count:,} tiles from {slides} slides")
        
        print(f"\n   📈 Category distribution:")
        for category, count in diagnostic_stats['diagnostic_category_distribution'].items():
            percentage = (count / len(global_tiles_df)) * 100
            print(f"      {category}: {count:,} tiles ({percentage:.1f}%)")
    
    if failed_slides:
        print(f"\n❌ Failed slides:")
        for result in failed_slides:
            print(f"   • {result['slide_name']}: {result['error']}")
    
    return phase1_metadata

def main():
    parser = argparse.ArgumentParser(description="Phase 1: KNN + Leiden Clustering Per Slide - Hierarchical Pipeline")
    
    # Data source arguments (mutually exclusive)
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument('--features-dir', help='Directory containing diagnostic subdirectories with CSV files (recommended)')
    data_group.add_argument('--npz-file', help='Path to .npz features file (legacy)')
    
    # Filtering arguments
    parser.add_argument('--diagnostics', nargs='+', help='Process only specific diagnostics (e.g., Cancer100 NoCancer200)')
    parser.add_argument('--slides-subset', nargs='+', help='Process only specific slides (by name)')
    
    # Clustering parameters
    parser.add_argument('--k-neighbors', type=int, default=30, help='Number of KNN neighbors (default: 30)')
    parser.add_argument('--leiden-resolution', type=float, default=1.0, help='Leiden resolution (default: 1.0)')
    parser.add_argument('--samples-per-cluster', type=int, default=50, help='Number of tiles to sample per cluster (default: 50)')
    
    # Output and performance
    parser.add_argument('--output-dir', default='phase1_results', help='Output directory')
    parser.add_argument('--gpu-mode', action='store_true', help='Enable GPU acceleration (auto-detect)')
    parser.add_argument('--chunk-size-gb', type=float, default=8, help='Chunk size in GB for memory management')
    parser.add_argument('--max-cells-per-slide', type=int, default=1000000, help='Max cells per slide for clustering (subsample if larger, default: 1000000 - effectively disabled)')
    parser.add_argument('--force-cpu-optimization', action='store_true', help='Force CPU optimization even with small datasets')
    
    # Caching arguments
    parser.add_argument('--use-cache', action='store_true', default=True, help='Use cached data if available (default: True)')
    parser.add_argument('--no-cache', action='store_true', help='Disable caching and reload from source')
    parser.add_argument('--cache-file', default='hierarchical_cache.pkl', help='Cache file path (default: hierarchical_cache.pkl)')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🚀 PHASE 1: KNN + LEIDEN CLUSTERING PER SLIDE - HIERARCHICAL PIPELINE")
    print("="*70)
    
    # Display data source
    if args.features_dir:
        print(f"🚀 CSV hierarchical mode (recommended)")
        print(f"Features directory: {args.features_dir}")
        if args.diagnostics:
            print(f"Diagnostic filter: {args.diagnostics}")
        if args.slides_subset:
            print(f"Slides filter: {args.slides_subset}")
    else:
        print(f"⚠️  NPZ mode (legacy)")
        print(f"NPZ file: {args.npz_file}")
        if args.slides_subset:
            print(f"Slides filter: {args.slides_subset}")
    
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
    
    # Stream processing mode: process each slide individually
    if args.features_dir:
        print(f"\n🚀 CSV hierarchical streaming mode...")
        all_results = process_slides_streaming(args)
    else:
        # NPZ legacy mode (load all at once)
        print(f"\n⚠️  NPZ legacy mode (load all at once)...")
        use_cache = not args.no_cache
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
        
        # Process each slide (legacy mode)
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

# ====================================================================
# USAGE EXAMPLES
# ====================================================================

"""
HIERARCHICAL CSV MODE EXAMPLES:

# 1. Process all diagnostics and slides
python lambda_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --gpu-mode

# 2. Process specific diagnostics only
python lambda_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --diagnostics Cancer100 Cancer200 \
    --gpu-mode

# 3. Process specific slides only  
python lambda_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --slides-subset 22HI050183-1-A02-1 22HI050189-1-A02-1 \
    --gpu-mode

# 4. Custom clustering parameters
python lambda_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --k-neighbors 40 \
    --leiden-resolution 0.8 \
    --samples-per-cluster 100 \
    --gpu-mode

# 5. No caching (force reload)
python lambda_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --no-cache \
    --gpu-mode

LEGACY NPZ MODE EXAMPLES:

# 1. Process NPZ file (legacy)
python lambda_KNNLeiden_clustering_per_slide.py \
    --npz-file combined_features.npz \
    --gpu-mode

# 2. NPZ with slide filtering
python lambda_KNNLeiden_clustering_per_slide.py \
    --npz-file combined_features.npz \
    --slides-subset 22HI050183-1-A02-1 22HI050189-1-A02-1 \
    --gpu-mode

EXPECTED OUTPUT STRUCTURE:

phase1_results/
├── 22HI050183-1-A02-1/            # slide_name (full identifier)
│   ├── cluster_000/
│   │   ├── cluster_data.npz      # Features + diagnostic metadata
│   │   └── cluster_metadata.csv  # CSV with diagnostic, category, subtype
│   ├── cluster_001/
│   │   └── ...
│   ├── slide_metadata.json       # Includes diagnostic info
│   └── sampled_tiles_index.csv   # All tiles with diagnostic columns
├── 22HI050189-1-A02-1/
│   └── ...
├── phase1_metadata.json          # Global metadata with diagnostic stats
└── sampled_tiles_index.csv       # Global index with diagnostic columns

DIAGNOSTIC METADATA COLUMNS:
- diagnostic: Cancer100, Cancer200, Cancer300, NoCancer100
- diagnostic_category: Cancer, NoCancer
- diagnostic_subtype: 100, 200, 300
- tile_filename: Original tile filename
- slide_name: Slide identifier (e.g., 22HI050183-1-A02-1)
""" 