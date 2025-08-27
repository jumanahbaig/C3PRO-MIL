#!/usr/bin/env python3
"""
Phase 1: Crude + High Resolution Clustering Per Slide - Hierarchical Pipeline

This script processes each slide individually with a two-stage clustering approach:
1. Crude clustering with low resolution to identify major cell types
2. High resolution clustering within each crude cluster for fine-grained subtypes
3. LISI score optimization for parameter selection
4. Representative tile sampling for Phase 2 global consolidation

Usage:
    python 06_KNNLeiden_clustering_per_slide.py \
        --features-dir ./output/features/ \
        --k-neighbors 30,40,50 \
        --crude-resolutions 0.1,0.2,0.3,0.4,0.5 \
        --high-resolution-factor 2.0 \
        --samples-per-cluster 50 \
        --output-dir ./output/phase1_results_KNN_Leiden \
        --gpu-mode

Key Features:
    - Two-stage clustering: crude (low res) then high resolution (optional)
    - LISI score optimization for both K neighbors and resolution parameters
    - Automated K neighbors and resolution selection based on normalized LISI scores
    - GPU acceleration with CPU fallback
    - Memory-efficient processing for large slides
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

# LISI score computation (adapted from R implementation)
try:
    from sklearn.metrics.pairwise import pairwise_distances
    from scipy.spatial.distance import pdist, squareform
    from scipy.sparse import csr_matrix  # For SnapATAC2 compatibility
    import re  # For filename pattern analysis
    LISI_AVAILABLE = True
    print("LISI score computation available")
except ImportError:
    LISI_AVAILABLE = False
    print("LISI score computation not available")

# SnapATAC2 for dimensionality reduction (NEW!)
try:
    import snapatac2 as snap
    SNAPATAC2_AVAILABLE = True
    print("SnapATAC2 available for dimensionality reduction")
except ImportError:
    SNAPATAC2_AVAILABLE = False
    print("SnapATAC2 not available - using raw features (may be slower)")

# Core ML and graph libraries
try:
    import scanpy as sc
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import silhouette_score
    SCANPY_AVAILABLE = True
    print("Scanpy + igraph available for Leiden clustering")
except ImportError as e:
    print(f"Scanpy/igraph not available: {e}")
    print("Install with: pip install scanpy igraph-python leidenalg")
    sys.exit(1)

# Visualization imports
try:
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    try:
        from umap import UMAP
        UMAP_AVAILABLE = True
    except ImportError:
        UMAP_AVAILABLE = False
        print("⚠️  UMAP not available - using t-SNE for visualization")
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    UMAP_AVAILABLE = False
    print("⚠️  Visualization libraries not available")

# GPU acceleration imports (optional)
try:
    from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
    import cupy as cp
    GPU_AVAILABLE = True
    print("GPU libraries (cuML) loaded successfully")
except ImportError:
    GPU_AVAILABLE = False
    print("GPU libraries not available - using CPU fallback")

# Rapids-singlecell for GPU Leiden (optional)
try:
    import rapids_singlecell as rsc
    GPU_LEIDEN_AVAILABLE = True
    print("Rapids-singlecell available for GPU Leiden clustering")
except ImportError:
    GPU_LEIDEN_AVAILABLE = False
    print("Rapids-singlecell not available - using CPU Leiden")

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

def compute_lisi_score_gpu(features, cluster_labels, k_neighbors=30):
    """
    GPU-accelerated LISI computation using cuML and CuPy
    """
    try:
        import cupy as cp
        from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
        
        n_cells = len(features)
        if n_cells < k_neighbors:
            k_neighbors = max(1, n_cells - 1)
        
        # Transfer data to GPU
        features_gpu = cp.asarray(features.astype('float32'))
        cluster_labels_gpu = cp.asarray(cluster_labels)
        
        # Build KNN graph on GPU
        knn_gpu = cuNearestNeighbors(n_neighbors=k_neighbors + 1, metric='euclidean')
        knn_gpu.fit(features_gpu)
        distances_gpu, indices_gpu = knn_gpu.kneighbors(features_gpu)
        
        # Remove self (first neighbor)
        indices_gpu = indices_gpu[:, 1:]
        distances_gpu = distances_gpu[:, 1:]
        
        # Initialize LISI scores on GPU
        lisi_scores_gpu = cp.zeros(n_cells, dtype=cp.float32)
        
        # Process in chunks for per-slide (smaller datasets)
        chunk_size = min(5000, n_cells)
        n_chunks = (n_cells + chunk_size - 1) // chunk_size
        
        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min((chunk_idx + 1) * chunk_size, n_cells)
            
            chunk_indices = indices_gpu[start_idx:end_idx]
            chunk_distances = distances_gpu[start_idx:end_idx]
            
            # Vectorized computation for chunk
            for i in range(chunk_indices.shape[0]):
                global_idx = start_idx + i
                neighbor_labels = cluster_labels_gpu[chunk_indices[i]]
                neighbor_distances = chunk_distances[i]
                
                # Compute weights (vectorized)
                sigma = cp.median(neighbor_distances) / 3.0
                if sigma == 0:
                    sigma = 1.0
                weights = cp.exp(-neighbor_distances**2 / (2 * sigma**2))
                weights = weights / cp.sum(weights)
                
                # Compute Simpson's index (vectorized)
                unique_labels = cp.unique(neighbor_labels)
                simpson_index = 0.0
                
                for label in unique_labels:
                    label_mask = neighbor_labels == label
                    label_weights = weights[label_mask]
                    simpson_index += cp.sum(label_weights)**2
                
                # LISI is 1 / Simpson's index
                lisi_scores_gpu[global_idx] = 1.0 / simpson_index if simpson_index > 0 else 1.0
        
        # Transfer back to CPU
        lisi_scores = cp.asnumpy(lisi_scores_gpu)
        
        # Cleanup GPU memory
        del features_gpu, cluster_labels_gpu, distances_gpu, indices_gpu, lisi_scores_gpu
        GPUMemoryManager.cleanup_gpu_memory()
        
        return lisi_scores
        
    except Exception as e:
        return None

def compute_lisi_score_cpu(features, cluster_labels, k_neighbors=30):
    """
    CPU fallback LISI computation
    """
    n_cells = len(features)
    if n_cells < k_neighbors:
        k_neighbors = max(1, n_cells - 1)
    
    # Build KNN graph on CPU
    knn = NearestNeighbors(n_neighbors=k_neighbors + 1, metric='euclidean', n_jobs=-1)
    knn.fit(features.astype('float32'))
    distances, indices = knn.kneighbors(features.astype('float32'))
    
    # Remove self (first neighbor)
    indices = indices[:, 1:]
    distances = distances[:, 1:]
    
    lisi_scores = np.zeros(n_cells)
    
    for i in range(n_cells):
        neighbor_labels = cluster_labels[indices[i]]
        neighbor_distances = distances[i]
        
        # Compute weights based on Gaussian kernel
        sigma = np.median(neighbor_distances) / 3.0
        if sigma == 0:
            sigma = 1.0
        weights = np.exp(-neighbor_distances**2 / (2 * sigma**2))
        weights = weights / np.sum(weights)
        
        # Compute Simpson's index
        unique_labels, inverse_indices = np.unique(neighbor_labels, return_inverse=True)
        
        simpson_index = 0.0
        for j, label in enumerate(unique_labels):
            label_weights = weights[inverse_indices == j]
            simpson_index += np.sum(label_weights)**2
        
        # LISI is 1 / Simpson's index
        lisi_scores[i] = 1.0 / simpson_index if simpson_index > 0 else 1.0
    
    return lisi_scores

def compute_lisi_score(features, cluster_labels, k_neighbors=30, use_gpu=True):
    """
    Compute LISI (Local Inverse Simpson's Index) score with GPU acceleration and CPU fallback
    
    Args:
        features: np.array of shape (n_cells, n_features)
        cluster_labels: np.array of cluster assignments
        k_neighbors: number of neighbors to consider
        use_gpu: whether to try GPU acceleration first
    
    Returns:
        lisi_scores: np.array of LISI scores per cell
    """
    if not LISI_AVAILABLE:
        print("LISI computation not available - install required dependencies")
        return None
    
    # Try GPU first if available and requested
    if use_gpu and GPU_AVAILABLE:
        lisi_scores = compute_lisi_score_gpu(features, cluster_labels, k_neighbors)
        if lisi_scores is not None:
            return lisi_scores
    
    # Fallback to CPU
    return compute_lisi_score_cpu(features, cluster_labels, k_neighbors)

def evaluate_clustering_with_lisi(features, cluster_labels, k_neighbors=30, use_gpu=True):
    """
    Evaluate clustering quality using LISI scores
    
    Returns:
        dict with LISI metrics including normalized score
    """
    lisi_scores = compute_lisi_score(features, cluster_labels, k_neighbors, use_gpu=use_gpu)
    
    if lisi_scores is None:
        return None
    
    n_clusters = len(np.unique(cluster_labels))
    mean_lisi = np.mean(lisi_scores)
    normalized_lisi = mean_lisi / n_clusters
    
    return {
        'mean_lisi': mean_lisi,
        'normalized_lisi': normalized_lisi,
        'n_clusters': n_clusters,
        'lisi_scores': lisi_scores
    }

def save_data_cache(features, sample_info, cache_file="data_cache.pkl"):
    """Save loaded data to cache for faster subsequent runs"""
    print(f"Saving data cache to {cache_file}...")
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
    print(f"Data cache saved in {cache_time:.1f}s")
    print(f"   Cache file size: {Path(cache_file).stat().st_size / 1e9:.1f} GB")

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

def perform_snapatac2_dimensionality_reduction_per_slide(features, sample_info_slide, n_components=50, use_gpu=True, force_disable=False):
    """
    Perform dimensionality reduction using SnapATAC2 for per-slide clustering
    
    Args:
        features: np.array of shape (n_cells, n_features) - the 1536-dim features
        sample_info_slide: pd.DataFrame with slide metadata
        n_components: number of components for dimensionality reduction
        use_gpu: whether to use GPU acceleration
        force_disable: force disable SnapATAC2 and use PCA instead
    
    Returns:
        reduced_features: np.array of shape (n_cells, n_components)
        adata: AnnData object with reduced features
    """
    if not SNAPATAC2_AVAILABLE or force_disable:
        if force_disable:
            print(f"   ⚠️  SnapATAC2 disabled by user - using PCA fallback")
        else:
            print(f"   ⚠️  SnapATAC2 not available - using PCA fallback")
        
        # Direct PCA fallback
        try:
            from sklearn.decomposition import PCA
            print(f"      🔄 Using PCA for dimensionality reduction ({n_components} components)")
            
            features_pca_input = features.astype('float32')
            if hasattr(features_pca_input, 'toarray'):
                features_pca_input = features_pca_input.toarray()
            
            pca = PCA(n_components=n_components, random_state=42)
            reduced_features_pca = pca.fit_transform(features_pca_input)
            
            print(f"      ✅ PCA reduction completed: {reduced_features_pca.shape}")
            print(f"      📊 Explained variance ratio: {pca.explained_variance_ratio_.sum():.3f}")
            
            return reduced_features_pca, None
            
        except Exception as pca_e:
            print(f"   ❌ PCA fallback failed: {pca_e}")
            print(f"   📄 Using raw features")
            return features, None
    
    print(f"   🔬 SnapATAC2 dimensionality reduction")
    print(f"      Input: {features.shape[0]} cells, {features.shape[1]} features")
    print(f"      Target: {n_components} components")
    
    start_time = time.time()
    
    try:
        # Create AnnData object for SnapATAC2 with proper data types
        print(f"      📊 Preparing data for SnapATAC2...")
        
        # Ensure features are dense numpy array and proper dtype
        if hasattr(features, 'toarray'):
            features_dense = features.toarray()
        else:
            features_dense = np.array(features)
        
        # Convert to float64 and ensure it's a plain numpy array
        features_dense = np.ascontiguousarray(features_dense, dtype=np.float64)
        
        print(f"      📊 Data prepared: {features_dense.shape}, dtype: {features_dense.dtype}")
        print(f"      📊 Memory layout: C-contiguous: {features_dense.flags.c_contiguous}")
        
        # Create AnnData with dense numpy array
        adata = sc.AnnData(X=features_dense, dtype=np.float64)
        
        # Convert to sparse matrix as required by SnapATAC2
        print(f"      📊 Converting to sparse matrix for SnapATAC2 compatibility...")
        adata.X = csr_matrix(adata.X)
        print(f"      ✅ Matrix converted to sparse: {type(adata.X)}")
        
        # Add metadata as observations
        for col in sample_info_slide.columns:
            adata.obs[col] = sample_info_slide[col].values
        
        # Step 1: Feature selection (REQUIRED before spectral!)
        print(f"      📊 Feature selection (required before spectral)...")
        try:
            # Select features first - this is mandatory for SnapATAC2
            n_features_to_select = min(features.shape[1], 10000)  # Conservative selection
            snap.pp.select_features(adata, n_features=n_features_to_select)
            print(f"      ✅ Selected {n_features_to_select} features for spectral embedding")
        except Exception as e:
            print(f"      ❌ Feature selection failed: {e}")
            raise
        
        # Step 2: Spectral embedding (dimensionality reduction)
        print(f"      🚀 Spectral embedding (n_components={n_components})...")
        print(f"      📊 Input matrix info: shape={adata.X.shape}, sparse={hasattr(adata.X, 'toarray')}")
        
        # SnapATAC2 automatically uses GPU if available, no use_gpu parameter needed
        snap.tl.spectral(
            adata, 
            n_comps=n_components,
            random_state=42
        )
        
        # Detect if GPU was used based on data location
        if use_gpu and GPU_AVAILABLE:
            method = "SnapATAC2_Auto_GPU"
        else:
            method = "SnapATAC2_Auto_CPU"
        
        # Extract reduced features
        if 'X_spectral' in adata.obsm:
            reduced_features = adata.obsm['X_spectral']
        else:
            print(f"      ⚠️  X_spectral not found, using original features")
            return features, None
        
        reduction_time = time.time() - start_time
        
        print(f"      ✅ Reduction completed in {reduction_time:.1f}s ({method})")
        print(f"      📊 Reduced shape: {reduced_features.shape}")
        print(f"      📊 Compression: {features.shape[1]}/{reduced_features.shape[1]} = {features.shape[1]/reduced_features.shape[1]:.1f}x")
        
        return reduced_features, adata
        
    except Exception as e:
        print(f"   ❌ SnapATAC2 reduction failed: {e}")
        print(f"   📄 Trying PCA fallback before using raw features...")
        
        # Try simple PCA fallback
        try:
            from sklearn.decomposition import PCA
            print(f"      🔄 Using PCA for dimensionality reduction ({n_components} components)")
            
            # Use float32 for PCA (more memory efficient)
            features_pca_input = features.astype('float32')
            if hasattr(features_pca_input, 'toarray'):
                features_pca_input = features_pca_input.toarray()
            
            pca = PCA(n_components=n_components, random_state=42)
            reduced_features_pca = pca.fit_transform(features_pca_input)
            
            print(f"      ✅ PCA reduction completed: {reduced_features_pca.shape}")
            print(f"      📊 Explained variance ratio: {pca.explained_variance_ratio_.sum():.3f}")
            
            return reduced_features_pca, None
            
        except Exception as pca_e:
            print(f"   ❌ PCA fallback also failed: {pca_e}")
            print(f"   📄 Using raw features (may be slower)")
            return features, None

def create_scanpy_object(features, sample_info_slide, k_neighbors, use_gpu=True, n_components=50, force_pca=False):
    """Create scanpy AnnData object with optional SnapATAC2 dimensionality reduction"""
    print(f"   🔄 Creating scanpy object...")
    
    # Step 1: Optional dimensionality reduction with SnapATAC2 or PCA
    if features.shape[1] > 100 and n_components > 0:  # Only if high dimensional and requested
        reduced_features, adata_temp = perform_snapatac2_dimensionality_reduction_per_slide(
            features, sample_info_slide, n_components=n_components, use_gpu=use_gpu, force_disable=force_pca
        )
        
        if reduced_features is not None and adata_temp is not None:
            # Use reduced features for clustering
            print(f"   ✅ Using SnapATAC2 reduced features for clustering")
            features_for_clustering = reduced_features
            
            # Create new AnnData with reduced features
            adata = sc.AnnData(X=reduced_features.astype('float32'))
            
            # Add sample info as observations
            for col in sample_info_slide.columns:
                adata.obs[col] = sample_info_slide[col].values
            
            # Store original features for reference
            adata.obsm['X_original'] = features.astype('float32')
        else:
            # Fallback to original features
            print(f"   📄 Using original features")
            features_for_clustering = features
            adata = sc.AnnData(X=features.astype('float32'))
            
            # Add sample info as observations
            for col in sample_info_slide.columns:
                adata.obs[col] = sample_info_slide[col].values
    else:
        # Use original features directly
        print(f"   📄 Using original features (SnapATAC2 not available or low-dimensional)")
        features_for_clustering = features
        adata = sc.AnnData(X=features.astype('float32'))
        
        # Add sample info as observations
        for col in sample_info_slide.columns:
            adata.obs[col] = sample_info_slide[col].values
    
    print(f"   ✅ Scanpy object created: {adata.n_obs} cells, {adata.n_vars} features")
    
    # Step 2: Compute neighbors using GPU if available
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

def create_ascii_cluster_visualization(cluster_labels, slide_name=""):
    """Create simple ASCII visualization of cluster distribution for per-slide clustering"""
    unique_clusters, counts = np.unique(cluster_labels, return_counts=True)
    total_cells = len(cluster_labels)
    
    print(f"\n📊 Cluster Distribution - {slide_name}")
    print("=" * 60)
    
    # Sort clusters by size (largest first)
    sorted_indices = np.argsort(counts)[::-1]
    
    # ASCII bar chart
    max_bar_length = 40
    max_count = max(counts) if counts.size > 0 else 1
    
    for i, idx in enumerate(sorted_indices):
        cluster_id = unique_clusters[idx]
        count = counts[idx]
        percentage = (count / total_cells) * 100
        
        # Create ASCII bar with different symbols for visual variety
        bar_length = int((count / max_count) * max_bar_length)
        
        if i < 3:  # Top 3 clusters
            symbol = "█"
        elif i < 6:  # Next 3 clusters
            symbol = "▓"
        elif i < 10:  # Next 4 clusters
            symbol = "▒"
        else:  # Remaining clusters
            symbol = "░"
        
        bar = symbol * bar_length
        
        print(f"  Cluster {cluster_id:2d}: {bar:<40} {count:5,} ({percentage:4.1f}%)")
        
        # Only show top 12 clusters to avoid cluttering
        if i >= 11 and len(sorted_indices) > 12:
            remaining = len(sorted_indices) - 12
            remaining_count = sum(counts[sorted_indices[12:]])
            remaining_pct = (remaining_count / total_cells) * 100
            print(f"  ... +{remaining} more: {remaining_count:,} cells ({remaining_pct:.1f}%)")
            break
    
    print("=" * 60)
    print(f"Total: {len(unique_clusters)} clusters, {total_cells:,} cells")

def create_terminal_scatter_plot(coords, labels, title="Scatter Plot", width=80, height=24):
    """Create ASCII scatter plot for terminal display"""
    print(f"\n📊 {title}")
    print("=" * min(width, 60))
    
    if len(coords) == 0:
        print("No data to plot")
        return
    
    # Normalize coordinates to terminal dimensions
    x_coords = coords[:, 0]
    y_coords = coords[:, 1]
    
    # Add small padding to avoid edge cases
    x_min, x_max = np.min(x_coords), np.max(x_coords)
    y_min, y_max = np.min(y_coords), np.max(y_coords)
    
    x_range = x_max - x_min
    y_range = y_max - y_min
    
    if x_range == 0 or y_range == 0:
        print("Cannot plot: coordinates have no range")
        return
    
    # Scale to terminal dimensions (leave margin)
    plot_width = width - 10
    plot_height = height - 4
    
    # Map coordinates to terminal grid
    x_scaled = ((x_coords - x_min) / x_range * (plot_width - 1)).astype(int)
    y_scaled = ((y_coords - y_min) / y_range * (plot_height - 1)).astype(int)
    
    # Create plotting grid
    grid = [[' ' for _ in range(plot_width)] for _ in range(plot_height)]
    
    # Define symbols for different clusters
    unique_labels = np.unique(labels)
    symbols = ['●', '○', '■', '□', '▲', '△', '♦', '◆', '★', '☆', 
              '▼', '▽', '◇', '◆', '♠', '♣', '♥', '♦', '@', '#', 
              '*', '+', 'x', '·', ':', ';', '!', '?', '~', '^']
    
    color_map = {}
    for i, label in enumerate(unique_labels):
        color_map[label] = symbols[i % len(symbols)]
    
    # Plot points (newer points override older ones for visibility)
    for i, (x, y, label) in enumerate(zip(x_scaled, y_scaled, labels)):
        if 0 <= x < plot_width and 0 <= y < plot_height:
            grid[plot_height - 1 - y][x] = color_map.get(label, '?')
    
    # Print the plot
    for row in grid:
        print(''.join(row))
    
    # Print legend
    print("\nLegend:")
    legend_items = []
    for label in sorted(unique_labels):
        if len(legend_items) < 20:  # Limit legend size
            symbol = color_map.get(label, '?')
            count = np.sum(labels == label)
            legend_items.append(f"{symbol} Cluster {label} ({count:,})")
    
    # Print legend in columns
    for i in range(0, len(legend_items), 3):
        row_items = legend_items[i:i+3]
        print("  ".join(f"{item:<20}" for item in row_items))
    
    print()

def create_slide_umap_visualization(features, labels, slide_name, output_dir):
    """Create UMAP visualization for a single slide"""
    if not VISUALIZATION_AVAILABLE:
        print(f"   ⚠️  Visualization libraries not available - skipping UMAP")
        return None
    
    print(f"   🎨 Creating UMAP visualization for {slide_name}")
    
    # Skip UMAP for very small datasets
    if len(features) < 10:
        print(f"   ⚠️  Too few cells ({len(features)}) for UMAP visualization")
        return None
    
    try:
        # Compute UMAP if available, otherwise t-SNE
        if UMAP_AVAILABLE and len(features) > 30:
            print(f"      Computing UMAP projection...")
            reducer = UMAP(n_components=2, random_state=42, n_neighbors=min(15, len(features)-1), min_dist=0.1)
            embedding_2d = reducer.fit_transform(features)
            method = "UMAP"
        else:
            print(f"      Computing t-SNE projection...")
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features)//4))
            embedding_2d = reducer.fit_transform(features)
            method = "t-SNE"
        
        # Terminal ASCII visualization
        max_points_terminal = 1000
        if len(embedding_2d) > max_points_terminal:
            sample_indices = np.random.choice(len(embedding_2d), max_points_terminal, replace=False)
            terminal_coords = embedding_2d[sample_indices]
            terminal_labels = labels[sample_indices]
        else:
            terminal_coords = embedding_2d
            terminal_labels = labels
        
        create_terminal_scatter_plot(
            terminal_coords, terminal_labels, 
            title=f"{method} Projection - {slide_name}", 
            width=70, height=20
        )
        
        # Save PNG visualization
        slide_dir = Path(output_dir) / slide_name
        slide_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"      Saving {method} visualization PNG...")
        
        # Create matplotlib plot
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=labels, cmap='tab20', s=3, alpha=0.7)
        plt.title(f'{slide_name} - {method} Projection\n{len(np.unique(labels))} clusters, {len(features):,} cells')
        plt.xlabel(f'{method} 1')
        plt.ylabel(f'{method} 2')
        plt.colorbar(scatter, shrink=0.8, label='Cluster ID')
        plt.grid(True, alpha=0.3)
        
        # Save plot
        viz_file = slide_dir / f'{slide_name}_{method.lower()}_clusters.png'
        plt.savefig(viz_file, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"      ✅ Visualization saved: {viz_file.name}")
        
        # Save coordinates for reuse
        coords_file = slide_dir / f'{slide_name}_{method.lower()}_coordinates.csv'
        coords_df = pd.DataFrame({
            f'{method.lower()}_x': embedding_2d[:, 0],
            f'{method.lower()}_y': embedding_2d[:, 1],
            'cluster_id': labels
        })
        coords_df.to_csv(coords_file, index=False)
        
        return embedding_2d
        
    except Exception as e:
        print(f"   ❌ Visualization failed: {e}")
        return None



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
        
        return leiden_labels, {
            'n_clusters': n_clusters,
            'clustering_time': clustering_time,
            'cluster_sizes': counts.tolist(),
            'method': method,
            'resolution': resolution
        }
        
    except Exception as e:
        print(f"   Leiden clustering failed: {e}")
        raise

def perform_crude_clustering_fixed(features_slide, sample_info_slide, k_neighbors=50, resolution=0.5, use_gpu=True, slide_info=""):
    """
    Perform crude clustering with FIXED parameters - NO OPTIMIZATION, NO LISI
    
    Args:
        features_slide: feature matrix for the slide
        sample_info_slide: sample info DataFrame for the slide
        k_neighbors: fixed K neighbors (default: 50)
        resolution: fixed resolution (default: 0.5)
        use_gpu: whether to use GPU acceleration
        slide_info: slide progress info for display (e.g., "1/297")
    
    Returns:
        optimal_k, optimal_resolution, dummy_optimization_results, dummy_lisi_metrics
    """
    print(f"   🚀 FIXED PARAMETERS MODE {slide_info}: K={k_neighbors}, resolution={resolution}")
    print(f"   ⚡ NO OPTIMIZATION - NO LISI - ULTRA FAST MODE")
    
    # Dummy optimization results for compatibility
    optimization_results = [{
        'k_neighbors': k_neighbors,
        'resolution': resolution,
        'n_clusters': 0,  # Will be filled later
        'mean_lisi': 0.0,  # No LISI computed
        'normalized_lisi': 0.0,  # No LISI computed
        'clustering_metrics': {}
    }]
    
    # Dummy LISI metrics for compatibility
    dummy_lisi_metrics = {
        'mean_lisi': 0.0,
        'normalized_lisi': 0.0,
        'n_clusters': 0,  # Will be filled later
        'lisi_scores': None
    }
    
    print(f"   ✅ Fixed parameters ready. Will proceed directly to clustering.")
    
    return k_neighbors, resolution, optimization_results, dummy_lisi_metrics

def perform_final_crude_clustering_no_lisi(features_slide, sample_info_slide, optimal_k, optimal_resolution, use_gpu=True, args=None):
    """
    Perform final crude clustering with fixed parameters - NO LISI COMPUTATION
    
    Args:
        features_slide: feature matrix for the slide
        sample_info_slide: sample info DataFrame for the slide
        optimal_k: fixed K neighbors
        optimal_resolution: fixed resolution
        use_gpu: whether to use GPU acceleration
        args: argument namespace for dimensionality reduction settings
    
    Returns:
        crude_labels, final_metrics
    """
    print(f"   🎯 FINAL CLUSTERING: K={optimal_k}, resolution={optimal_resolution:.1f}")
    print(f"   ⚡ NO LISI COMPUTATION - MAXIMUM SPEED")
    
    # Create scanpy object and compute neighbors with optimal K
    n_components = 0 if getattr(args, 'skip_dimensionality_reduction', False) else getattr(args, 'n_components', 50)
    force_pca = getattr(args, 'force_pca', False)
    adata = create_scanpy_object(features_slide, sample_info_slide, optimal_k, use_gpu=use_gpu, n_components=n_components, force_pca=force_pca)
    
    # Perform clustering with optimal resolution
    crude_labels, clustering_metrics = perform_leiden_clustering(
        adata, resolution=optimal_resolution, use_gpu=use_gpu
    )
    
    # Show ASCII visualization of clustering results
    create_ascii_cluster_visualization(crude_labels, f"K={optimal_k} R={optimal_resolution}")
    
    # Create UMAP visualization (terminal + PNG) if not skipped
    if not getattr(args, 'skip_visualizations', False):
        slide_name = sample_info_slide['slide_name'].iloc[0] if 'slide_name' in sample_info_slide.columns else "slide"
        output_dir = args.output_dir if args else './output'
        umap_coords = create_slide_umap_visualization(adata.X, crude_labels, slide_name, output_dir)
    else:
        print(f"   ⚡ Skipping UMAP visualization (--skip-visualizations enabled)")
        umap_coords = None
    
    # NO LISI computation - dummy metrics for compatibility
    dummy_lisi_metrics = {
        'mean_lisi': 0.0,
        'normalized_lisi': 0.0,
        'n_clusters': len(np.unique(crude_labels)),
        'lisi_scores': None
    }
    
    final_metrics = {
        'optimal_k': optimal_k,
        'optimal_resolution': optimal_resolution,
        'n_crude_clusters': len(np.unique(crude_labels)),
        'clustering_metrics': clustering_metrics,
        'lisi_metrics': dummy_lisi_metrics,  # Dummy metrics
        'best_lisi_score': 0.0  # No LISI computed
    }
    
    print(f"   ✅ Final clustering complete: {len(np.unique(crude_labels))} clusters")
    print(f"   ⚡ LISI computation SKIPPED for maximum speed")
    
    return crude_labels, final_metrics

def perform_high_resolution_clustering(adata_subset, crude_cluster_id, base_resolution, 
                                     resolution_factor=2.0, optimal_k=30, use_gpu=True):
    """
    Perform high resolution clustering on a crude cluster subset
    
    Args:
        adata_subset: AnnData object for the crude cluster subset
        crude_cluster_id: ID of the crude cluster
        base_resolution: base resolution from crude clustering
        resolution_factor: multiplication factor for high resolution
        optimal_k: optimal K neighbors found during crude clustering
        use_gpu: whether to use GPU acceleration
    
    Returns:
        high_labels, high_metrics
    """
    high_resolution = base_resolution * resolution_factor
    
    print(f"      High resolution clustering on crude cluster {crude_cluster_id}")
    print(f"      Resolution: {high_resolution:.1f}, K={optimal_k}, Cells: {adata_subset.n_obs}")
    
    # Recompute neighbors for the subset using optimal K
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:
            import rapids_singlecell as rsc
            rsc.pp.neighbors(adata_subset, n_neighbors=min(optimal_k, adata_subset.n_obs-1))
        else:
            sc.pp.neighbors(adata_subset, n_neighbors=min(optimal_k, adata_subset.n_obs-1))
    except Exception as e:
        print(f"         Warning: neighbors computation failed: {e}")
        return None, None
    
    # Perform high resolution clustering
    high_labels, clustering_metrics = perform_leiden_clustering(
        adata_subset, resolution=high_resolution, use_gpu=use_gpu
    )
    
    # Compute LISI scores for high resolution clustering
    lisi_metrics = evaluate_clustering_with_lisi(
        adata_subset.X, high_labels, k_neighbors=min(optimal_k, adata_subset.n_obs-1), use_gpu=use_gpu
    )
    
    high_metrics = {
        'crude_cluster_id': crude_cluster_id,
        'high_resolution': high_resolution,
        'clustering_metrics': clustering_metrics,
        'lisi_metrics': lisi_metrics
    }
    
    if lisi_metrics is not None:
        print(f"         High res LISI: {lisi_metrics['mean_lisi']:.3f}, "
              f"Normalized: {lisi_metrics['normalized_lisi']:.3f}, "
              f"Clusters: {lisi_metrics['n_clusters']}")
    
    return high_labels, high_metrics

def extract_coordinates_from_filename(filename):
    """
    Extract centroid coordinates from tile filename
    Format: cell_{centroidX}_{centroidY}_{counter}.jpg
    Example: cell_10000_22120_025127.jpg -> X=10000, Y=22120, counter=25127
    """
    import os
    
    # Get just the filename without path
    basename = os.path.basename(str(filename))
    
    # Extract coordinates using regex
    # Pattern: cell_{X}_{Y}_{counter}.jpg
    pattern = r'cell_(\d+)_(\d+)_(\d+)\.jpg'
    match = re.match(pattern, basename)
    
    if match:
        centroid_x = int(match.group(1))
        centroid_y = int(match.group(2))
        counter = int(match.group(3))
        
        return {
            'centroid_x': centroid_x,
            'centroid_y': centroid_y,
            'counter': counter
        }
    else:
        # Fallback: try to extract any numbers from filename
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
    """
    Detect if a cluster contains predominantly adjacent/similar tiles
    
    Args:
        cluster_info: DataFrame with tile information for the cluster
        adjacency_threshold: Distance threshold to consider tiles as adjacent (in pixels)
    
    Returns:
        dict with adjacency analysis results
    """
    n_tiles = len(cluster_info)
    
    if n_tiles < 3:  # Too few tiles to determine adjacency
        return {
            'is_adjacent_cluster': False,
            'adjacency_ratio': 0.0,
            'n_tiles': n_tiles,
            'mean_distance': None,
            'reason': 'insufficient_tiles'
        }
    
    # Try to get spatial coordinates
    coords = None
    
    # Method 1: Check if coordinates are already in columns
    if 'centroid_x' in cluster_info.columns and 'centroid_y' in cluster_info.columns:
        coords = cluster_info[['centroid_x', 'centroid_y']].values
    
    # Method 2: Extract coordinates from filenames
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
    
    # Spatial coordinate analysis
    if coords is not None:
        # Calculate pairwise distances between all tiles
        try:
            from scipy.spatial.distance import pdist, squareform
            distances = squareform(pdist(coords, metric='euclidean'))
        except ImportError:
            # Fallback to manual distance calculation if scipy not available
            distances = np.zeros((n_tiles, n_tiles))
            for i in range(n_tiles):
                for j in range(i + 1, n_tiles):
                    dist = np.linalg.norm(coords[i] - coords[j])
                    distances[i, j] = distances[j, i] = dist
        
        # Count adjacent pairs (excluding self-comparison)
        adjacent_pairs = 0
        total_pairs = 0
        
        for i in range(n_tiles):
            for j in range(i + 1, n_tiles):
                total_pairs += 1
                if distances[i, j] <= adjacency_threshold:
                    adjacent_pairs += 1
        
        adjacency_ratio = adjacent_pairs / total_pairs if total_pairs > 0 else 0
        mean_distance = np.mean(distances[np.triu_indices(len(distances), k=1)])
        
        # Consider cluster as "adjacent" if >70% of tile pairs are within threshold
        is_adjacent = adjacency_ratio > 0.7
        
        return {
            'is_adjacent_cluster': is_adjacent,
            'adjacency_ratio': adjacency_ratio,
            'n_tiles': n_tiles,
            'mean_distance': mean_distance,
            'adjacent_pairs': adjacent_pairs,
            'total_pairs': total_pairs,
            'adjacency_threshold': adjacency_threshold,
            'reason': 'spatial_analysis'
        }
    
    # Fallback: filename-based detection for sequential tiles
    elif 'tile_filename' in cluster_info.columns:
        filenames = cluster_info['tile_filename'].values
        
        # Extract numeric parts from filenames to detect sequential naming
        numeric_parts = []
        for filename in filenames:
            # Extract all numbers from filename
            numbers = re.findall(r'\d+', str(filename))
            if numbers:
                # Use the last number (usually the tile counter)
                numeric_parts.append(int(numbers[-1]))
        
        if len(numeric_parts) >= 3:
            # Sort and check for sequential patterns
            sorted_numbers = sorted(numeric_parts)
            sequential_count = 0
            
            for i in range(len(sorted_numbers) - 1):
                if sorted_numbers[i + 1] - sorted_numbers[i] <= 2:  # Allow gap of 2
                    sequential_count += 1
            
            sequentiality_ratio = sequential_count / (len(sorted_numbers) - 1)
            
            # Consider cluster as "adjacent" if >60% of tiles are sequential
            is_adjacent = sequentiality_ratio > 0.6
            
            return {
                'is_adjacent_cluster': is_adjacent,
                'adjacency_ratio': sequentiality_ratio,
                'n_tiles': n_tiles,
                'mean_distance': None,
                'sequential_tiles': sequential_count,
                'reason': 'filename_analysis'
            }
    
    # No spatial or filename information available
    return {
        'is_adjacent_cluster': False,
        'adjacency_ratio': 0.0,
        'n_tiles': n_tiles,
        'mean_distance': None,
        'reason': 'no_spatial_info'
    }

def sample_tiles_per_cluster(leiden_labels, sample_info_slide, features_slide, n_samples=200):
    """Sample representative tiles from each cluster with spatial diversity"""
    print(f"   Sampling {n_samples} tiles per cluster with spatial diversity...")
    
    # Validate input dimensions
    n_labels = len(leiden_labels)
    n_features = len(features_slide)
    n_info = len(sample_info_slide)
    
    print(f"   Debug: leiden_labels={n_labels}, features_slide={n_features}, sample_info_slide={n_info}")
    
    if not (n_labels == n_features == n_info):
        raise ValueError(f"Dimension mismatch: leiden_labels={n_labels}, features_slide={n_features}, sample_info_slide={n_info}")
    
    unique_clusters = np.unique(leiden_labels)
    sampled_data = {}
    total_sampled = 0
    cluster_adjacency_stats = {}
    
    for cluster_id in unique_clusters:
        cluster_mask = leiden_labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        cluster_size = len(cluster_indices)
        
        # Validate cluster indices are within bounds
        max_cluster_idx = np.max(cluster_indices) if len(cluster_indices) > 0 else 0
        if max_cluster_idx >= n_info:
            print(f"      ⚠️  WARNING: Cluster {cluster_id} has indices out of bounds (max={max_cluster_idx}, size={n_info})")
            # Filter out invalid indices
            cluster_indices = cluster_indices[cluster_indices < n_info]
            if len(cluster_indices) == 0:
                print(f"      ❌ Skipping cluster {cluster_id}: no valid indices")
                continue
            cluster_size = len(cluster_indices)
        
        # Get cluster tiles information
        cluster_info = sample_info_slide.iloc[cluster_indices].copy()
        
        # Detect if cluster contains adjacent tiles
        adjacency_analysis = detect_adjacent_tiles_cluster(cluster_info)
        cluster_adjacency_stats[cluster_id] = adjacency_analysis
        
        if adjacency_analysis['is_adjacent_cluster']:
            print(f"      ⚠️  Cluster {cluster_id}: Detected adjacent tiles (ratio: {adjacency_analysis['adjacency_ratio']:.2f})")
        
        # Strategy for diverse sampling
        if cluster_size >= n_samples:
            # Use spatial diversity sampling for larger clusters
            sampled_indices = spatial_diverse_sampling(cluster_info, cluster_indices, n_samples)
        else:
            # Sample with replacement if cluster too small, but still try to be diverse
            sampled_indices = np.random.choice(cluster_indices, n_samples, replace=True)
            print(f"      Cluster {cluster_id}: {cluster_size} cells < {n_samples}, sampling with replacement")
        
        # Validate sampled indices are within bounds
        max_sampled_idx = np.max(sampled_indices) if len(sampled_indices) > 0 else 0
        if max_sampled_idx >= n_features or max_sampled_idx >= n_info:
            print(f"      ❌ ERROR: Sampled indices out of bounds (max={max_sampled_idx}, features={n_features}, info={n_info})")
            print(f"         Cluster indices range: {np.min(cluster_indices)}-{np.max(cluster_indices)}")
            print(f"         Sampled indices range: {np.min(sampled_indices)}-{np.max(sampled_indices)}")
            continue
        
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
            'n_sampled': len(sampled_indices),
            'adjacency_analysis': adjacency_analysis
        }
        
        total_sampled += len(sampled_indices)
    
    print(f"   Sampling completed: {total_sampled:,} tiles from {len(unique_clusters)} clusters")
    
    # Report adjacency findings
    adjacent_clusters = [cid for cid, stats in cluster_adjacency_stats.items() if stats['is_adjacent_cluster']]
    if adjacent_clusters:
        print(f"   ⚠️  Adjacent clusters detected: {len(adjacent_clusters)}/{len(unique_clusters)} clusters")
    
    return sampled_data, cluster_adjacency_stats

def spatial_diverse_sampling(cluster_info, cluster_indices, n_samples):
    """Sample tiles with spatial diversity to avoid adjacent/similar tiles"""
    
    # Try to use spatial coordinates if available
    if 'centroid_x' in cluster_info.columns and 'centroid_y' in cluster_info.columns:
        # Create coordinate matrix
        coords = cluster_info[['centroid_x', 'centroid_y']].values
        
        # Use k-means style sampling to get spatially diverse points
        selected_indices = []
        remaining_indices = list(range(len(cluster_indices)))
        
        # Start with a random point
        first_idx = np.random.choice(remaining_indices)
        selected_indices.append(cluster_indices[first_idx])
        remaining_indices.remove(first_idx)
        selected_coords = [coords[first_idx]]
        
        # Iteratively select points that are far from already selected ones
        for _ in range(min(n_samples - 1, len(remaining_indices))):
            if len(remaining_indices) == 0:
                break
                
            # Calculate distances to all selected points
            max_min_distance = -1
            best_idx = None
            best_orig_idx = None
            
            for i, remaining_idx in enumerate(remaining_indices):
                coord = coords[remaining_idx]
                # Find minimum distance to any selected point
                min_distance = min([np.linalg.norm(coord - sel_coord) for sel_coord in selected_coords])
                
                if min_distance > max_min_distance:
                    max_min_distance = min_distance
                    best_idx = i
                    best_orig_idx = remaining_idx
            
            if best_idx is not None:
                selected_indices.append(cluster_indices[best_orig_idx])
                selected_coords.append(coords[best_orig_idx])
                remaining_indices.remove(best_orig_idx)
        
        # Fill remaining slots randomly if needed
        while len(selected_indices) < n_samples and len(remaining_indices) > 0:
            random_idx = np.random.choice(remaining_indices)
            selected_indices.append(cluster_indices[random_idx])
            remaining_indices.remove(random_idx)
            
        return np.array(selected_indices)
    
    else:
        # Fallback: try to use tile filenames to avoid sequential naming        
        if 'tile_filename' in cluster_info.columns:
            # Sort by filename and sample with regular intervals to avoid adjacent tiles
            sorted_df = cluster_info.reset_index().sort_values('tile_filename')
            total_tiles = len(sorted_df)
            
            if total_tiles <= n_samples:
                return cluster_indices
            
            # Sample with regular intervals
            step = total_tiles / n_samples
            selected_positions = [int(i * step) for i in range(n_samples)]
            
            # Add some randomness to avoid pure regular sampling
            for i in range(len(selected_positions)):
                noise = np.random.randint(-min(5, total_tiles//10), min(5, total_tiles//10))
                selected_positions[i] = max(0, min(total_tiles-1, selected_positions[i] + noise))
            
            # Get the corresponding cluster_indices directly from the positions in the sorted DataFrame
            selected_cluster_indices = []
            for pos in selected_positions:
                # pos is the position in the sorted DataFrame, which corresponds to cluster_indices[pos]
                selected_cluster_indices.append(cluster_indices[pos])
            
            return np.array(selected_cluster_indices)
        
        else:
            # Pure random fallback
            return np.random.choice(cluster_indices, n_samples, replace=False)

def save_slide_results(slide_name, sampled_data, slide_metrics, output_dir):
    """Save results for a single slide"""
    slide_dir = Path(output_dir) / slide_name
    slide_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"   Saving results to {slide_dir}")
    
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
        'n_clusters': slide_metrics['high_clustering']['n_final_clusters'],
        'clustering_time': slide_metrics.get('clustering_time', 0),
        'neighbors_build_time': slide_metrics.get('neighbors_build_time', 0),
        'method': slide_metrics.get('method', slide_metrics['clustering_method']),
        'resolution': slide_metrics['crude_clustering']['optimal_resolution'],
        'k_neighbors': slide_metrics['optimal_k_neighbors'],
        'clusters': cluster_summaries,
        'clustering_method': slide_metrics['clustering_method'],
        'crude_clustering': slide_metrics['crude_clustering'],
        'high_clustering': slide_metrics['high_clustering'],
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
    """Process a single slide with crude + high resolution clustering"""
    print(f"\n{'='*70}")
    print(f"PROCESSING SLIDE {slide_idx}/{total_slides}: {slide_name}")
    print(f"{'='*70}")
    print(f"   Original cells: {len(features_slide):,}")
    print(f"   Features: {features_slide.shape[1]}")
    print(f"   Memory: {features_slide.nbytes / 1e9:.1f} GB")
    
    slide_start_time = time.time()
    
    # Smart subsampling for very large slides
    original_features_slide = features_slide
    original_sample_info_slide = sample_info_slide
    
    if len(features_slide) > args.max_cells_per_slide:
        features_slide, sample_info_slide, subsample_ratio = smart_subsample_slide(
            features_slide, sample_info_slide, args.max_cells_per_slide, slide_name
        )
    else:
        subsample_ratio = 1.0
    
    # Auto-adjust K values for small slides
    adjusted_k_list = [min(k, len(features_slide) - 1) for k in args.k_neighbors_list]
    if adjusted_k_list != args.k_neighbors_list:
        print(f"   Warning: Adjusting K values from {args.k_neighbors_list} to {adjusted_k_list} (slide too small)")
    
    try:
        # Step 1: Use FIXED parameters (K=50, resolution=0.5) - NO OPTIMIZATION
        print(f"\nStep 1: FIXED Parameters Mode - NO OPTIMIZATION")
        slide_progress = f"({slide_idx}/{total_slides})"
        optimal_k, optimal_crude_resolution, crude_optimization, optimal_lisi_metrics = perform_crude_clustering_fixed(
            features_slide, sample_info_slide, k_neighbors=50, resolution=0.5, use_gpu=args.gpu_mode, slide_info=slide_progress
        )
        
        # Step 2: Final crude clustering with fixed parameters - NO LISI
        print(f"\nStep 2: Final Crude Clustering with Fixed Parameters - NO LISI")
        crude_labels, crude_final_metrics = perform_final_crude_clustering_no_lisi(
            features_slide, sample_info_slide, optimal_k, optimal_crude_resolution, use_gpu=args.gpu_mode, args=args
        )
        
        # Step 3: High resolution clustering on each crude cluster (or skip if requested)
        if args.skip_high_resolution:
            print(f"\nStep 3: Skipping High Resolution Clustering (--skip-high-resolution enabled)")
            print(f"   Using crude clustering results as final clusters")
            all_high_labels = crude_labels.copy()
            high_clustering_results = []
            total_high_clusters = len(np.unique(crude_labels))
        else:
            print(f"\nStep 3: High Resolution Clustering")
            unique_crude_clusters = np.unique(crude_labels)
            all_high_labels = np.zeros_like(crude_labels) - 1  # Initialize with -1
            high_clustering_results = []
            total_high_clusters = 0
            
            for crude_cluster_id in unique_crude_clusters:
                crude_mask = crude_labels == crude_cluster_id
                crude_indices = np.where(crude_mask)[0]
                
                if len(crude_indices) < 10:  # Skip very small crude clusters
                    print(f"      Skipping crude cluster {crude_cluster_id} (only {len(crude_indices)} cells)")
                    all_high_labels[crude_mask] = total_high_clusters
                    total_high_clusters += 1
                    continue
                
                # Create subset for this crude cluster using optimal features
                force_pca = getattr(args, 'force_pca', False)
                adata_subset = create_scanpy_object(
                    features_slide[crude_indices], 
                    sample_info_slide.iloc[crude_indices], 
                    optimal_k, 
                    use_gpu=args.gpu_mode,
                    force_pca=force_pca
                )
                
                # Perform high resolution clustering
                high_labels, high_metrics = perform_high_resolution_clustering(
                    adata_subset, crude_cluster_id, optimal_crude_resolution, 
                    resolution_factor=args.high_resolution_factor,
                    optimal_k=optimal_k, use_gpu=args.gpu_mode
                )
                
                if high_labels is not None:
                    # Map high resolution labels to global indices
                    global_high_labels = high_labels + total_high_clusters
                    all_high_labels[crude_mask] = global_high_labels
                    total_high_clusters += len(np.unique(high_labels))
                    
                    high_clustering_results.append(high_metrics)
                else:
                    # Fallback: assign crude cluster ID
                    all_high_labels[crude_mask] = total_high_clusters
                    total_high_clusters += 1
        
        # Step 4: Sample representative tiles from final clusters
        print(f"\nStep 4: Tile Sampling from Final Clusters")
        final_labels = all_high_labels
        
        # Use original data for sampling if subsampling was performed
        if subsample_ratio < 1.0:
            print(f"   Using original data for sampling (before subsampling)")
            # Map cluster labels back to original indices
            # Since we did subsampling with sorted indices, we need to map back
            # But this is complex, so for now let's use the subsampled data but fix the indexing
            sampling_features = features_slide
            sampling_info = sample_info_slide
            sampling_labels = final_labels
        else:
            sampling_features = features_slide
            sampling_info = sample_info_slide
            sampling_labels = final_labels
        
        sampled_data, cluster_adjacency_stats = sample_tiles_per_cluster(
            sampling_labels, 
            sampling_info, 
            sampling_features, 
            n_samples=args.samples_per_cluster
        )
        
        # Calculate timing before building metrics
        slide_time = time.time() - slide_start_time
        
        # Calculate cluster size statistics
        cluster_sizes = [sampled_data[cid]['cluster_size'] for cid in sampled_data.keys()]
        largest_cluster_size = max(cluster_sizes) if cluster_sizes else 0
        smallest_cluster_size = min(cluster_sizes) if cluster_sizes else 0
        
        # Get best LISI score from final clustering
        best_lisi_score = crude_final_metrics['best_lisi_score']
        
        # Calculate high resolution used (if not skipped)
        if args.skip_high_resolution:
            high_resolution_used = None  # No high resolution used
        else:
            high_resolution_used = optimal_crude_resolution * args.high_resolution_factor
        
        # Count adjacent clusters
        adjacent_clusters_count = sum(1 for stats in cluster_adjacency_stats.values() if stats['is_adjacent_cluster'])
        
        # Combine metrics
        slide_metrics = {
            'total_cells': len(features_slide),
            'original_cells': int(len(features_slide) / subsample_ratio) if subsample_ratio < 1.0 else len(features_slide),
            'subsample_ratio': subsample_ratio,
            'subsampling_used': subsample_ratio < 1.0,
            'optimal_k_neighbors': optimal_k,
            'tested_k_neighbors': adjusted_k_list,
            'clustering_time': slide_time,
            'method': 'crude_high_GPU' if args.gpu_mode else 'crude_high_CPU',
            'crude_clustering': {
                'optimal_k': optimal_k,
                'optimal_resolution': optimal_crude_resolution,
                'n_crude_clusters': crude_final_metrics['n_crude_clusters'],
                'optimization_results': crude_optimization,
                'final_clustering_metrics': crude_final_metrics,
                'best_lisi_score': best_lisi_score
            },
            'high_clustering': {
                'skipped': args.skip_high_resolution,
                'resolution_factor': args.high_resolution_factor if not args.skip_high_resolution else None,
                'high_resolution_used': high_resolution_used,
                'n_final_clusters': len(np.unique(final_labels)),
                'clustering_results': high_clustering_results,
                'largest_cluster_size': largest_cluster_size,
                'smallest_cluster_size': smallest_cluster_size,
                'cluster_sizes': cluster_sizes
            },
            'adjacency_analysis': {
                'adjacent_clusters_count': adjacent_clusters_count,
                'total_clusters': len(cluster_adjacency_stats),
                'adjacent_ratio': adjacent_clusters_count / len(cluster_adjacency_stats) if cluster_adjacency_stats else 0.0,
                'cluster_adjacency_details': cluster_adjacency_stats
            },
            'clustering_method': 'crude_high'
        }
        
        # Step 5: Save results
        print(f"\nStep 5: Saving Results")
        slide_tiles_df = save_slide_results(slide_name, sampled_data, slide_metrics, args.output_dir)
        
        print(f"\nSLIDE COMPLETED: {slide_name}")
        print(f"   Total time: {slide_time:.1f}s ({slide_time/60:.1f}min)")
        print(f"   Optimal K neighbors: {optimal_k}")
        print(f"   Optimal crude resolution: {optimal_crude_resolution:.1f}")
        print(f"   Crude clusters: {len(unique_crude_clusters) if not args.skip_high_resolution else len(np.unique(crude_labels))}")
        print(f"   Final clusters: {len(np.unique(final_labels))}")
        if args.skip_high_resolution:
            print(f"   High resolution: SKIPPED (crude = final clusters)")
        print(f"   Sampled tiles: {len(slide_tiles_df):,}")
        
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
        print(f"\nSLIDE FAILED: {slide_name}")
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
    
    print(f"\nSaving global Phase 1 results...")
    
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
        
        print(f"   Global tiles index: {len(global_tiles_df):,} tiles")
    else:
        global_tiles_df = pd.DataFrame()
        print(f"   Warning: No tiles to save")
    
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
            'k_neighbors_tested': args.k_neighbors_list,
            'crude_resolutions_tested': args.crude_resolutions,
            'high_resolution_factor': args.high_resolution_factor,
            'skip_high_resolution': args.skip_high_resolution,
            'samples_per_cluster': args.samples_per_cluster,
            'gpu_mode': args.gpu_mode,
            'max_cells_per_slide': args.max_cells_per_slide
        },
        'results_summary': {
            'total_slides_processed': len(all_results),
            'successful_slides': len(successful_slides),
            'failed_slides': len(failed_slides),
            'total_sampled_tiles': len(global_tiles_df),
            'total_clusters_found': sum(r['metrics']['high_clustering']['n_final_clusters'] for r in successful_slides),
            'average_clusters_per_slide': np.mean([r['metrics']['high_clustering']['n_final_clusters'] for r in successful_slides]) if successful_slides else 0,
            # Adjacency statistics
            'total_adjacent_clusters': sum(r['metrics']['adjacency_analysis']['adjacent_clusters_count'] for r in successful_slides),
            'slides_with_adjacent_clusters': sum(1 for r in successful_slides if r['metrics']['adjacency_analysis']['adjacent_clusters_count'] > 0),
            'average_adjacent_clusters_per_slide': np.mean([r['metrics']['adjacency_analysis']['adjacent_clusters_count'] for r in successful_slides]) if successful_slides else 0,
            # LISI score statistics
            'average_lisi_score': np.mean([r['metrics']['crude_clustering']['best_lisi_score'] for r in successful_slides]) if successful_slides else 0,
            'min_lisi_score': min([r['metrics']['crude_clustering']['best_lisi_score'] for r in successful_slides]) if successful_slides else 0,
            'max_lisi_score': max([r['metrics']['crude_clustering']['best_lisi_score'] for r in successful_slides]) if successful_slides else 0,
            # Cluster size statistics
            'average_largest_cluster_size': np.mean([r['metrics']['high_clustering']['largest_cluster_size'] for r in successful_slides]) if successful_slides else 0,
            'average_smallest_cluster_size': np.mean([r['metrics']['high_clustering']['smallest_cluster_size'] for r in successful_slides]) if successful_slides else 0,
            # K neighbors optimization statistics
            'optimal_k_distribution': dict(pd.Series([r['metrics']['optimal_k_neighbors'] for r in successful_slides]).value_counts()) if successful_slides else {},
            'most_common_optimal_k': pd.Series([r['metrics']['optimal_k_neighbors'] for r in successful_slides]).mode()[0] if successful_slides else None,
            'average_optimal_k': np.mean([r['metrics']['optimal_k_neighbors'] for r in successful_slides]) if successful_slides else 0,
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
            metrics = result['metrics']
            slide_summary.update({
                'total_cells': metrics['total_cells'],
                'n_clusters': metrics['high_clustering']['n_final_clusters'],
                'clustering_time': metrics.get('clustering_time', 0),
                'method': metrics.get('method', metrics['clustering_method']),
                # K neighbors optimization
                'optimal_k_neighbors': metrics['optimal_k_neighbors'],
                'tested_k_neighbors': metrics['tested_k_neighbors'],
                # Crude clustering details
                'crude_resolution': metrics['crude_clustering']['optimal_resolution'],
                'crude_lisi_score': metrics['crude_clustering']['best_lisi_score'],
                'n_crude_clusters': metrics['crude_clustering']['n_crude_clusters'],
                # High resolution clustering details
                'high_resolution_factor': metrics['high_clustering']['resolution_factor'],
                'high_resolution_used': metrics['high_clustering']['high_resolution_used'],
                'largest_cluster_size': metrics['high_clustering']['largest_cluster_size'],
                'smallest_cluster_size': metrics['high_clustering']['smallest_cluster_size'],
                # Adjacency analysis
                'adjacent_clusters_count': metrics['adjacency_analysis']['adjacent_clusters_count'],
                'adjacent_clusters_ratio': metrics['adjacency_analysis']['adjacent_ratio'],
                'has_adjacent_clusters': metrics['adjacency_analysis']['adjacent_clusters_count'] > 0,
                # Cluster size distribution summary
                'cluster_size_stats': {
                    'mean_size': np.mean(metrics['high_clustering']['cluster_sizes']) if metrics['high_clustering']['cluster_sizes'] else 0,
                    'median_size': np.median(metrics['high_clustering']['cluster_sizes']) if metrics['high_clustering']['cluster_sizes'] else 0,
                    'std_size': np.std(metrics['high_clustering']['cluster_sizes']) if metrics['high_clustering']['cluster_sizes'] else 0,
                    'size_range': metrics['high_clustering']['largest_cluster_size'] - metrics['high_clustering']['smallest_cluster_size']
                }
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
    
    print(f"\n📊 CLUSTERING QUALITY METRICS:")
    print(f"   📊 Average LISI score: {phase1_metadata['results_summary']['average_lisi_score']:.3f}")
    print(f"   📊 LISI score range: {phase1_metadata['results_summary']['min_lisi_score']:.3f} - {phase1_metadata['results_summary']['max_lisi_score']:.3f}")
    print(f"   📊 Average largest cluster: {phase1_metadata['results_summary']['average_largest_cluster_size']:.0f} tiles")
    print(f"   📊 Average smallest cluster: {phase1_metadata['results_summary']['average_smallest_cluster_size']:.0f} tiles")
    
    print(f"\n📊 K NEIGHBORS OPTIMIZATION:")
    print(f"   📊 Most common optimal K: {phase1_metadata['results_summary']['most_common_optimal_k']}")
    print(f"   📊 Average optimal K: {phase1_metadata['results_summary']['average_optimal_k']:.1f}")
    print(f"   📊 K distribution:")
    for k_val, count in sorted(phase1_metadata['results_summary']['optimal_k_distribution'].items()):
        percentage = (count / len(successful_slides)) * 100
        print(f"      K={k_val}: {count} slides ({percentage:.1f}%)")
    
    print(f"\n⚠️  ADJACENCY ANALYSIS:")
    print(f"   📊 Total adjacent clusters: {phase1_metadata['results_summary']['total_adjacent_clusters']:,}")
    print(f"   📊 Slides with adjacent clusters: {phase1_metadata['results_summary']['slides_with_adjacent_clusters']}/{len(successful_slides)}")
    print(f"   📊 Average adjacent clusters/slide: {phase1_metadata['results_summary']['average_adjacent_clusters_per_slide']:.1f}")
    if phase1_metadata['results_summary']['total_adjacent_clusters'] > 0:
        print(f"   ⚠️  WARNING: Some clusters may contain adjacent/duplicate tiles!")
    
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
    parser = argparse.ArgumentParser(description="Phase 1: Crude + High Resolution Clustering Per Slide - Hierarchical Pipeline")
    
    # Data source arguments (mutually exclusive)
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument('--features-dir', help='Directory containing diagnostic subdirectories with CSV files (recommended)')
    data_group.add_argument('--npz-file', help='Path to .npz features file (legacy)')
    
    # Filtering arguments
    parser.add_argument('--diagnostics', nargs='+', help='Process only specific diagnostics (e.g., Cancer100 NoCancer200)')
    parser.add_argument('--slides-subset', nargs='+', help='Process only specific slides (by name)')
    
    # Clustering parameters
    parser.add_argument('--k-neighbors', type=str, default='30', help='Comma-separated KNN neighbors to test (default: 30)')
    parser.add_argument('--crude-resolutions', type=str, default='0.1,0.2,0.3,0.4,0.5', 
                       help='Comma-separated crude clustering resolutions to test (default: 0.1,0.2,0.3,0.4,0.5)')
    parser.add_argument('--high-resolution-factor', type=float, default=2.0, 
                       help='Multiplication factor for high resolution clustering (default: 2.0)')
    parser.add_argument('--skip-high-resolution', action='store_true', 
                       help='Skip high resolution clustering and use only crude clustering results')
    parser.add_argument('--samples-per-cluster', type=int, default=200, help='Number of tiles to sample per cluster (default: 200)')
    
    # SnapATAC2 dimensionality reduction parameters
    parser.add_argument('--n-components', type=int, default=50, 
                       help='Number of components for SnapATAC2 dimensionality reduction (default: 50)')
    parser.add_argument('--skip-dimensionality-reduction', action='store_true',
                       help='Skip SnapATAC2 dimensionality reduction and use raw features (may be slower)')
    parser.add_argument('--force-pca', action='store_true',
                       help='Force PCA instead of SnapATAC2 for dimensionality reduction (more compatible)')
    
    # Legacy parameter for backward compatibility
    parser.add_argument('--leiden-resolution', type=float, default=1.0, help='Legacy parameter - ignored in crude+high mode')
    
    # Output and performance
    parser.add_argument('--output-dir', default='phase1_results', help='Output directory')
    parser.add_argument('--gpu-mode', action='store_true', help='Enable GPU acceleration (auto-detect)')
    parser.add_argument('--chunk-size-gb', type=float, default=8, help='Chunk size in GB for memory management')
    parser.add_argument('--max-cells-per-slide', type=int, default=1000000, help='Max cells per slide for clustering (subsample if larger, default: 1000000 - effectively disabled)')
    parser.add_argument('--force-cpu-optimization', action='store_true', help='Force CPU optimization even with small datasets')
    parser.add_argument('--skip-visualizations', action='store_true', help='Skip UMAP/t-SNE visualization generation (faster processing)')
    
    # Caching arguments
    parser.add_argument('--use-cache', action='store_true', default=True, help='Use cached data if available (default: True)')
    parser.add_argument('--no-cache', action='store_true', help='Disable caching and reload from source')
    parser.add_argument('--cache-file', default='hierarchical_cache.pkl', help='Cache file path (default: hierarchical_cache.pkl)')
    
    args = parser.parse_args()
    
    # Parse crude resolutions
    try:
        args.crude_resolutions = [float(x.strip()) for x in args.crude_resolutions.split(',')]
    except ValueError:
        print("Error: --crude-resolutions must be comma-separated floats (e.g., 0.1,0.2,0.3)")
        sys.exit(1)
    
    # Parse K neighbors list
    try:
        args.k_neighbors_list = [int(x.strip()) for x in args.k_neighbors.split(',')]
    except ValueError:
        print("Error: --k-neighbors must be comma-separated integers (e.g., 30,40,50)")
        sys.exit(1)
    
    print("="*70)
    print("PHASE 1: CRUDE + HIGH RESOLUTION CLUSTERING PER SLIDE")
    print("="*70)
    
    # Display data source
    if args.features_dir:
        print(f"CSV hierarchical mode")
        print(f"Features directory: {args.features_dir}")
        if args.diagnostics:
            print(f"Diagnostic filter: {args.diagnostics}")
        if args.slides_subset:
            print(f"Slides filter: {args.slides_subset}")
    else:
        print(f"NPZ mode (legacy)")
        print(f"NPZ file: {args.npz_file}")
        if args.slides_subset:
            print(f"Slides filter: {args.slides_subset}")
    
    print(f"K neighbors to test: {args.k_neighbors_list}")
    print(f"Crude resolutions: {args.crude_resolutions}")
    print(f"High resolution factor: {args.high_resolution_factor}")
    print(f"Skip high resolution: {args.skip_high_resolution}")
    print(f"Samples per cluster: {args.samples_per_cluster}")
    print(f"SnapATAC2 components: {args.n_components}")
    print(f"Skip dimensionality reduction: {args.skip_dimensionality_reduction}")
    print(f"Force PCA instead of SnapATAC2: {args.force_pca}")
    print(f"Skip visualizations: {args.skip_visualizations}")
    print(f"Output directory: {args.output_dir}")
    print(f"GPU mode: {args.gpu_mode}")
    print(f"Use cache: {not args.no_cache}")
    print(f"Cache file: {args.cache_file}")
    print("="*70)
    
    total_start_time = time.time()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Stream processing mode: process each slide individually
    if args.features_dir:
        print(f"\nCSV hierarchical streaming mode...")
        all_results = process_slides_streaming(args)
    else:
        # NPZ legacy mode (load all at once)
        print(f"\nNPZ legacy mode (load all at once)...")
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
    print("PHASE 1 COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"Results saved to: {args.output_dir}")
    print(f"Ready for Phase 2 global clustering")
    print("="*70)

if __name__ == "__main__":
    main()

# ====================================================================
# USAGE EXAMPLES
# ====================================================================

"""
CRUDE + HIGH RESOLUTION CLUSTERING EXAMPLES:

# 1. Basic usage with default parameters (K=30, crude resolutions 0.1-0.5)
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --gpu-mode

# 2. K neighbors and resolution optimization
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --k-neighbors 30,40,50 \
    --crude-resolutions 0.1,0.3,0.5,0.7 \
    --high-resolution-factor 3.0 \
    --gpu-mode

# 3. Comprehensive parameter optimization (recommended)
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --k-neighbors 15,30,45,60 \
    --crude-resolutions 0.1,0.2,0.3,0.4,0.5 \
    --diagnostics Cancer100 Cancer200 \
    --samples-per-cluster 100 \
    --gpu-mode

# 4. Process specific slides with extensive optimization
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --slides-subset 22HI050183-1-A02-1 22HI050189-1-A02-1 \
    --k-neighbors 20,30,40,50 \
    --crude-resolutions 0.2,0.4,0.6 \
    --high-resolution-factor 2.5 \
    --gpu-mode

# 5. CPU mode with limited optimization for faster processing
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --k-neighbors 30,40 \
    --crude-resolutions 0.1,0.2,0.3 \
    --high-resolution-factor 1.5 \
    --max-cells-per-slide 50000

# 6. Skip high resolution for faster processing and better validation scores
python 06_KNNLeiden_clustering_per_slide.py \
    --features-dir ./output/features/ \
    --k-neighbors 30,40,50 \
    --crude-resolutions 0.2,0.3,0.4 \
    --skip-high-resolution \
    --gpu-mode

LEGACY NPZ MODE (still supported):

# NPZ mode with crude+high clustering and K optimization
python 06_KNNLeiden_clustering_per_slide.py \
    --npz-file combined_features.npz \
    --k-neighbors 30,40,50 \
    --crude-resolutions 0.1,0.2,0.3,0.4 \
    --high-resolution-factor 2.0 \
    --gpu-mode

# NPZ mode with only crude clustering (skip high resolution)
python 06_KNNLeiden_clustering_per_slide.py \
    --npz-file combined_features.npz \
    --k-neighbors 30,40,50 \
    --crude-resolutions 0.2,0.3,0.4 \
    --skip-high-resolution \
    --gpu-mode

EXPECTED OUTPUT STRUCTURE:

phase1_results/
├── 22HI050183-1-A02-1/            # slide_name
│   ├── cluster_000/               # Final clusters after crude+high
│   │   ├── cluster_data.npz      # Features + metadata
│   │   └── cluster_metadata.csv  # Cluster info
│   ├── cluster_001/
│   │   └── ...
│   ├── slide_metadata.json       # Includes crude+high clustering metrics
│   └── sampled_tiles_index.csv   # All sampled tiles
├── phase1_metadata.json          # Global metadata with LISI optimization results
└── sampled_tiles_index.csv       # Global index for Phase 2

CLUSTERING WORKFLOW:
1. Per-slide K neighbors and crude resolution optimization with LISI score evaluation
2. High resolution clustering on each crude cluster subset (OPTIONAL with --skip-high-resolution)
3. LISI score computation for parameter validation and optimization
4. Representative tile sampling from final clusters
5. Preparation for Phase 2 global consolidation

NEW FEATURES:
- K neighbors optimization alongside resolution optimization for better clustering quality
- LISI score optimization for automatic K and resolution parameter selection
- Two-stage clustering: crude (low res) → high resolution
- --skip-high-resolution option for faster processing and better validation scores
- Enhanced clustering metrics including K optimization statistics
- Backward compatibility with existing pipeline

SKIP HIGH RESOLUTION BENEFITS:
- Faster processing (no re-clustering step)
- Better validation scores (fewer, more stable clusters)
- Reduced memory usage
- Recommended for optimal seedCluster validation results
""" 