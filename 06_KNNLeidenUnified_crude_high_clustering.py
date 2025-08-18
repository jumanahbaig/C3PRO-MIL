#!/usr/bin/env python3
"""
Unified Crude + High Resolution Clustering - Direct Approach

This script implements the original recommendation for crude + high resolution clustering:
1. Load ALL data at once (no per-slide fragmentation)
2. Perform crude clustering with LISI optimization on the full dataset
3. For each crude cluster, perform high resolution clustering
4. Use seedCluster validation to optimize parameters and assess reproducibility

This approach maintains global structure and avoids the fragmentation issues
of the per-slide → global consolidation approach.

Usage:
    python unified_crude_high_clustering.py \
        --features-dir ./output/features/ \
        --crude-resolutions 0.1,0.2,0.3,0.4,0.5 \
        --high-resolution-factor 1.5 \
        --k-neighbors 30 \
        --gpu-mode

Key Advantages:
    - Maintains global cell neighborhood structure
    - Direct crude + high clustering without fragmentation
    - LISI optimization on full dataset
    - seedCluster validation with >90% target reproducibility
    - GPU acceleration with intelligent memory management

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
from collections import defaultdict
warnings.filterwarnings("ignore")

def convert_numpy_types_for_json(obj):
    """Convert NumPy types to Python native types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {str(k) if not isinstance(k, (str, int, float, bool, type(None))) else k: 
                convert_numpy_types_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types_for_json(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types_for_json(item) for item in obj)
    else:
        return obj

# LISI score computation
try:
    from sklearn.metrics.pairwise import pairwise_distances
    from scipy.spatial.distance import pdist, squareform
    LISI_AVAILABLE = True
    print("✅ LISI score computation available")
except ImportError:
    LISI_AVAILABLE = False
    print("❌ LISI score computation not available")

# seedCluster implementation
try:
    from scipy.stats import pearsonr, spearmanr
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    SEED_CLUSTER_AVAILABLE = True
    print("✅ seedCluster validation available")
except ImportError:
    SEED_CLUSTER_AVAILABLE = False
    print("❌ seedCluster validation not available")

# Core ML and graph libraries
try:
    import scanpy as sc
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import silhouette_score
    from scipy.sparse import csr_matrix
    SCANPY_AVAILABLE = True
    print("✅ Scanpy + igraph available for Leiden clustering")
except ImportError as e:
    print(f"❌ Scanpy/igraph not available: {e}")
    print("Install with: pip install scanpy igraph-python leidenalg")
    sys.exit(1)

# Visualization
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
    print("⚠️  Visualization libraries not available")

# Statistical analysis imports
try:
    from scipy.stats import fisher_exact, chi2_contingency
    SCIPY_AVAILABLE = True
    print("✅ Scipy available for statistical tests")
except ImportError:
    SCIPY_AVAILABLE = False
    print("❌ Scipy not available - statistical tests will be limited")

# GPU acceleration imports (optional)
try:
    from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
    import cupy as cp
    GPU_AVAILABLE = True
    print("✅ GPU libraries (cuML) loaded successfully")
except ImportError:
    GPU_AVAILABLE = False
    print("❌ GPU libraries not available - using CPU fallback")

# Rapids-singlecell for GPU Leiden (optional)
try:
    import rapids_singlecell as rsc
    GPU_LEIDEN_AVAILABLE = True
    print("✅ Rapids-singlecell available for GPU Leiden clustering")
except ImportError:
    GPU_LEIDEN_AVAILABLE = False
    print("❌ Rapids-singlecell not available - using CPU Leiden")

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

def extract_diagnostic_category(diagnostic_name):
    """Extract diagnostic category from diagnostic name"""
    if diagnostic_name.startswith('Cancer'):
        return 'Cancer'
    elif diagnostic_name.startswith('NoCancer'):
        return 'NoCancer'
    else:
        return 'Unknown'

def extract_diagnostic_subtype(diagnostic_name):
    """Extract diagnostic subtype from diagnostic name"""
    import re
    match = re.search(r'(\d+)$', diagnostic_name)
    return match.group(1) if match else 'Unknown'

def load_all_features_unified(features_dir, diagnostics_filter=None, slides_filter=None, max_cells=None):
    """
    Load ALL features from hierarchical CSV structure at once
    
    This is the key difference: we load everything into memory at once
    to maintain global structure for proper clustering.
    
    Args:
        features_dir: Directory containing diagnostic subdirectories with CSV files
        diagnostics_filter: List of diagnostics to include (None = all)
        slides_filter: List of slides to include (None = all)
        max_cells: Maximum number of cells to load (None = all, for memory management)
    
    Returns:
        features: np.array (N_total_cells, feature_dim)
        sample_info: pd.DataFrame with slide_name, diagnostic, etc.
    """
    
    print(f"🔄 UNIFIED LOADING: Loading ALL features at once")
    print(f"   📂 Source: {features_dir}")
    if diagnostics_filter:
        print(f"   🔍 Diagnostic filter: {diagnostics_filter}")
    if slides_filter:
        print(f"   🔍 Slides filter: {slides_filter}")
    if max_cells:
        print(f"   ⚡ Max cells limit: {max_cells:,}")
    
    features_path = Path(features_dir)
    if not features_path.exists():
        print(f"❌ Directory not found: {features_dir}")
        sys.exit(1)
    
    start_time = time.time()
    
    # 1. Scan all CSV files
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
        print(f"❌ No CSV files found")
        sys.exit(1)
    
    # Display scan results
    print(f"   📊 Found diagnostic directories:")
    total_files = 0
    for diag_name, stats in diagnostic_stats.items():
        print(f"     • {diag_name}: {stats['slides']} slides")
        total_files += stats['slides']
    print(f"   📊 Total slides to load: {total_files}")
    
    # 2. Load ALL data
    print(f"\n🔄 Loading ALL {len(csv_files)} CSV files into unified dataset...")
    all_features = []
    all_sample_info = []
    total_cells = 0
    
    for file_idx, csv_info in enumerate(csv_files, 1):
        if file_idx % 10 == 0 or file_idx == len(csv_files):
            print(f"\r   Progress: {file_idx}/{len(csv_files)} files loaded ({total_cells:,} cells so far)", end="", flush=True)
        
        try:
            df = pd.read_csv(csv_info['path'])
            
            # Extract features
            feature_cols = [col for col in df.columns if col.startswith('dim_')]
            if not feature_cols:
                continue
            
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
                'global_cell_index': range(total_cells, total_cells + len(features))
            })
            
            all_features.append(features)
            all_sample_info.append(sample_info)
            total_cells += len(features)
            
            # Early stop if max_cells reached
            if max_cells and total_cells >= max_cells:
                print(f"\n   ⚡ Reached max_cells limit ({max_cells:,}), stopping early")
                break
                
        except Exception as e:
            continue
    
    print()  # New line after progress
    
    if not all_features:
        print(f"❌ No valid features loaded")
        sys.exit(1)
    
    # 3. Combine all data
    print(f"🔗 Combining unified dataset...")
    combined_features = np.vstack(all_features)
    combined_sample_info = pd.concat(all_sample_info, ignore_index=True)
    
    # Apply max_cells limit if needed
    if max_cells and len(combined_features) > max_cells:
        print(f"   ⚡ Subsampling from {len(combined_features):,} to {max_cells:,} cells")
        indices = np.random.choice(len(combined_features), max_cells, replace=False)
        indices = np.sort(indices)  # Maintain some order
        combined_features = combined_features[indices]
        combined_sample_info = combined_sample_info.iloc[indices].reset_index(drop=True)
    
    load_time = time.time() - start_time
    
    print(f"✅ UNIFIED DATASET LOADED in {load_time:.1f}s")
    print(f"   📊 Final shape: {combined_features.shape}")
    print(f"   📊 Total cells: {len(combined_features):,}")
    print(f"   📊 Features: {combined_features.shape[1]}")
    print(f"   📊 Data size: {combined_features.nbytes / 1e9:.1f} GB")
    print(f"   📊 Unique slides: {combined_sample_info['slide_name'].nunique()}")
    print(f"   📊 Unique diagnostics: {combined_sample_info['diagnostic'].nunique()}")
    
    # Display diagnostic distribution
    print(f"\n📊 Unified diagnostic distribution:")
    diagnostic_counts = combined_sample_info['diagnostic'].value_counts()
    for diagnostic, count in diagnostic_counts.items():
        category = combined_sample_info[combined_sample_info['diagnostic'] == diagnostic]['diagnostic_category'].iloc[0]
        slides = combined_sample_info[combined_sample_info['diagnostic'] == diagnostic]['slide_name'].nunique()
        percentage = (count / len(combined_sample_info)) * 100
        print(f"   {diagnostic} ({category}): {count:,} cells ({percentage:.1f}%) from {slides} slides")
    
    return combined_features, combined_sample_info

def compute_lisi_score_gpu(features, cluster_labels, k_neighbors=30):
    """GPU-accelerated LISI computation"""
    print(f"      🚀 Computing LISI scores (GPU)...")
    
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
        
        # Process in chunks
        chunk_size = min(10000, n_cells)
        n_chunks = (n_cells + chunk_size - 1) // chunk_size
        
        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min((chunk_idx + 1) * chunk_size, n_cells)
            
            # Progress update
            if chunk_idx % 10 == 0:
                print(f"\r      LISI progress: {end_idx:,}/{n_cells:,} cells ({end_idx/n_cells*100:.1f}%)", end="", flush=True)
            
            chunk_indices = indices_gpu[start_idx:end_idx]
            chunk_distances = distances_gpu[start_idx:end_idx]
            
            # Vectorized computation for chunk
            for i in range(chunk_indices.shape[0]):
                global_idx = start_idx + i
                neighbor_labels = cluster_labels_gpu[chunk_indices[i]]
                neighbor_distances = chunk_distances[i]
                
                # Compute weights
                sigma = cp.median(neighbor_distances) / 3.0
                if sigma == 0:
                    sigma = 1.0
                weights = cp.exp(-neighbor_distances**2 / (2 * sigma**2))
                weights = weights / cp.sum(weights)
                
                # Compute Simpson's index
                unique_labels = cp.unique(neighbor_labels)
                simpson_index = 0.0
                
                for label in unique_labels:
                    label_mask = neighbor_labels == label
                    label_weights = weights[label_mask]
                    simpson_index += cp.sum(label_weights)**2
                
                # LISI is 1 / Simpson's index
                lisi_scores_gpu[global_idx] = 1.0 / simpson_index if simpson_index > 0 else 1.0
        
        print()  # New line after progress
        
        # Transfer back to CPU
        lisi_scores = cp.asnumpy(lisi_scores_gpu)
        
        # Cleanup GPU memory
        del features_gpu, cluster_labels_gpu, distances_gpu, indices_gpu, lisi_scores_gpu
        GPUMemoryManager.cleanup_gpu_memory()
        
        print(f"      ✅ GPU LISI computation completed")
        return lisi_scores
        
    except Exception as e:
        print(f"\n      ⚠️  GPU LISI failed: {e}")
        return None

def compute_lisi_score_cpu(features, cluster_labels, k_neighbors=30):
    """CPU fallback LISI computation"""
    print(f"      💾 Computing LISI scores (CPU)...")
    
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
    
    # Progress tracking
    progress_interval = max(1000, n_cells // 100)
    
    for i in range(n_cells):
        if i % progress_interval == 0 or i == n_cells - 1:
            print(f"\r      LISI progress: {i+1:,}/{n_cells:,} cells ({(i+1)/n_cells*100:.1f}%)", end="", flush=True)
        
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
    
    print()  # New line after progress
    print(f"      ✅ CPU LISI computation completed")
    return lisi_scores

def compute_lisi_score(features, cluster_labels, k_neighbors=30, use_gpu=True):
    """Compute LISI score with GPU acceleration and CPU fallback"""
    if not LISI_AVAILABLE:
        print("❌ LISI computation not available")
        return None
    
    # Try GPU first if available and requested
    if use_gpu and GPU_AVAILABLE:
        lisi_scores = compute_lisi_score_gpu(features, cluster_labels, k_neighbors)
        if lisi_scores is not None:
            return lisi_scores
    
    # Fallback to CPU
    return compute_lisi_score_cpu(features, cluster_labels, k_neighbors)

def evaluate_clustering_with_lisi(features, cluster_labels, k_neighbors=30, use_gpu=True):
    """Evaluate clustering quality using LISI scores"""
    lisi_scores = compute_lisi_score(features, cluster_labels, k_neighbors, use_gpu=use_gpu)
    
    if lisi_scores is None:
        return None
    
    n_clusters = len(np.unique(cluster_labels))
    mean_lisi = np.mean(lisi_scores)
    normalized_lisi = mean_lisi / n_clusters  # KEY: Normalized LISI score
    
    return {
        'mean_lisi': mean_lisi,
        'normalized_lisi': normalized_lisi,
        'n_clusters': n_clusters,
        'lisi_scores': lisi_scores
    }

def create_unified_scanpy_object(features, sample_info, k_neighbors, use_gpu=True):
    """Create scanpy object for the unified dataset"""
    print(f"\n🧬 Creating Unified Scanpy Object")
    print(f"   📊 Total cells: {len(features):,}")
    print(f"   📊 Features: {features.shape[1]}")
    print(f"   📊 Memory: {features.nbytes / 1e9:.1f} GB")
    
    # Create AnnData object
    adata = sc.AnnData(X=features.astype('float32'))
    
    # Add metadata as observations
    for col in sample_info.columns:
        adata.obs[col] = sample_info[col].values
    
    print(f"   ✅ Scanpy object created")
    
    # Compute neighbors using scanpy/rapids
    print(f"   🔗 Computing unified neighbors graph (K={k_neighbors})...")
    start_time = time.time()
    
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:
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
        print(f"   ✅ Unified neighbors computed in {neighbors_time:.1f}s ({method})")
        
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

def perform_unified_leiden_clustering(adata, resolution=1.0, use_gpu=True):
    """Perform Leiden clustering on the unified dataset"""
    print(f"   🚀 Unified Leiden clustering (resolution={resolution:.2f})")
    print(f"   📊 Processing {adata.n_obs:,} cells")
    
    start_time = time.time()
    
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:
            print(f"      Using GPU Leiden clustering...")
            import rapids_singlecell as rsc
            rsc.tl.leiden(adata, resolution=resolution, key_added='leiden')
            leiden_labels = adata.obs['leiden'].astype(int).values
            method = "GPU"
        else:
            print(f"      Using CPU Leiden clustering...")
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
        
        print(f"      ✅ Unified Leiden completed in {clustering_time:.1f}s ({method})")
        print(f"      📊 Clusters found: {n_clusters}")
        print(f"      📊 Largest cluster: {max(counts):,} cells")
        print(f"      📊 Smallest cluster: {min(counts):,} cells")
        print(f"      📊 Average cluster size: {np.mean(counts):.1f} cells")
        
        return leiden_labels, {
            'n_clusters': int(n_clusters),
            'clustering_time': float(clustering_time),
            'cluster_sizes': [int(x) for x in counts],
            'method': method,
            'resolution': float(resolution),
            'cluster_distribution': [(int(cluster_id), int(count)) for cluster_id, count in zip(unique_clusters, counts)]
        }
        
    except Exception as e:
        print(f"   ❌ Unified Leiden clustering failed: {e}")
        raise

def perform_crude_clustering_optimization(adata, crude_resolutions, k_neighbors=30, use_gpu=True):
    """
    Perform crude clustering with LISI optimization on the FULL UNIFIED dataset
    
    This is the key change: we do crude clustering on ALL data at once,
    not fragmented per-slide data.
    """
    print(f"\n🔧 CRUDE CLUSTERING OPTIMIZATION (Unified Dataset)")
    print(f"   📊 Testing resolutions: {crude_resolutions}")
    print(f"   📊 Total cells: {adata.n_obs:,}")
    
    optimization_results = []
    best_score = -np.inf
    optimal_resolution = crude_resolutions[0]
    best_crude_labels = None
    
    for i, resolution in enumerate(crude_resolutions, 1):
        print(f"   [{i}/{len(crude_resolutions)}] Testing crude resolution {resolution:.2f}...")
        
        # Perform clustering on full dataset
        leiden_labels, clustering_metrics = perform_unified_leiden_clustering(
            adata, resolution=resolution, use_gpu=use_gpu
        )
        
        # Compute LISI scores on full dataset
        print(f"      Computing LISI scores...")
        lisi_metrics = evaluate_clustering_with_lisi(
            adata.X, leiden_labels, k_neighbors=k_neighbors, use_gpu=use_gpu
        )
        
        if lisi_metrics is not None:
            score = lisi_metrics['normalized_lisi']  # KEY: Use normalized LISI
            print(f"      ✅ LISI - Mean: {lisi_metrics['mean_lisi']:.3f}, "
                  f"Normalized: {score:.3f}, Clusters: {lisi_metrics['n_clusters']}")
            
            optimization_results.append({
                'resolution': resolution,
                'n_clusters': lisi_metrics['n_clusters'],
                'mean_lisi': lisi_metrics['mean_lisi'],
                'normalized_lisi': score,
                'clustering_metrics': clustering_metrics
            })
            
            if score > best_score:
                best_score = score
                optimal_resolution = resolution
                best_crude_labels = leiden_labels.copy()
        else:
            print(f"      ❌ LISI computation failed")
    
    print(f"\n   🎯 OPTIMAL CRUDE RESOLUTION: {optimal_resolution:.2f}")
    print(f"   📊 Best normalized LISI: {best_score:.3f}")
    print(f"   📊 Clusters: {len(np.unique(best_crude_labels))}")
    
    return optimal_resolution, best_crude_labels, optimization_results

def perform_high_resolution_clustering_on_crude_clusters(adata, crude_labels, optimal_crude_resolution, 
                                                        resolution_factor=1.5, k_neighbors=30, use_gpu=True):
    """
    Perform high resolution clustering on each crude cluster subset
    
    This follows the original recommendation: loop through each crude cluster
    and run secondary clustering with higher resolution.
    """
    print(f"\n🔬 HIGH RESOLUTION CLUSTERING ON CRUDE CLUSTERS")
    print(f"   📊 Base resolution: {optimal_crude_resolution:.2f}")
    print(f"   📊 High resolution factor: {resolution_factor}x")
    high_resolution = optimal_crude_resolution * resolution_factor
    print(f"   📊 High resolution: {high_resolution:.2f}")
    
    unique_crude_clusters = np.unique(crude_labels)
    print(f"   📊 Crude clusters to process: {len(unique_crude_clusters)}")
    
    # Initialize final labels array
    final_labels = np.zeros_like(crude_labels) - 1
    high_clustering_results = []
    global_cluster_counter = 0
    
    for i, crude_cluster_id in enumerate(unique_crude_clusters, 1):
        crude_mask = crude_labels == crude_cluster_id
        crude_indices = np.where(crude_mask)[0]
        cluster_size = len(crude_indices)
        
        print(f"\n   [{i}/{len(unique_crude_clusters)}] Crude cluster {crude_cluster_id}: {cluster_size:,} cells")
        
        if cluster_size < 50:  # Skip very small clusters
            print(f"      ⚠️  Skipping (too small: {cluster_size} < 50 cells)")
            final_labels[crude_mask] = global_cluster_counter
            global_cluster_counter += 1
            continue
        
        # Create subset for this crude cluster
        adata_subset = adata[crude_indices].copy()
        
        # Recompute neighbors for the subset
        try:
            if use_gpu and GPU_LEIDEN_AVAILABLE:
                import rapids_singlecell as rsc
                rsc.pp.neighbors(adata_subset, n_neighbors=min(k_neighbors, cluster_size-1))
            else:
                sc.pp.neighbors(adata_subset, n_neighbors=min(k_neighbors, cluster_size-1))
        except Exception as e:
            print(f"      ⚠️  Neighbors computation failed: {e}, assigning single cluster")
            final_labels[crude_mask] = global_cluster_counter
            global_cluster_counter += 1
            continue
        
        # Perform high resolution clustering on subset
        try:
            high_labels, high_metrics = perform_unified_leiden_clustering(
                adata_subset, resolution=high_resolution, use_gpu=use_gpu
            )
            
            # Compute LISI scores for high resolution clustering
            print(f"      Computing LISI scores for high resolution...")
            lisi_metrics = evaluate_clustering_with_lisi(
                adata_subset.X, high_labels, k_neighbors=min(k_neighbors, cluster_size-1), use_gpu=use_gpu
            )
            
            # Map high resolution labels to global space
            mapped_labels = high_labels + global_cluster_counter
            final_labels[crude_mask] = mapped_labels
            global_cluster_counter += len(np.unique(high_labels))
            
            # Store metrics
            high_result = {
                'crude_cluster_id': int(crude_cluster_id),
                'cluster_size': cluster_size,
                'high_resolution': high_resolution,
                'n_high_clusters': len(np.unique(high_labels)),
                'clustering_metrics': high_metrics,
                'lisi_metrics': lisi_metrics
            }
            high_clustering_results.append(high_result)
            
            if lisi_metrics is not None:
                print(f"      ✅ High res - Mean LISI: {lisi_metrics['mean_lisi']:.3f}, "
                      f"Normalized: {lisi_metrics['normalized_lisi']:.3f}, "
                      f"High clusters: {lisi_metrics['n_clusters']}")
            
        except Exception as e:
            print(f"      ❌ High resolution clustering failed: {e}")
            final_labels[crude_mask] = global_cluster_counter
            global_cluster_counter += 1
    
    print(f"\n   ✅ HIGH RESOLUTION CLUSTERING COMPLETED")
    print(f"   📊 Total final clusters: {len(np.unique(final_labels))}")
    print(f"   📊 Crude → High expansion: {len(unique_crude_clusters)} → {len(np.unique(final_labels))}")
    
    return final_labels, high_clustering_results

def seed_cluster_assignment(query_features, reference_features, reference_labels, 
                          method='euclidean', use_pca=True, n_components=50, scale_data=True, use_gpu=True):
    """
    Assign cluster labels to query data based on reference clustering
    
    This implements the seedCluster validation as recommended.
    """
    if not SEED_CLUSTER_AVAILABLE:
        print("❌ seedCluster not available")
        return None
    
    print(f"      🎯 seedCluster assignment ({method}, PCA={use_pca}, components={n_components})")
    
    # Preprocessing
    if scale_data:
        scaler = StandardScaler()
        reference_scaled = scaler.fit_transform(reference_features)
        query_scaled = scaler.transform(query_features)
    else:
        reference_scaled = reference_features.copy()
        query_scaled = query_features.copy()
    
    # PCA if requested
    if use_pca:
        n_components = min(n_components, reference_scaled.shape[1], reference_scaled.shape[0])
        pca = PCA(n_components=n_components)
        reference_pca = pca.fit_transform(reference_scaled)
        query_pca = pca.transform(query_scaled)
    else:
        reference_pca = reference_scaled
        query_pca = query_scaled
    
    # Compute cluster centroids
    unique_labels = np.unique(reference_labels)
    cluster_centroids = {}
    
    for label in unique_labels:
        mask = reference_labels == label
        centroid = np.mean(reference_pca[mask], axis=0)
        cluster_centroids[label] = centroid
    
    # Assign labels based on similarity to centroids
    predicted_labels = np.zeros(len(query_features), dtype=int)
    
    if method == 'euclidean' and use_gpu and GPU_AVAILABLE:
        try:
            import cupy as cp
            
            # Convert to GPU arrays
            query_gpu = cp.asarray(query_pca.astype('float32'))
            centroids_array = np.array([cluster_centroids[label] for label in sorted(cluster_centroids.keys())])
            centroids_gpu = cp.asarray(centroids_array.astype('float32'))
            labels_array = np.array(sorted(cluster_centroids.keys()))
            
            # Vectorized distance calculation on GPU
            distances_gpu = cp.linalg.norm(query_gpu[:, None, :] - centroids_gpu[None, :, :], axis=2)
            closest_indices_gpu = cp.argmin(distances_gpu, axis=1)
            closest_indices = cp.asnumpy(closest_indices_gpu)
            
            # Map indices back to labels
            predicted_labels = labels_array[closest_indices]
            
            # Cleanup GPU memory
            del query_gpu, centroids_gpu, distances_gpu, closest_indices_gpu
            GPUMemoryManager.cleanup_gpu_memory()
            
            return predicted_labels
            
        except Exception as e:
            print(f"      ⚠️  GPU seed cluster assignment failed: {e}, falling back to CPU...")
    
    # CPU fallback
    for i, query_point in enumerate(query_pca):
        best_label = None
        best_similarity = -np.inf
        
        for label, centroid in cluster_centroids.items():
            if method == 'euclidean':
                similarity = -np.linalg.norm(query_point - centroid)
            elif method == 'pearson':
                similarity, _ = pearsonr(query_point, centroid)
                similarity = similarity if not np.isnan(similarity) else -1
            elif method == 'spearman':
                similarity, _ = spearmanr(query_point, centroid)
                similarity = similarity if not np.isnan(similarity) else -1
            else:
                raise ValueError(f"Unknown method: {method}")
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_label = label
        
        predicted_labels[i] = best_label
    
    return predicted_labels

def validate_clustering_reproducibility(features, labels, method='euclidean', 
                                     use_pca=True, n_components=50, test_fraction=0.2, 
                                     scale_data=True, use_gpu=True):
    """
    Validate clustering reproducibility using seedCluster approach
    
    Target: >90% reproducibility as recommended
    """
    print(f"   🔬 seedCluster validation ({method}, test_fraction={test_fraction})")
    
    n_samples = len(features)
    n_test = int(n_samples * test_fraction)
    
    # Random split
    np.random.seed(42)
    test_indices = np.random.choice(n_samples, n_test, replace=False)
    train_indices = np.setdiff1d(np.arange(n_samples), test_indices)
    
    train_features = features[train_indices]
    train_labels = labels[train_indices]
    test_features = features[test_indices]
    test_labels = labels[test_indices]
    
    # Predict test labels
    predicted_labels = seed_cluster_assignment(
        test_features, train_features, train_labels,
        method=method, use_pca=use_pca, n_components=n_components, 
        scale_data=scale_data, use_gpu=use_gpu
    )
    
    if predicted_labels is None:
        return None, None
    
    # Calculate accuracy
    accuracy = np.mean(predicted_labels == test_labels)
    
    # Detailed metrics per cluster
    unique_labels = np.unique(labels)
    confusion_metrics = {}
    
    for label in unique_labels:
        true_mask = test_labels == label
        pred_mask = predicted_labels == label
        
        true_positive = np.sum(true_mask & pred_mask)
        false_positive = np.sum(~true_mask & pred_mask)
        false_negative = np.sum(true_mask & ~pred_mask)
        
        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0
        
        confusion_metrics[label] = {
            'precision': precision,
            'recall': recall,
            'support': np.sum(true_mask)
        }
    
    print(f"      📊 Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
    if accuracy > 0.9:
        print(f"      ✅ Excellent reproducibility (>90%)")
    elif accuracy > 0.8:
        print(f"      ⚠️  Good reproducibility (>80%)")
    else:
        print(f"      ❌ Poor reproducibility (<80%)")
    
    return accuracy, confusion_metrics

def optimize_seed_cluster_parameters(features, labels, use_gpu=True):
    """
    Optimize seedCluster parameters to find the best reproducibility
    
    Test combinations of method, PCA settings, and scaling as recommended.
    """
    print(f"\n🎯 SEEDCLUSTER PARAMETER OPTIMIZATION")
    print(f"   📊 Testing parameter combinations for >90% reproducibility...")
    
    # Parameter combinations to test
    methods = ['euclidean', 'pearson', 'spearman']
    use_pca_options = [True, False]
    pca_components = [30, 50, 100]
    scale_options = [True, False]
    test_fractions = [0.1, 0.15, 0.2]
    
    optimization_results = []
    best_accuracy = 0
    best_params = None
    
    total_combinations = len(methods) * len(use_pca_options) * len(pca_components) * len(scale_options) * len(test_fractions)
    print(f"   📊 Total combinations to test: {total_combinations}")
    
    combination_count = 0
    
    for method in methods:
        for use_pca in use_pca_options:
            for n_components in pca_components:
                if not use_pca and n_components != pca_components[0]:  # Skip PCA components if not using PCA
                    continue
                for scale_data in scale_options:
                    for test_fraction in test_fractions:
                        combination_count += 1
                        
                        print(f"\n   [{combination_count}/{total_combinations}] Testing: {method}, PCA={use_pca}, "
                              f"components={n_components}, scale={scale_data}, test_frac={test_fraction}")
                        
                        try:
                            accuracy, confusion_metrics = validate_clustering_reproducibility(
                                features, labels, 
                                method=method, 
                                use_pca=use_pca, 
                                n_components=n_components,
                                test_fraction=test_fraction,
                                scale_data=scale_data,
                                use_gpu=use_gpu
                            )
                            
                            if accuracy is not None:
                                optimization_results.append({
                                    'method': method,
                                    'use_pca': use_pca,
                                    'n_components': n_components,
                                    'scale_data': scale_data,
                                    'test_fraction': test_fraction,
                                    'accuracy': accuracy,
                                    'confusion_metrics': confusion_metrics
                                })
                                
                                if accuracy > best_accuracy:
                                    best_accuracy = accuracy
                                    best_params = {
                                        'method': method,
                                        'use_pca': use_pca,
                                        'n_components': n_components,
                                        'scale_data': scale_data,
                                        'test_fraction': test_fraction
                                    }
                                    
                                print(f"      Accuracy: {accuracy:.3f} ({'BEST!' if accuracy == best_accuracy else 'ok'})")
                            else:
                                print(f"      Failed")
                                
                        except Exception as e:
                            print(f"      Error: {e}")
    
    print(f"\n   🏆 BEST SEEDCLUSTER PARAMETERS:")
    if best_params:
        print(f"      Method: {best_params['method']}")
        print(f"      Use PCA: {best_params['use_pca']}")
        print(f"      PCA components: {best_params['n_components']}")
        print(f"      Scale data: {best_params['scale_data']}")
        print(f"      Test fraction: {best_params['test_fraction']}")
        print(f"      Best accuracy: {best_accuracy:.3f} ({best_accuracy*100:.1f}%)")
        
        if best_accuracy > 0.9:
            print(f"      ✅ TARGET ACHIEVED: >90% reproducibility!")
        elif best_accuracy > 0.8:
            print(f"      ⚠️  Good but not optimal: >80% reproducibility")
        else:
            print(f"      ❌ Poor reproducibility: Consider adjusting clustering parameters")
    else:
        print(f"      ❌ No valid results obtained")
    
    return best_params, best_accuracy, optimization_results

def create_visualizations(features, crude_labels, final_labels, sample_info, output_dir):
    """Create comprehensive visualizations of the clustering results"""
    if not VISUALIZATION_AVAILABLE:
        print(f"\n⚠️  Visualization libraries not available - skipping")
        return
    
    print(f"\n🎨 CREATING VISUALIZATIONS")
    
    # Use subset for visualization if dataset is very large
    viz_size = min(50000, len(features))
    if len(features) > viz_size:
        print(f"   📊 Using {viz_size:,} cells for visualization (subset of {len(features):,})")
        viz_indices = np.random.choice(len(features), viz_size, replace=False)
        viz_features = features[viz_indices]
        viz_crude = crude_labels[viz_indices]
        viz_final = final_labels[viz_indices]
        viz_info = sample_info.iloc[viz_indices]
    else:
        viz_features = features
        viz_crude = crude_labels
        viz_final = final_labels
        viz_info = sample_info
    
    # Dimensionality reduction for visualization
    print(f"   🔄 Computing 2D projection...")
    
    if UMAP_AVAILABLE and len(viz_features) > 1000:
        print(f"      Using UMAP for 2D projection...")
        reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        embedding_2d = reducer.fit_transform(viz_features)
        method = "UMAP"
    else:
        print(f"      Using t-SNE for 2D projection...")
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(viz_features)//4))
        embedding_2d = reducer.fit_transform(viz_features)
        method = "t-SNE"
    
    # Save 2D coordinates
    coordinates_df = pd.DataFrame({
        'x': embedding_2d[:, 0],
        'y': embedding_2d[:, 1],
        'crude_cluster': viz_crude,
        'final_cluster': viz_final
    })
    coordinates_df.to_csv(Path(output_dir) / f'{method.lower()}_coordinates.csv', index=False)
    
    # Create visualization plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Crude clusters
    ax1 = axes[0, 0]
    scatter1 = ax1.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=viz_crude, cmap='tab20', s=1, alpha=0.7)
    ax1.set_title(f'Crude Clusters ({len(np.unique(viz_crude))} clusters)')
    ax1.set_xlabel(f'{method} 1')
    ax1.set_ylabel(f'{method} 2')
    plt.colorbar(scatter1, ax=ax1, shrink=0.8)
    
    # Plot 2: Final clusters
    ax2 = axes[0, 1]
    scatter2 = ax2.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=viz_final, cmap='tab20', s=1, alpha=0.7)
    ax2.set_title(f'Final Clusters ({len(np.unique(viz_final))} clusters)')
    ax2.set_xlabel(f'{method} 1')
    ax2.set_ylabel(f'{method} 2')
    plt.colorbar(scatter2, ax=ax2, shrink=0.8)
    
    # Plot 3: Diagnostic distribution
    ax3 = axes[1, 0]
    if 'diagnostic_category' in viz_info.columns:
        diagnostic_categories = viz_info['diagnostic_category'].values
        for diagnostic in np.unique(diagnostic_categories):
            if pd.notna(diagnostic):
                diagnostic_mask = diagnostic_categories == diagnostic
                if diagnostic_mask.any():
                    color = '#d62728' if 'Cancer' in str(diagnostic) else '#1f77b4'
                    label = str(diagnostic)
                    count = diagnostic_mask.sum()
                    ax3.scatter(embedding_2d[diagnostic_mask, 0], embedding_2d[diagnostic_mask, 1], 
                               c=color, label=f'{label} ({count:,})', s=1, alpha=0.7)
        
        ax3.set_title(f'Diagnostic Distribution')
        ax3.set_xlabel(f'{method} 1')
        ax3.set_ylabel(f'{method} 2')
        ax3.legend()
    else:
        ax3.text(0.5, 0.5, 'No diagnostic information\navailable', 
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Diagnostic Distribution')
    
    # Plot 4: Slide distribution (top slides only)
    ax4 = axes[1, 1]
    if 'slide_name' in viz_info.columns:
        slide_counts = viz_info['slide_name'].value_counts()
        top_slides = slide_counts.head(10).index
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(top_slides)))
        for i, slide in enumerate(top_slides):
            slide_mask = viz_info['slide_name'] == slide
            if slide_mask.any():
                count = slide_mask.sum()
                ax4.scatter(embedding_2d[slide_mask, 0], embedding_2d[slide_mask, 1], 
                           c=[colors[i]], label=f'{slide} ({count})', s=1, alpha=0.7)
        
        ax4.set_title(f'Top 10 Slides Distribution')
        ax4.set_xlabel(f'{method} 1')
        ax4.set_ylabel(f'{method} 2')
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    else:
        ax4.text(0.5, 0.5, 'No slide information\navailable', 
                ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        ax4.set_title('Slide Distribution')
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'unified_clustering_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Cluster size distribution plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Crude cluster sizes
    ax1 = axes[0]
    crude_unique, crude_counts = np.unique(viz_crude, return_counts=True)
    ax1.hist(crude_counts, bins=20, alpha=0.7, color='blue', edgecolor='black')
    ax1.set_xlabel('Cluster Size (number of cells)')
    ax1.set_ylabel('Frequency')
    ax1.set_title(f'Crude Cluster Size Distribution\n({len(crude_unique)} clusters)')
    ax1.grid(True, alpha=0.3)
    
    # Final cluster sizes
    ax2 = axes[1]
    final_unique, final_counts = np.unique(viz_final, return_counts=True)
    ax2.hist(final_counts, bins=20, alpha=0.7, color='red', edgecolor='black')
    ax2.set_xlabel('Cluster Size (number of cells)')
    ax2.set_ylabel('Frequency')
    ax2.set_title(f'Final Cluster Size Distribution\n({len(final_unique)} clusters)')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'cluster_size_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Visualizations saved")
    print(f"   📁 Files: unified_clustering_visualization.png, cluster_size_distributions.png")
    print(f"   📁 Coordinates: {method.lower()}_coordinates.csv")

def main():
    parser = argparse.ArgumentParser(description="Unified Crude + High Resolution Clustering - Direct Approach")
    
    # Data source
    parser.add_argument('--features-dir', required=True, help='Directory containing diagnostic subdirectories with CSV files')
    
    # Filtering arguments
    parser.add_argument('--diagnostics', nargs='+', help='Process only specific diagnostics (e.g., Cancer100 NoCancer200)')
    parser.add_argument('--slides-subset', nargs='+', help='Process only specific slides (by name)')
    parser.add_argument('--max-cells', type=int, help='Maximum number of cells to load (for memory management)')
    
    # Clustering parameters
    parser.add_argument('--k-neighbors', type=int, default=30, help='Number of KNN neighbors (default: 30)')
    parser.add_argument('--crude-resolutions', type=str, default='0.1,0.2,0.3,0.4,0.5', 
                       help='Comma-separated crude clustering resolutions to test (default: 0.1,0.2,0.3,0.4,0.5)')
    parser.add_argument('--high-resolution-factor', type=float, default=1.5, 
                       help='Multiplication factor for high resolution clustering (default: 1.5)')
    
    # Validation parameters
    parser.add_argument('--seed-cluster-validation', action='store_true', default=True,
                       help='Enable seedCluster validation for reproducibility (default: True)')
    parser.add_argument('--optimize-seed-cluster', action='store_true',
                       help='Optimize seedCluster parameters for best reproducibility')
    parser.add_argument('--target-reproducibility', type=float, default=0.9,
                       help='Target reproducibility threshold (default: 0.9 = 90%)')
    
    # Output and performance
    parser.add_argument('--output-dir', default='unified_clustering_results', help='Output directory')
    parser.add_argument('--gpu-mode', action='store_true', help='Enable GPU acceleration (auto-detect)')
    parser.add_argument('--skip-visualizations', action='store_true', help='Skip visualization generation')
    
    args = parser.parse_args()
    
    # Parse crude resolutions
    try:
        args.crude_resolutions = [float(x.strip()) for x in args.crude_resolutions.split(',')]
    except ValueError:
        print("Error: --crude-resolutions must be comma-separated floats")
        sys.exit(1)
    
    print("="*80)
    print("UNIFIED CRUDE + HIGH RESOLUTION CLUSTERING")
    print("="*80)
    print(f"Features directory: {args.features_dir}")
    if args.diagnostics:
        print(f"Diagnostic filter: {args.diagnostics}")
    if args.slides_subset:
        print(f"Slides filter: {args.slides_subset}")
    if args.max_cells:
        print(f"Max cells: {args.max_cells:,}")
    print(f"K neighbors: {args.k_neighbors}")
    print(f"Crude resolutions: {args.crude_resolutions}")
    print(f"High resolution factor: {args.high_resolution_factor}")
    print(f"seedCluster validation: {args.seed_cluster_validation}")
    print(f"Optimize seedCluster: {args.optimize_seed_cluster}")
    print(f"Target reproducibility: {args.target_reproducibility:.1%}")
    print(f"GPU mode: {args.gpu_mode}")
    print("="*80)
    
    total_start_time = time.time()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load ALL features at once (unified approach)
    print(f"\nSTEP 1: UNIFIED DATA LOADING")
    features, sample_info = load_all_features_unified(
        args.features_dir,
        diagnostics_filter=args.diagnostics,
        slides_filter=args.slides_subset,
        max_cells=args.max_cells
    )
    
    # Step 2: Create unified scanpy object
    print(f"\nSTEP 2: UNIFIED SCANPY OBJECT CREATION")
    adata = create_unified_scanpy_object(features, sample_info, args.k_neighbors, use_gpu=args.gpu_mode)
    
    # Step 3: Crude clustering with LISI optimization (on full dataset)
    print(f"\nSTEP 3: CRUDE CLUSTERING OPTIMIZATION (FULL DATASET)")
    optimal_crude_resolution, crude_labels, crude_optimization = perform_crude_clustering_optimization(
        adata, args.crude_resolutions, k_neighbors=args.k_neighbors, use_gpu=args.gpu_mode
    )
    
    # Step 4: High resolution clustering on crude cluster subsets
    print(f"\nSTEP 4: HIGH RESOLUTION CLUSTERING ON CRUDE CLUSTERS")
    final_labels, high_clustering_results = perform_high_resolution_clustering_on_crude_clusters(
        adata, crude_labels, optimal_crude_resolution, 
        resolution_factor=args.high_resolution_factor,
        k_neighbors=args.k_neighbors, use_gpu=args.gpu_mode
    )
    
    # Step 5: seedCluster validation (if enabled)
    validation_results = None
    if args.seed_cluster_validation:
        print(f"\nSTEP 5: SEEDCLUSTER VALIDATION")
        
        if args.optimize_seed_cluster:
            best_params, best_accuracy, validation_results = optimize_seed_cluster_parameters(
                features, final_labels, use_gpu=args.gpu_mode
            )
        else:
            # Use default parameters
            accuracy, confusion_metrics = validate_clustering_reproducibility(
                features, final_labels, use_gpu=args.gpu_mode
            )
            validation_results = {
                'default': {
                    'accuracy': accuracy,
                    'confusion_metrics': confusion_metrics
                }
            }
            best_accuracy = accuracy
        
        # Check if target reproducibility is achieved
        if validation_results and best_accuracy >= args.target_reproducibility:
            print(f"   🎯 TARGET REPRODUCIBILITY ACHIEVED: {best_accuracy:.1%} >= {args.target_reproducibility:.1%}")
        else:
            print(f"   ⚠️  Target reproducibility not achieved: {best_accuracy:.1%} < {args.target_reproducibility:.1%}")
            print(f"   💡 Consider adjusting clustering parameters or accepting lower reproducibility")
    
    # Step 6: Create visualizations (if enabled)
    if not args.skip_visualizations:
        print(f"\nSTEP 6: CREATING VISUALIZATIONS")
        create_visualizations(features, crude_labels, final_labels, sample_info, output_dir)
    
    # Calculate total time
    total_time = time.time() - total_start_time
    
    # Prepare results summary
    results_summary = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_processing_time': total_time,
        'approach': 'unified_crude_high',
        'data_source': {
            'features_dir': args.features_dir,
            'diagnostics_filter': args.diagnostics,
            'slides_filter': args.slides_subset,
            'max_cells': args.max_cells
        },
        'parameters': {
            'k_neighbors': args.k_neighbors,
            'crude_resolutions': args.crude_resolutions,
            'optimal_crude_resolution': optimal_crude_resolution,
            'high_resolution_factor': args.high_resolution_factor,
            'gpu_mode': args.gpu_mode
        },
        'results': {
            'total_cells_processed': len(features),
            'feature_dimensions': features.shape[1],
            'unique_slides': sample_info['slide_name'].nunique(),
            'unique_diagnostics': sample_info['diagnostic'].nunique(),
            'crude_clusters': len(np.unique(crude_labels)),
            'final_clusters': len(np.unique(final_labels)),
            'expansion_factor': len(np.unique(final_labels)) / len(np.unique(crude_labels))
        },
        'crude_optimization': crude_optimization,
        'high_clustering': high_clustering_results,
        'validation': validation_results
    }
    
    # Save main results
    print(f"\n💾 SAVING RESULTS")
    
    # Main results CSV
    results_df = sample_info.copy()
    results_df['crude_cluster_id'] = crude_labels
    results_df['final_cluster_id'] = final_labels
    results_df.to_csv(output_dir / 'unified_clustering_results.csv', index=False)
    
    # Metadata
    with open(output_dir / 'unified_metadata.json', 'w') as f:
        json.dump(convert_numpy_types_for_json(results_summary), f, indent=2)
    
    print(f"   ✅ Results saved to: {output_dir}")
    
    # Final summary
    print("\n" + "="*80)
    print("UNIFIED CLUSTERING COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"📊 Data processed: {len(features):,} cells from {sample_info['slide_name'].nunique()} slides")
    print(f"📊 Crude clusters: {len(np.unique(crude_labels))}")
    print(f"📊 Final clusters: {len(np.unique(final_labels))}")
    print(f"📊 Expansion factor: {len(np.unique(final_labels)) / len(np.unique(crude_labels)):.1f}x")
    if validation_results and best_accuracy:
        print(f"📊 Best reproducibility: {best_accuracy:.1%}")
        if best_accuracy >= args.target_reproducibility:
            print(f"✅ Target reproducibility achieved!")
        else:
            print(f"⚠️  Target reproducibility not achieved")
    print(f"⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"📁 Results: {output_dir}")
    print("="*80)

if __name__ == "__main__":
    main()
