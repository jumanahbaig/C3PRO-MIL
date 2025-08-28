#!/usr/bin/env python3
"""
Phase 2: Global Crude Clustering with iLISI Optimization
Consolidation of Phase 1 results with global crude clustering approach

This script aggregates representative tiles from Phase 1 clustering
and performs global crude clustering with iLISI optimization for final biological consolidation.

Usage:
    python 06_KNNLeiden_clustering_global.py \
        --phase1-dir phase1_results \
        --k-neighbors 40 \
        --crude-resolutions 0.1,0.2,0.3 \
        --output-dir global_clustering_results \
        --seed-cluster-validation \
        --gpu-mode
    
    # For terminal-only visualization (no .png files):
    python 06_KNNLeiden_clustering_global.py \
        --phase1-dir phase1_results \
        --skip-visualizations \
        --gpu-mode
    
    # Fast mode with fixed resolution (no optimization):
    python 06_KNNLeiden_clustering_global.py \
        --phase1-dir phase1_results \
        --skip-lisi-optimization \
        --crude-resolutions 0.2 \
        --skip-visualizations \
        --gpu-mode

Key Features:
    - Aggregates all Phase 1 sampled tiles (~100K-200K tiles expected)
    - Global crude clustering with iLISI optimization (batch effect aware)
    - SnapATAC2 dimensionality reduction with batch correction
    - seedCluster validation for reproducibility assessment
    - Traceability: slide → local_cluster → global_cluster mapping
    - GPU acceleration with CPU fallback
    - Terminal visualizations for SSH-friendly workflow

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
import logging
from tqdm import tqdm
from collections import defaultdict
import shutil
warnings.filterwarnings("ignore")

def convert_numpy_types_for_json(obj):
    """
    Recursively convert NumPy types to Python native types for JSON serialization
    """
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

def gpu_accelerated_data_cleaning(adata, use_gpu=True):
    """
    GPU-accelerated data quality checks and cleaning for numerical stability
    
    Args:
        adata: AnnData object to clean
        use_gpu: whether to use GPU acceleration
    
    Returns:
        cleaned adata object
    """
    print(f"         🔍 Checking for NaN/Inf values and numerical issues...")
    
    original_cells = adata.n_obs
    original_features = adata.n_vars
    
    try:
        if use_gpu and GPU_AVAILABLE:
            print(f"         🚀 Using GPU for data cleaning...")
            import cupy as cp
            
            # Convert sparse matrix to GPU
            if hasattr(adata.X, 'toarray'):
                data_dense = adata.X.toarray()
            else:
                data_dense = adata.X
            
            data_gpu = cp.asarray(data_dense.astype('float32'))
            
            # Check for NaN/Inf values on GPU
            finite_mask = cp.isfinite(data_gpu)
            
            # Check cells (rows) - remove cells with any NaN/Inf
            valid_cells = cp.all(finite_mask, axis=1)
            n_bad_cells = cp.sum(~valid_cells)
            
            # Check features (columns) - remove features with any NaN/Inf  
            valid_features = cp.all(finite_mask, axis=0)
            n_bad_features = cp.sum(~valid_features)
            
            print(f"         📊 Found {int(n_bad_cells)} cells and {int(n_bad_features)} features with NaN/Inf")
            
            if n_bad_cells > 0 or n_bad_features > 0:
                print(f"         🧹 Removing problematic data...")
                
                # Filter data on GPU
                clean_data_gpu = data_gpu[valid_cells][:, valid_features]
                
                # Convert back to CPU
                clean_data = cp.asnumpy(clean_data_gpu)
                
                # Update adata
                valid_cells_cpu = cp.asnumpy(valid_cells)
                valid_features_cpu = cp.asnumpy(valid_features)
                
                adata_clean = adata[valid_cells_cpu, :][:, valid_features_cpu].copy()
                adata_clean.X = clean_data
                
                # Cleanup GPU memory
                del data_gpu, clean_data_gpu, finite_mask, valid_cells, valid_features
                GPUMemoryManager.cleanup_gpu_memory()
                
                print(f"         ✅ GPU cleaning completed: {original_cells:,}→{adata_clean.n_obs:,} cells, {original_features:,}→{adata_clean.n_vars:,} features")
                return adata_clean
            else:
                print(f"         ✅ No problematic data found (GPU check)")
                # Cleanup GPU memory
                del data_gpu, finite_mask, valid_cells, valid_features
                GPUMemoryManager.cleanup_gpu_memory()
                return adata
                
        else:
            print(f"         💾 Using CPU for data cleaning...")
            
            # CPU fallback
            if hasattr(adata.X, 'toarray'):
                data_dense = adata.X.toarray()
            else:
                data_dense = adata.X
            
            # Check for NaN/Inf values on CPU
            finite_mask = np.isfinite(data_dense)
            
            # Check cells and features
            valid_cells = np.all(finite_mask, axis=1)
            valid_features = np.all(finite_mask, axis=0)
            
            n_bad_cells = np.sum(~valid_cells)
            n_bad_features = np.sum(~valid_features)
            
            print(f"         📊 Found {n_bad_cells} cells and {n_bad_features} features with NaN/Inf")
            
            if n_bad_cells > 0 or n_bad_features > 0:
                print(f"         🧹 Removing problematic data...")
                adata_clean = adata[valid_cells, :][:, valid_features].copy()
                print(f"         ✅ CPU cleaning completed: {original_cells:,}→{adata_clean.n_obs:,} cells, {original_features:,}→{adata_clean.n_vars:,} features")
                return adata_clean
            else:
                print(f"         ✅ No problematic data found (CPU check)")
                return adata
                
    except Exception as e:
        print(f"         ⚠️  Data cleaning failed: {e}")
        print(f"         📄 Proceeding without cleaning (may cause numerical issues)")
        return adata

def generate_umap_visualization_for_resolution(adata, resolution, output_dir, method_name="optimization", use_gpu=True):
    """
    Generate GPU-accelerated UMAP visualization for a specific resolution during optimization
    """
    try:
        print(f"      🎨 Generating UMAP for resolution {resolution}...")
        
        # Get the reduced features for UMAP
        if 'X_spectral' in adata.obsm:
            features_for_umap = adata.obsm['X_spectral']
            print(f"         📊 Using X_spectral features: {features_for_umap.shape}")
        else:
            # Fallback to adata.X if it's already reduced
            features_for_umap = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X
            print(f"         📊 Using adata.X features: {features_for_umap.shape}")
            
        # Check if features need sampling for UMAP (too many points can be slow)
        n_samples = len(features_for_umap)
        if n_samples > 100000:
            print(f"         ⚠️  Large dataset ({n_samples:,} points), UMAP may be slow")
        
        # Try GPU-accelerated UMAP first
        if use_gpu and GPU_UMAP_AVAILABLE:
            print(f"         🚀 Using GPU-accelerated UMAP (cuML)...")
            try:
                # Move data to GPU
                features_gpu = cp.asarray(features_for_umap.astype('float32'))
                
                # Create GPU UMAP
                umap_gpu = cuUMAP(
                    n_components=2,
                    n_neighbors=15,
                    min_dist=0.1,
                    random_state=42,
                    verbose=False
                )
                
                # Fit and transform
                umap_coords_gpu = umap_gpu.fit_transform(features_gpu)
                
                # Move back to CPU
                umap_coords = cp.asnumpy(umap_coords_gpu)
                
                # Cleanup GPU memory
                del features_gpu, umap_coords_gpu
                GPUMemoryManager.cleanup_gpu_memory()
                
                print(f"         ✅ GPU UMAP completed: {umap_coords.shape}")
                method_used = "GPU_cuML"
                
            except Exception as gpu_e:
                print(f"         ⚠️  GPU UMAP failed: {gpu_e}, trying SnapATAC2...")
                umap_coords = None
                method_used = None
        else:
            umap_coords = None
            method_used = None
        
        # Fallback to SnapATAC2 UMAP if GPU failed or not available
        if umap_coords is None and SNAPATAC2_AVAILABLE:
            print(f"         🔄 Using SnapATAC2 UMAP...")
            try:
                # Create a copy of adata for UMAP (to avoid modifying original)
                adata_viz = adata.copy()
                
                # Generate UMAP embedding with SnapATAC2
                snap.tl.umap(adata_viz)
                
                if 'X_umap' in adata_viz.obsm:
                    umap_coords = adata_viz.obsm['X_umap']
                    method_used = "SnapATAC2"
                    print(f"         ✅ SnapATAC2 UMAP completed: {umap_coords.shape}")
                else:
                    print(f"         ❌ SnapATAC2 UMAP failed - X_umap not found")
                    umap_coords = None
                    
            except Exception as snap_e:
                print(f"         ⚠️  SnapATAC2 UMAP failed: {snap_e}, trying CPU UMAP...")
                umap_coords = None
        
        # Final fallback to standard UMAP
        if umap_coords is None and UMAP_AVAILABLE:
            print(f"         💾 Using CPU UMAP (standard)...")
            try:
                from umap import UMAP
                reducer = UMAP(
                    n_components=2, 
                    n_neighbors=15, 
                    min_dist=0.1, 
                    random_state=42,
                    verbose=False
                )
                umap_coords = reducer.fit_transform(features_for_umap)
                method_used = "CPU_standard"
                print(f"         ✅ CPU UMAP completed: {umap_coords.shape}")
                
            except Exception as cpu_e:
                print(f"         ❌ CPU UMAP failed: {cpu_e}")
                return None
        
        if umap_coords is None:
            print(f"      ❌ All UMAP methods failed for resolution {resolution}")
            return None
        
        # Create plot
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Get UMAP coordinates and cluster labels
        umap_coords = adata_viz.obsm['X_umap']
        cluster_labels = adata_viz.obs['global_leiden'].astype(int)
        
        # Create scatter plot
        unique_clusters = np.unique(cluster_labels)
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster_id in enumerate(unique_clusters):
            mask = cluster_labels == cluster_id
            count = np.sum(mask)
            ax.scatter(umap_coords[mask, 0], umap_coords[mask, 1], 
                      c=[colors[i % len(colors)]], s=2, alpha=0.7, 
                      label=f'Cluster {cluster_id} ({count:,})')
        
        ax.set_title(f'UMAP: {method_name} - Resolution {resolution}\n{len(unique_clusters)} clusters, {len(cluster_labels):,} cells')
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        
        # Add legend but limit to first 20 clusters
        if len(unique_clusters) <= 20:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        else:
            # Show only largest clusters in legend
            cluster_sizes = [(cluster_id, np.sum(cluster_labels == cluster_id)) for cluster_id in unique_clusters]
            cluster_sizes.sort(key=lambda x: x[1], reverse=True)
            
            legend_elements = []
            for cluster_id, size in cluster_sizes[:15]:  # Top 15
                color_idx = np.where(unique_clusters == cluster_id)[0][0]
                legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                                markerfacecolor=colors[color_idx % len(colors)], 
                                                markersize=6, label=f'C{cluster_id} ({size:,})'))
            
            ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left', 
                     fontsize=8, title=f'Top 15 clusters\n(of {len(unique_clusters)} total)')
        
        plt.tight_layout()
        
        # Save plot
        plot_filename = f'umap_{method_name}_resolution_{resolution:.2f}.png'
        plot_path = Path(output_dir) / plot_filename
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"      ✅ UMAP saved: {plot_filename}")
        return plot_path
        
    except Exception as e:
        print(f"      ❌ UMAP generation failed: {e}")
        return None

# SnapATAC2 for GPU-accelerated dimensionality reduction
try:
    import snapatac2 as snap
    SNAPATAC2_AVAILABLE = True
    try:
        snap_version = snap.__version__
        print(f"SnapATAC2 v{snap_version} available for GPU-accelerated dimensionality reduction")
    except:
        print("SnapATAC2 available (version unknown) for GPU-accelerated dimensionality reduction")
except ImportError:
    SNAPATAC2_AVAILABLE = False
    print("SnapATAC2 not available - install with: pip install snapatac2>=2.8")

# scib.metrics for GPU-accelerated iLISI (batch effect aware)
try:
    from scib.metrics import ilisi_graph, lisi
    import scib.metrics
    SCIB_ILISI_AVAILABLE = True
    print("scib.metrics iLISI available for batch effect evaluation")
except ImportError:
    SCIB_ILISI_AVAILABLE = False
    print("scib.metrics not available - install with: pip install scib")

# Legacy LISI (only for per-slide clustering, not global)
try:
    from sklearn.metrics.pairwise import pairwise_distances
    from scipy.spatial.distance import pdist, squareform
    LEGACY_LISI_AVAILABLE = True
    print("Legacy LISI available for per-slide clustering")
except ImportError:
    LEGACY_LISI_AVAILABLE = False
    print("Legacy LISI not available")

# seedCluster implementation (adapted from R)
try:
    from scipy.stats import pearsonr, spearmanr
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    SEED_CLUSTER_AVAILABLE = True
    print("seedCluster validation available")
except ImportError:
    SEED_CLUSTER_AVAILABLE = False
    print("seedCluster validation not available")

# Core ML and graph libraries
try:
    import scanpy as sc
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import silhouette_score
    from scipy.sparse import csr_matrix
    SCANPY_AVAILABLE = True
    print("Scanpy + igraph available for Leiden clustering")
except ImportError as e:
    print(f"Scanpy/igraph not available: {e}")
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
    print("Scipy available for statistical tests")
except ImportError:
    SCIPY_AVAILABLE = False
    print("Scipy not available - statistical tests will be limited")

# GPU acceleration imports (optional)
try:
    from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
    from cuml.preprocessing import StandardScaler as cuStandardScaler
    from cuml.decomposition import PCA as cuPCA
    from cuml.manifold import UMAP as cuUMAP  # GPU-accelerated UMAP
    import cupy as cp
    GPU_AVAILABLE = True
    GPU_UMAP_AVAILABLE = True
    print("GPU libraries (cuML + GPU UMAP) loaded successfully")
except ImportError:
    try:
        from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
        from cuml.preprocessing import StandardScaler as cuStandardScaler
        from cuml.decomposition import PCA as cuPCA
        import cupy as cp
        GPU_AVAILABLE = True
        GPU_UMAP_AVAILABLE = False
        print("GPU libraries (cuML) loaded successfully - no GPU UMAP")
    except ImportError:
        GPU_AVAILABLE = False
        GPU_UMAP_AVAILABLE = False
        print("GPU libraries not available - using CPU fallback")

# Harmony for batch correction (try multiple implementations)
HARMONY_AVAILABLE = False
HARMONY_METHOD = None

# Try harmony-pytorch first (GPU-accelerated)
try:
    import torch
    from harmony import harmonize
    HARMONY_AVAILABLE = True
    HARMONY_METHOD = "harmony-pytorch"
    print("Harmony-pytorch available for GPU-accelerated batch correction")
except ImportError:
    # Try scanpy harmonypy (CPU but still fast)
    try:
        import harmonypy as hm
        HARMONY_AVAILABLE = True
        HARMONY_METHOD = "harmonypy"
        print("Harmonypy available for batch correction (CPU)")
    except ImportError:
        HARMONY_AVAILABLE = False
        print("No Harmony available - install with: pip install harmony-pytorch OR pip install harmonypy")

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

def compute_ilisi_score_gpu(adata, batch_key='slide_name', label_key='cluster', k_neighbors=90, use_gpu=True):
    """
    GPU-accelerated iLISI computation using scib.metrics (batch effect aware)
    
    Args:
        adata: AnnData object with features and metadata
        batch_key: column name for batch information (e.g., 'slide_name')
        label_key: column name for cluster labels
        k_neighbors: number of neighbors for iLISI computation
        use_gpu: whether to use GPU acceleration
    
    Returns:
        ilisi_score: float, integration score (higher = better batch mixing)
    """
    if not SCIB_ILISI_AVAILABLE:
        print(f"      ❌ scib.metrics iLISI not available")
        return None
    
    print(f"      🚀 Using scib.metrics GPU-accelerated iLISI computation...")
    print(f"      📊 Batch key: {batch_key}, Label key: {label_key}, K: {k_neighbors}")
    
    try:
        # Ensure required columns exist
        if batch_key not in adata.obs.columns:
            print(f"      ❌ Batch key '{batch_key}' not found in adata.obs")
            return None
        
        if label_key not in adata.obs.columns:
            print(f"      ❌ Label key '{label_key}' not found in adata.obs")
            return None
        
        # Check batch diversity
        unique_batches = adata.obs[batch_key].nunique()
        unique_clusters = adata.obs[label_key].nunique()
        
        print(f"      📊 Unique batches: {unique_batches}, Unique clusters: {unique_clusters}")
        
        if unique_batches < 2:
            print(f"      ⚠️  Only {unique_batches} batch(es) found - iLISI requires multiple batches")
            return 1.0  # Perfect integration score if only one batch
        
        # Adjust k_neighbors for dataset size
        max_k = min(k_neighbors, adata.n_obs - 1)
        if max_k != k_neighbors:
            print(f"      ⚠️  Adjusting K from {k_neighbors} to {max_k} (dataset size limit)")
            k_neighbors = max_k
        
        # Compute iLISI score
        start_time = time.time()
        
        # Use scib.metrics functions
        if use_gpu and GPU_AVAILABLE:
            print(f"      🚀 Computing iLISI on GPU...")
            # Use ilisi_graph for graph-based computation
            try:
                ilisi_score = ilisi_graph(
                adata=adata,
                batch_key=batch_key,
                label_key=label_key,
                k=k_neighbors,
                use_rep='X',  # Use the main expression matrix
                verbose=False
            )
            except Exception as e:
                print(f"      ⚠️  ilisi_graph failed: {e}, trying lisi...")
                ilisi_score = lisi(
                    adata=adata,
                    batch_key=batch_key,
                    label_key=label_key,
                    k=k_neighbors,
                    use_rep='X',
                    verbose=False
                )
        else:
            print(f"      💾 Computing iLISI on CPU...")
            try:
                ilisi_score = lisi(
                    adata=adata,
                    batch_key=batch_key,
                    label_key=label_key,
                    k=k_neighbors,
                    use_rep='X',
                    verbose=False
                )
            except Exception as e:
                print(f"      ⚠️  lisi failed: {e}, trying ilisi_graph...")
                ilisi_score = ilisi_graph(
                adata=adata,
                batch_key=batch_key,
                label_key=label_key,
                k=k_neighbors,
                use_rep='X',
                verbose=False
            )
        
        computation_time = time.time() - start_time
        
        print(f"      ✅ iLISI computation completed in {computation_time:.1f}s")
        print(f"      📊 iLISI score: {ilisi_score:.3f} (higher = better batch mixing)")
        
        return float(ilisi_score)
        
    except Exception as e:
        print(f"      ❌ iLISI computation failed: {e}")
        print(f"      📢 This may be due to insufficient batch diversity or data issues")
        return None

def compute_lisi_score_cpu(features, cluster_labels, k_neighbors=30):
    """
    CPU fallback LISI computation with optimized progress tracking
    """
    print(f"      💾 Using CPU LISI computation...")
    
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
    
    # Progress tracking with dynamic update
    progress_interval = max(1000, n_cells // 200)  # Update ~200 times total
    
    for i in range(n_cells):
        if i % progress_interval == 0 or i == n_cells - 1:
            print(f"\r      LISI CPU progress: {i+1:,}/{n_cells:,} cells ({(i+1)/n_cells*100:.1f}%)", end="", flush=True)
        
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

def compute_lisi_score_legacy(features, cluster_labels, k_neighbors=30, use_gpu=True):
    """
    Legacy LISI computation (kept for fallback compatibility)
    """
    if not LEGACY_LISI_AVAILABLE:
        print("Legacy LISI computation not available - install required dependencies")
        return None
    
    # Try GPU first if available and requested (note: original GPU implementation removed)
    # Fallback to CPU only for legacy
    return compute_lisi_score_cpu(features, cluster_labels, k_neighbors)

def evaluate_clustering_with_lisi_legacy(features, cluster_labels, k_neighbors=30, use_gpu=True):
    """Legacy LISI evaluation (fallback only)"""
    lisi_scores = compute_lisi_score_legacy(features, cluster_labels, k_neighbors, use_gpu=use_gpu)
    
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

def seed_cluster_assignment(query_features, reference_features, reference_labels, 
                          method='euclidean', use_pca=True, n_components=30, scale_data=True, use_gpu=True):
    """
    Assign cluster labels to query data based on reference clustering
    Adapted from R seedCluster function with GPU acceleration
    
    Args:
        query_features: Features to assign labels to
        reference_features: Reference features with known labels
        reference_labels: Known cluster labels for reference
        method: Distance metric ('euclidean', 'pearson', 'spearman')
        use_pca: Whether to use PCA dimensionality reduction
        n_components: Number of PCA components
        scale_data: Whether to scale data before clustering
        use_gpu: Whether to use GPU acceleration for distance calculations
    
    Returns:
        predicted_labels: Predicted cluster labels for query data
    """
    if not SEED_CLUSTER_AVAILABLE:
        print("seedCluster not available - install required dependencies")
        return None
    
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
    
    # Assign labels based on similarity to centroids (GPU accelerated)
    predicted_labels = np.zeros(len(query_features), dtype=int)
    
    if method == 'euclidean' and use_gpu and GPU_AVAILABLE:
        print(f"      🚀 Using GPU for euclidean distance calculations...")
        try:
            import cupy as cp
            
            # Convert to GPU arrays
            query_gpu = cp.asarray(query_pca.astype('float32'))
            centroids_array = np.array([cluster_centroids[label] for label in sorted(cluster_centroids.keys())])
            centroids_gpu = cp.asarray(centroids_array.astype('float32'))
            labels_array = np.array(sorted(cluster_centroids.keys()))
            
            # Vectorized distance calculation on GPU
            # query_gpu: (n_query, n_features), centroids_gpu: (n_centroids, n_features)
            distances_gpu = cp.linalg.norm(query_gpu[:, None, :] - centroids_gpu[None, :, :], axis=2)
            
            # Find closest centroid for each query point
            closest_indices_gpu = cp.argmin(distances_gpu, axis=1)
            closest_indices = cp.asnumpy(closest_indices_gpu)
            
            # Map indices back to labels
            predicted_labels = labels_array[closest_indices]
            
            # Cleanup GPU memory
            del query_gpu, centroids_gpu, distances_gpu, closest_indices_gpu
            GPUMemoryManager.cleanup_gpu_memory()
            
            print(f"      ✅ GPU seed cluster assignment completed")
            return predicted_labels
            
        except Exception as e:
            print(f"      ⚠️  GPU seed cluster assignment failed: {e}, falling back to CPU...")
    
    # CPU fallback or non-euclidean methods
    print(f"      💾 Using CPU for {method} distance calculations...")
    for i, query_point in enumerate(query_pca):
        if i % 10000 == 0 and len(query_pca) > 10000:
            print(f"\r      Progress: {i:,}/{len(query_pca):,} points ({i/len(query_pca)*100:.1f}%)", end="", flush=True)
        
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
    
    if len(query_pca) > 10000:
        print()  # New line after progress
    print(f"      ✅ CPU seed cluster assignment completed")
    return predicted_labels

def validate_clustering_reproducibility(features, labels, method='euclidean', 
                                     use_pca=True, n_components=30, test_fraction=0.3, use_gpu=True):
    """
    Validate clustering reproducibility using seedCluster approach
    
    Returns:
        accuracy: Fraction of correctly assigned labels
        confusion_metrics: Detailed assignment statistics
    """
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
        method=method, use_pca=use_pca, n_components=n_components, use_gpu=use_gpu
    )
    
    if predicted_labels is None:
        return None, None
    
    # Calculate accuracy
    accuracy = np.mean(predicted_labels == test_labels)
    
    # Detailed metrics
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
    
    return accuracy, confusion_metrics

def load_phase1_results(phase1_dir):
    """Load and aggregate all Phase 1 results"""
    print(f"📂 Loading Phase 1 results from {phase1_dir}")
    
    phase1_path = Path(phase1_dir)
    if not phase1_path.exists():
        print(f"❌ Phase 1 directory not found: {phase1_dir}")
        sys.exit(1)
    
    start_time = time.time()
    
    # Load global metadata (optional)
    metadata_file = phase1_path / 'phase1_metadata.json'
    phase1_metadata = None
    
    if metadata_file.exists():
        try:
            with open(metadata_file, 'r') as f:
                phase1_metadata = json.load(f)
            print(f"   ✅ Phase 1 metadata loaded")
            print(f"   📊 Processed slides: {phase1_metadata.get('results_summary', {}).get('successful_slides', 'Unknown')}")
            print(f"   📊 Total clusters found: {phase1_metadata.get('results_summary', {}).get('total_clusters_found', 'Unknown')}")
            print(f"   📊 Sampled tiles: {phase1_metadata.get('results_summary', {}).get('total_sampled_tiles', 'Unknown')}")
        except (json.JSONDecodeError, KeyError, Exception) as e:
            print(f"   ⚠️  Phase 1 metadata file corrupted or incomplete: {e}")
            print(f"   📄 Continuing without metadata (not required for processing)")
            phase1_metadata = None
    else:
        print(f"   ⚠️  No Phase 1 metadata found (not required for processing)")
        phase1_metadata = None
    
    # Load global sampled tiles index if available
    global_index_file = phase1_path / 'sampled_tiles_index.csv'
    if global_index_file.exists():
        print(f"   📊 Loading global tiles index...")
        global_tiles_df = pd.read_csv(global_index_file)
        print(f"   ✅ Global index loaded: {len(global_tiles_df):,} tiles")
        
        # Load features for each tile
        print(f"   🔄 Loading features for all tiles...")
        return load_tiles_from_index(phase1_path, global_tiles_df, phase1_metadata)
    else:
        # Fallback: scan directory structure
        print(f"   📊 Scanning directory structure for tiles...")
        return load_tiles_from_directory(phase1_path, phase1_metadata)

def load_tiles_from_index(phase1_path, global_tiles_df, phase1_metadata):
    """Load tile features using the global index (efficient method)"""
    print(f"   🚀 Loading tiles using global index...")
    
    all_features = []
    all_metadata = []
    slide_cluster_mapping = defaultdict(list)
    
    # Group by slide for efficient loading
    slides_data = global_tiles_df.groupby(['slide_name', 'cluster_id'])
    
    total_groups = len(slides_data)
    print(f"   📦 Processing {total_groups} slide-cluster groups...")
    
    for group_idx, ((slide_name, cluster_id), group_df) in enumerate(slides_data, 1):
        if group_idx % 50 == 0 or group_idx == total_groups:
            print(f"\r      Progress: {group_idx}/{total_groups} groups processed ({group_idx/total_groups*100:.1f}%)", end="", flush=True)
        
        # Load cluster data
        cluster_dir = phase1_path / slide_name / f"cluster_{cluster_id:03d}"
        cluster_npz = cluster_dir / 'cluster_data.npz'
        
        if cluster_npz.exists():
            try:
                # Load cluster features
                cluster_data = np.load(cluster_npz, allow_pickle=True)
                cluster_features = cluster_data['features']
                cluster_info_raw = cluster_data['sample_info']
                
                # Convert to DataFrame
                if isinstance(cluster_info_raw, np.ndarray):
                    cluster_info = pd.DataFrame(cluster_info_raw.tolist() if cluster_info_raw.ndim > 0 else cluster_info_raw.item())
                else:
                    cluster_info = pd.DataFrame(cluster_info_raw)
                
                # Add global metadata
                cluster_info['slide_name'] = slide_name
                cluster_info['phase1_cluster_id'] = cluster_id
                cluster_info['global_tile_index'] = range(len(all_features), len(all_features) + len(cluster_features))
                
                all_features.append(cluster_features)
                all_metadata.append(cluster_info)
                
                # Track mapping
                slide_cluster_mapping[slide_name].append({
                    'cluster_id': cluster_id,
                    'cluster_size': len(cluster_features),
                    'features_start': len(all_features) - 1,
                    'features_end': len(all_features)
                })
                
            except Exception as e:
                print(f"      ⚠️  Failed to load {cluster_npz}: {e}")
                continue
        else:
            print(f"      ⚠️  Missing cluster data: {cluster_npz}")
    
    # Combine all features and metadata
    if all_features:
        combined_features = np.vstack(all_features)
        combined_metadata = pd.concat(all_metadata, ignore_index=True)
        
        print()  # New line after progress
        load_time = time.time() - time.time()  # Reset timing
        
        print(f"   ✅ All tiles loaded successfully")
        print(f"   📊 Final features shape: {combined_features.shape}")
        print(f"   📊 Total tiles: {len(combined_features):,}")
        print(f"   📊 Feature dimensions: {combined_features.shape[1]}")
        print(f"   📊 Data size: {combined_features.nbytes / 1e9:.1f} GB")
        print(f"   📊 Unique slides: {combined_metadata['slide_name'].nunique()}")
        print(f"   📊 Unique Phase 1 clusters: {combined_metadata.groupby(['slide_name', 'phase1_cluster_id']).ngroups:,}")
        
        return combined_features, combined_metadata, slide_cluster_mapping, phase1_metadata
    else:
        print(f"   ❌ No valid features loaded")
        sys.exit(1)

def load_tiles_from_directory(phase1_path, phase1_metadata):
    """Fallback: scan directory structure for tiles"""
    print(f"   🔄 Scanning directory structure...")
    
    all_features = []
    all_metadata = []
    slide_cluster_mapping = defaultdict(list)
    
    # Find all slide directories
    slide_dirs = [d for d in phase1_path.iterdir() if d.is_dir() and d.name != '__pycache__']
    
    print(f"   📦 Found {len(slide_dirs)} slide directories")
    
    for slide_idx, slide_dir in enumerate(slide_dirs, 1):
        slide_name = slide_dir.name
        print(f"      [{slide_idx}/{len(slide_dirs)}] Processing {slide_name}...")
        
        # Find cluster directories
        cluster_dirs = [d for d in slide_dir.iterdir() if d.is_dir() and d.name.startswith('cluster_')]
        
        for cluster_dir in cluster_dirs:
            cluster_id = int(cluster_dir.name.split('_')[1])
            cluster_npz = cluster_dir / 'cluster_data.npz'
            
            if cluster_npz.exists():
                try:
                    # Load cluster data
                    cluster_data = np.load(cluster_npz, allow_pickle=True)
                    cluster_features = cluster_data['features']
                    cluster_info_raw = cluster_data['sample_info']
                    
                    # Convert to DataFrame
                    if isinstance(cluster_info_raw, np.ndarray):
                        cluster_info = pd.DataFrame(cluster_info_raw.tolist() if cluster_info_raw.ndim > 0 else cluster_info_raw.item())
                    else:
                        cluster_info = pd.DataFrame(cluster_info_raw)
                    
                    # Add global metadata
                    cluster_info['slide_name'] = slide_name
                    cluster_info['phase1_cluster_id'] = cluster_id
                    cluster_info['global_tile_index'] = range(len(all_features), len(all_features) + len(cluster_features))
                    
                    all_features.append(cluster_features)
                    all_metadata.append(cluster_info)
                    
                    # Track mapping
                    slide_cluster_mapping[slide_name].append({
                        'cluster_id': cluster_id,
                        'cluster_size': len(cluster_features),
                        'features_start': len(all_features) - 1,
                        'features_end': len(all_features)
                    })
                    
                except Exception as e:
                    print(f"         ⚠️  Failed to load {cluster_npz}: {e}")
    
    # Combine results
    if all_features:
        combined_features = np.vstack(all_features)
        combined_metadata = pd.concat(all_metadata, ignore_index=True)
        
        print(f"   ✅ Directory scan completed")
        print(f"   📊 Features shape: {combined_features.shape}")
        print(f"   📊 Total tiles: {len(combined_features):,}")
        
        return combined_features, combined_metadata, slide_cluster_mapping, phase1_metadata
    else:
        print(f"   ❌ No valid features found in directory structure")
        sys.exit(1)

def build_global_knn_graph(features, k_neighbors, use_gpu=True):
    """Build global KNN graph for consolidation clustering"""
    print(f"\n🔗 Building Global KNN Graph (K={k_neighbors})")
    print(f"   📊 Processing {len(features):,} tiles")
    print(f"   📊 Feature dimensions: {features.shape[1]}")
    print(f"   📊 Memory requirement: {features.nbytes / 1e9:.1f} GB")
    
    start_time = time.time()
    
    # Determine method based on data size and GPU availability
    if use_gpu and GPU_AVAILABLE and len(features) > 10000:
        print(f"   🚀 Using GPU KNN...")
        try:
            # GPU KNN using cuML
            knn_gpu = cuNearestNeighbors(
                n_neighbors=k_neighbors + 1,  # +1 for self
                metric='euclidean'
            )
            
            # Convert to GPU
            features_gpu = cp.asarray(features.astype('float32'))
            
            # Fit and find neighbors
            knn_gpu.fit(features_gpu)
            distances_gpu, indices_gpu = knn_gpu.kneighbors(features_gpu)
            
            # Convert back to CPU
            distances = cp.asnumpy(distances_gpu)
            indices = cp.asnumpy(indices_gpu)
            
            # Cleanup GPU memory
            del features_gpu, distances_gpu, indices_gpu
            GPUMemoryManager.cleanup_gpu_memory()
            
            method = "GPU"
            
        except Exception as e:
            print(f"   ⚠️  GPU KNN failed: {e}, falling back to CPU...")
            distances, indices, method = build_cpu_knn(features, k_neighbors)
    else:
        print(f"   💾 Using CPU KNN...")
        distances, indices, method = build_cpu_knn(features, k_neighbors)
    
    # Remove self connections
    distances = distances[:, 1:]
    indices = indices[:, 1:]
    
    build_time = time.time() - start_time
    
    print(f"   ✅ Global KNN graph built in {build_time:.1f}s ({method})")
    print(f"   📊 Graph connectivity: {k_neighbors} neighbors per tile")
    print(f"   📊 Total edges: {len(features) * k_neighbors:,}")
    
    return distances, indices, {
        'build_time': build_time,
        'method': method,
        'k_neighbors': k_neighbors,
        'n_tiles': len(features)
    }

def build_cpu_knn(features, k_neighbors):
    """CPU KNN implementation"""
    knn_cpu = NearestNeighbors(
        n_neighbors=k_neighbors + 1,
        metric='euclidean',
        n_jobs=-1
    )
    
    knn_cpu.fit(features.astype('float32'))
    distances, indices = knn_cpu.kneighbors(features.astype('float32'))
    
    return distances, indices, "CPU"

def perform_snapatac2_dimensionality_reduction(features, metadata, n_components=50, use_gpu=True):
    """
    Perform GPU-accelerated dimensionality reduction using SnapATAC2
    
    Args:
        features: np.array of shape (n_cells, n_features) - the 1536-dim features
        metadata: pd.DataFrame with metadata
        n_components: number of components for dimensionality reduction
        use_gpu: whether to use GPU acceleration
    
    Returns:
        reduced_features: np.array of shape (n_cells, n_components)
        adata: AnnData object with reduced features
        reduction_metrics: dict with reduction information
    """
    if not SNAPATAC2_AVAILABLE:
        print(f"   ❌ SnapATAC2 not available - trying PCA fallback...")
        try:
            from sklearn.decomposition import PCA
            print(f"      🔄 Using PCA for dimensionality reduction ({n_components} components)")
            
            features_pca_input = features.astype('float32')
            if hasattr(features_pca_input, 'toarray'):
                features_pca_input = features_pca_input.toarray()
            
            pca = PCA(n_components=n_components, random_state=42)
            reduced_features_pca = pca.fit_transform(features_pca_input)
            
            # Create simple AnnData with PCA results
            adata_reduced = sc.AnnData(X=reduced_features_pca.astype('float32'))
            for col in metadata.columns:
                adata_reduced.obs[col] = metadata[col].values
            adata_reduced.obsm['X_original'] = features.astype('float32')
            
            reduction_metrics = {
                'method': 'PCA_fallback',
                'reduction_time': 0,
                'n_components': n_components,
                'original_dims': features.shape[1],
                'reduced_dims': reduced_features_pca.shape[1],
                'compression_ratio': features.shape[1] / reduced_features_pca.shape[1],
                'variance_explained': pca.explained_variance_ratio_.sum(),
                'batch_correction_applied': False,
                'n_slides_corrected': 0
            }
            
            print(f"   ✅ PCA fallback completed: {reduced_features_pca.shape}")
            print(f"   📊 Explained variance ratio: {pca.explained_variance_ratio_.sum():.3f}")
            
            return reduced_features_pca, adata_reduced, reduction_metrics
            
        except Exception as pca_e:
            print(f"   ❌ PCA fallback failed: {pca_e}")
            sys.exit(1)
    
    print(f"\n🔬 SnapATAC2 Dimensionality Reduction")
    print(f"   📊 Input features: {features.shape}")
    print(f"   📊 Target components: {n_components}")
    print(f"   🚀 GPU acceleration: {use_gpu}")
    
    start_time = time.time()
    
    try:
        # Create AnnData object for SnapATAC2 with proper data types
        if hasattr(features, 'toarray'):
            features_dense = features.toarray()
        else:
            features_dense = np.array(features)
        
        # Convert to float64 and ensure it's a plain numpy array
        features_dense = np.ascontiguousarray(features_dense, dtype=np.float64)
        
        # Create AnnData with dense numpy array
        adata = sc.AnnData(X=features_dense, dtype=np.float64)
        
        # Convert to sparse matrix as required by SnapATAC2
        from scipy.sparse import csr_matrix
        adata.X = csr_matrix(adata.X)
        
        # Add metadata as observations
        for col in metadata.columns:
            adata.obs[col] = metadata[col].values
        
        print(f"   📊 AnnData object created: {adata.n_obs} cells, {adata.n_vars} features")
        
        # SnapATAC2 dimensionality reduction pipeline
        print(f"   🔄 Running SnapATAC2 feature selection and reduction...")
        
        # Step 1: Feature selection (REQUIRED before spectral!)
        print(f"      📊 Feature selection...")
        
        # Use all available features since diagnostic shows they're not the problem
        if adata.n_obs > 500000:  # Very large dataset
            n_features_to_select = features.shape[1]  # Use all 1536 features
            print(f"         Mega dataset detected ({adata.n_obs:,} cells) - using all {n_features_to_select} features")
        elif adata.n_obs > 100000:  # Large dataset  
            n_features_to_select = features.shape[1]  # Use all 1536 features
            print(f"         Large dataset ({adata.n_obs:,} cells) - using all {n_features_to_select} features")
        else:
            n_features_to_select = min(features.shape[1], 5000)
        
        # Temporarily suppress SnapATAC2 logs during feature selection
        old_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.ERROR)
        snap.pp.select_features(adata, n_features=n_features_to_select)
        logging.getLogger().setLevel(old_level)
        
        # Step 1.5: GPU-accelerated data cleaning for numerical stability
        print(f"      🔍 Running GPU-accelerated data quality checks...")
        adata = gpu_accelerated_data_cleaning(adata, use_gpu=use_gpu)
        
        # Step 2: Spectral embedding (dimensionality reduction) with large dataset parameters
        print(f"      🚀 Spectral embedding (n_components={n_components})...")
        print(f"         Dataset size: {adata.n_obs:,} cells, Selected features: {n_features_to_select}")
        
        try:
            # For mega datasets, use batch processing approach
            if adata.n_obs > 200000:
                print(f"         Mega dataset: using batch processing for spectral embedding...")
                
                # Determine batch size based on available memory - much smaller for stability
                if adata.n_obs > 500000:
                    batch_size = 25000  # Very small batches for mega datasets
                elif adata.n_obs > 300000:
                    batch_size = 30000  # Small batches for large datasets
                else:
                    batch_size = 40000  # Moderate batches for medium datasets
                
                print(f"         Processing {adata.n_obs:,} cells in batches of {batch_size:,}")
                
                # Calculate number of batches
                n_batches = (adata.n_obs + batch_size - 1) // batch_size
                print(f"         Total batches: {n_batches}")
                
                # Process each batch and collect results
                all_spectral_embeddings = []
                
                for batch_idx in range(n_batches):
                    start_idx = batch_idx * batch_size
                    end_idx = min((batch_idx + 1) * batch_size, adata.n_obs)
                    
                    # Memory monitoring before batch
                    import psutil
                    memory_before = psutil.virtual_memory().percent
                    print(f"         Processing batch {batch_idx + 1}/{n_batches}: cells {start_idx:,}-{end_idx:,} (mem: {memory_before:.1f}%)")
                    
                    # Create batch AnnData
                    adata_batch = adata[start_idx:end_idx, :].copy()
                    
                    # Run spectral embedding on this batch
                    try:
                        snap.tl.spectral(adata_batch, n_comps=n_components, random_state=42)
                        
                        # Extract spectral embedding
                        batch_spectral = adata_batch.obsm['X_spectral']
                        all_spectral_embeddings.append(batch_spectral)
                        
                        print(f"         ✅ Batch {batch_idx + 1} completed: {batch_spectral.shape}")
                        
                        # Aggressive memory cleanup
                        del adata_batch, batch_spectral
                        gc.collect()
                        
                        # Additional cleanup for GPU memory if available
                        if GPU_AVAILABLE:
                            try:
                                import cupy as cp
                                cp.get_default_memory_pool().free_all_blocks()
                                cp.cuda.runtime.deviceSynchronize()
                            except:
                                pass
                        
                        # Force Python garbage collection multiple times
                        for _ in range(3):
                            gc.collect()
                        
                        # Clear SnapATAC2 internal state every 5 batches to prevent cumulative issues
                        if (batch_idx + 1) % 5 == 0:
                            print(f"         🔄 Clearing SnapATAC2 internal state after batch {batch_idx + 1}...")
                            
                            # Force reimport SnapATAC2 to reset internal state
                            import importlib
                            try:
                                importlib.reload(snap)
                                print(f"         ✅ SnapATAC2 state cleared")
                            except:
                                print(f"         ⚠️  SnapATAC2 reload failed, continuing...")
                            
                            import psutil
                            memory_percent = psutil.virtual_memory().percent
                            print(f"         📊 Memory usage after batch {batch_idx + 1}: {memory_percent:.1f}%")
                        
                    except Exception as batch_e:
                        print(f"         ❌ Batch {batch_idx + 1} failed: {batch_e}")
                        print(f"         🛑 NO MINI-BATCH FALLBACK - Stopping for diagnosis")
                        print(f"         📊 Successfully processed {batch_idx} batches before failure")
                        raise batch_e  # Force failure, no mini-batch fallback
                
                # Concatenate all batch results
                print(f"         🔗 Concatenating results from {len(all_spectral_embeddings)} batches...")
                spectral_full = np.vstack(all_spectral_embeddings)
                
                # Store in main adata
                adata.obsm['X_spectral'] = spectral_full
                print(f"         ✅ Batch processing completed: {spectral_full.shape}")
                print(f"         📊 Successfully processed {adata.n_obs:,} cells with SnapATAC2 spectral embedding")
                
            elif adata.n_obs > 100000:
                print(f"         Large dataset: using progressive component approach...")
                # Start with fewer components for stability
                initial_comps = min(n_components, 30)  # Start conservative
                snap.tl.spectral(
                    adata, 
                    n_comps=initial_comps,
                    random_state=42
                )
                
                # If successful and we need more components, try to get them
                if initial_comps < n_components and 'X_spectral' in adata.obsm:
                    try:
                        print(f"         Expanding to {n_components} components...")
                        snap.tl.spectral(
                            adata, 
                            n_comps=n_components,
                            random_state=42
                        )
                    except:
                        print(f"         Keeping {initial_comps} components for stability")
            else:
                snap.tl.spectral(
                    adata, 
                    n_comps=n_components,
                    random_state=42
                )
        except Exception as e:
            print(f"         ❌ SnapATAC2 spectral embedding failed: {e}")
            print(f"         🔄 SWITCHING TO PCA FALLBACK...")

            # Get the original features for PCA
            original_features = adata.obsm.get('X_original', adata.X.toarray())
            
            # --- START: GPU-ACCELERATED PCA FALLBACK ---
            pca_success = False
            if GPU_AVAILABLE:
                try:
                    print("            -> Attempting GPU-accelerated PCA with cuML...")
                    
                    # 1. Move data to the GPU
                    print("               - Transferring data to GPU...")
                    features_gpu = cp.asarray(original_features, dtype=cp.float32)

                    # 2. Scale data on the GPU
                    print("               - Scaling data on GPU...")
                    scaler_gpu = cuStandardScaler()
                    features_gpu_scaled = scaler_gpu.fit_transform(features_gpu)

                    # 3. Perform PCA on the GPU
                    print("               - Performing PCA on GPU...")
                    pca_gpu = cuPCA(n_components=n_components, random_state=42)
                    reduced_features_gpu = pca_gpu.fit_transform(features_gpu_scaled)

                    # 4. Move results back to the CPU (as a NumPy array)
                    print("               - Transferring results back to CPU...")
                    reduced_features_pca = cp.asnumpy(reduced_features_gpu)
                    
                    # Store in adata
                    adata.obsm['X_spectral'] = reduced_features_pca
                    
                    method = "PCA_fallback_GPU"
                    pca_success = True
                    print(f"            ✅ GPU PCA fallback completed. Shape: {reduced_features_pca.shape}")

                except Exception as gpu_e:
                    print(f"            ❌ GPU PCA fallback failed: {gpu_e}")
                    print(f"            🔄 Reverting to CPU-based PCA with scikit-learn...")
            
            # --- FINAL CPU FALLBACK (if GPU is unavailable or failed) ---
            if not pca_success:
                from sklearn.preprocessing import StandardScaler
                from sklearn.decomposition import PCA
                
                print("            -> Scaling data on CPU with StandardScaler...")
                scaler_cpu = StandardScaler()
                features_cpu_scaled = scaler_cpu.fit_transform(original_features)

                print("            -> Performing PCA on CPU...")
                pca_cpu = PCA(n_components=n_components, random_state=42)
                reduced_features_pca = pca_cpu.fit_transform(features_cpu_scaled)
                
                # Store in adata
                adata.obsm['X_spectral'] = reduced_features_pca
                
                method = "PCA_fallback_CPU"
                print(f"            ✅ CPU PCA fallback completed. Shape: {reduced_features_pca.shape}")
        
        # Detect if GPU was used based on data location (only if we didn't use PCA fallback)
        if 'method' not in locals():
            if use_gpu and GPU_AVAILABLE:
                method = "SnapATAC2_Auto_GPU"
            else:
                method = "SnapATAC2_Auto_CPU"
        
        # Step 3: GPU-accelerated batch correction with Harmony
        print(f"      🔄 Checking batch correction by slide_name...")
        unique_slides = adata.obs['slide_name'].nunique()
        print(f"         Slides detected: {unique_slides}")
        print(f"         Harmony available: {HARMONY_AVAILABLE}")
        print(f"         Available obs columns: {list(adata.obs.columns)}")
        print(f"         slide_name present: {'slide_name' in adata.obs.columns}")
        
        if unique_slides >= 2:
            if HARMONY_AVAILABLE:
                try:
                    print(f"         🚀 Applying GPU-accelerated Harmony batch correction for {unique_slides} slides...")
                    
                    # Get the reduced features (PCA or spectral)
                    if 'X_spectral' in adata.obsm:
                        embedding_data = adata.obsm['X_spectral']
                    else:
                        embedding_data = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X
                    
                    # Get batch metadata
                    batch_metadata = adata.obs['slide_name']
                    
                    print(f"         📊 Input shape: {embedding_data.shape}")
                    print(f"         📊 Batch categories: {batch_metadata.nunique()} slides")
                    
                    # Run Harmony (method depends on what's available)
                    print(f"         📊 Running Harmony ({HARMONY_METHOD})...")
                    
                    if HARMONY_METHOD == "harmony-pytorch":
                        # GPU-accelerated version
                        import pandas as pd
                        # Convert batch metadata to proper format
                        meta_df = pd.DataFrame({'slide_name': batch_metadata})
                        harmony_embedding = harmonize(
                            embedding_data, 
                            meta_df, 
                            batch_key='slide_name',
                            use_gpu=use_gpu and torch.cuda.is_available()
                        )
                    elif HARMONY_METHOD == "harmonypy":
                        # CPU version (still fast)
                        import pandas as pd
                        # Convert to DataFrame for harmonypy
                        meta_df = pd.DataFrame({'batch': batch_metadata})
                        harmony_result = hm.run_harmony(
                            embedding_data.T,  # harmonypy expects features x cells
                            meta_df,
                            vars_use=['batch'],
                            verbose=True
                        )
                        harmony_embedding = harmony_result.Z_corr.T  # transpose back to cells x features
                    
                    # Store corrected features
                    adata.obsm['X_harmony'] = harmony_embedding
                    adata.obsm['X_spectral'] = harmony_embedding  # Update main reduced features
                    
                    gpu_status = "GPU" if use_gpu and torch.cuda.is_available() else "CPU"
                    print(f"         ✅ Harmony batch correction completed ({gpu_status})")
                    print(f"         📊 Output shape: {harmony_embedding.shape}")
                    method = f"{method}_HarmonyBatchCorrected"
                    
                except Exception as e:
                    print(f"         ⚠️  Harmony batch correction failed: {e}")
                    print(f"         📢 Using uncorrected embedding")
            else:
                print(f"         ⚠️  Harmony not available - install with: pip install harmony-pytorch")
                print(f"         📢 Using uncorrected embedding")
        else:
            print(f"         ⚠️  Only {unique_slides} slide(s), skipping batch correction")
        
        # Extract reduced features
        print(f"      📊 Available obsm keys: {list(adata.obsm.keys())}")
        if 'X_spectral' in adata.obsm:
            reduced_features = adata.obsm['X_spectral']
            print(f"      ✅ Using X_spectral: {reduced_features.shape}")
        else:
            print(f"      ⚠️  X_spectral not found, using adata.X instead")
            if hasattr(adata.X, 'toarray'):
                reduced_features = adata.X.toarray()
            else:
                reduced_features = adata.X
            # Store it in obsm for consistency
            adata.obsm['X_spectral'] = reduced_features
            print(f"      ✅ Stored current features as X_spectral: {reduced_features.shape}")
        
        reduction_time = time.time() - start_time
        
        print(f"   ✅ SnapATAC2 reduction completed in {reduction_time:.1f}s ({method})")
        print(f"   📊 Reduced features shape: {reduced_features.shape}")
        print(f"   📊 Compression ratio: {features.shape[1]}/{reduced_features.shape[1]} = {features.shape[1]/reduced_features.shape[1]:.1f}x")
        
        # Use the original adata (which may have Harmony corrections) instead of creating new one
        # Keep original .X intact, reduced features are already in adata.obsm['X_spectral']
        # Store original features in .obsm for reference  
        adata.obsm['X_original'] = features.astype('float32')
        
        # The adata already has all metadata and batch corrections (Harmony)
        # X_spectral contains the final reduced+corrected features
        adata_reduced = adata
        
        reduction_metrics = {
            'method': method,
            'reduction_time': reduction_time,
            'n_components': n_components,
            'original_dims': features.shape[1],
            'reduced_dims': reduced_features.shape[1],
            'compression_ratio': features.shape[1] / reduced_features.shape[1],
            'variance_explained': None,  # SnapATAC2 doesn't provide this directly
            'batch_correction_applied': 'BatchCorrected' in method,
            'n_slides_corrected': unique_slides if unique_slides >= 2 else 0
        }
        
        return reduced_features, adata_reduced, reduction_metrics
        
    except Exception as e:
        print(f"   ❌ SnapATAC2 reduction failed: {e}")
        print(f"   🛑 NO PCA FALLBACK - Script will exit for diagnosis")
        raise e  # Force complete failure



def create_global_scanpy_object_with_reduction(features, metadata, k_neighbors, n_components=50, use_gpu=True):
    """Create scanpy object for global clustering with SnapATAC2 dimensionality reduction"""
    print(f"\n🧬 Creating Global Scanpy Object with Dimensionality Reduction")
    print(f"   📊 Tiles: {len(features):,}")
    print(f"   📊 Original features: {features.shape[1]}")
    
    # Step 1: SnapATAC2 dimensionality reduction
    reduced_features, adata, reduction_metrics = perform_snapatac2_dimensionality_reduction(
        features, metadata, n_components=n_components, use_gpu=use_gpu
    )
    
    # Step 2: Compute neighbors on reduced features
    print(f"   🔗 Computing global neighbors graph (K={k_neighbors}) on reduced features...")
    start_time = time.time()
    
    # Get the reduced features for neighbor computation
    if 'X_spectral' in adata.obsm:
        spectral_features = adata.obsm['X_spectral']
        print(f"       📊 Using X_spectral features: {spectral_features.shape}")
    else:
        # Fallback to reduced_features from function return
        spectral_features = reduced_features
        print(f"       📊 Using returned reduced features: {spectral_features.shape}")
    
    # Ensure we have valid reduced features
    if spectral_features.shape[1] > 100:
        print(f"       ⚠️  Features seem unreduced ({spectral_features.shape[1]} dims), using first 50 components")
        spectral_features = spectral_features[:, :50]
    
    print(f"       📊 Final features for neighbors: {spectral_features.shape}")
    print(f"       📊 Data type: {spectral_features.dtype}")
    
    try:
        if SNAPATAC2_AVAILABLE:
            print(f"       🚀 Using SnapATAC2 neighbors computation...")
            
            # IMPORTANT: SnapATAC2 expects data in .X and may need specific format
            # Let's use the main adata with spectral features properly set
            
            # Store the original .X safely
            original_X = adata.X.copy()
            
            # Temporarily replace .X with spectral features for SnapATAC2
            print(f"       📊 Setting spectral features as .X for SnapATAC2: {spectral_features.shape}")
            
            # SnapATAC2 might expect sparse matrix - convert if needed
            from scipy.sparse import csr_matrix
            if not hasattr(spectral_features, 'toarray'):
                # Convert dense to sparse (SnapATAC2 preference)
                spectral_sparse = csr_matrix(spectral_features.astype('float32'))
                print(f"       🔄 Converted to sparse matrix for SnapATAC2")
            else:
                spectral_sparse = spectral_features.astype('float32')
                print(f"       ✅ Already sparse matrix")
            
            adata.X = spectral_sparse
            
            # Ensure X_spectral is also available in obsm (SnapATAC2 may look for it)
            adata.obsm['X_spectral'] = spectral_features.astype('float32')
            
            print(f"       📊 adata prepared for SnapATAC2: {adata.shape}")
            print(f"       📊 adata.X.shape: {adata.X.shape}")
            print(f"       📊 Available obsm keys: {list(adata.obsm.keys())}")
            
            try:
                # SnapATAC2 may require specific preprocessing steps before knn
                print(f"       🔄 Running SnapATAC2 preprocessing...")
                
                # Try to run minimal preprocessing that SnapATAC2 might expect
                # But skip heavy steps since we already have reduced features
                try:
                    # Some SnapATAC2 versions may expect these to be set
                    if not hasattr(adata, 'var'):
                        adata.var_names_unique()
                    if not hasattr(adata, 'obs'):
                        adata.obs_names_unique()
                    
                    print(f"       📊 Basic adata validation completed")
                except Exception as prep_e:
                    print(f"       ⚠️  Basic preprocessing warning: {prep_e}")
                
                # Compute neighbors with SnapATAC2 on the properly formatted adata
                print(f"       🚀 Running snap.pp.knn with k={k_neighbors}...")
                
                # Try different SnapATAC2 approaches
                try:
                    # Method 1: Standard preprocessing approach
                    snap.pp.knn(
                        adata,
                        n_neighbors=k_neighbors
                    )
                    print(f"       ✅ Method 1 (snap.pp.knn) succeeded")
                except Exception as method1_e:
                    print(f"       ⚠️  Method 1 (snap.pp.knn) failed: {method1_e}")
                    
                    # Method 2: Try tools approach
                    try:
                        print(f"       🔄 Trying Method 2 (snap.tl.knn)...")
                        snap.tl.knn(
                            adata,
                            n_neighbors=k_neighbors
                        )
                        print(f"       ✅ Method 2 (snap.tl.knn) succeeded")
                    except Exception as method2_e:
                        print(f"       ⚠️  Method 2 (snap.tl.knn) failed: {method2_e}")
                        
                        # Method 3: Try with use_rep parameter
                        try:
                            print(f"       🔄 Trying Method 3 (with use_rep='X')...")
                            snap.pp.knn(
                                adata,
                                n_neighbors=k_neighbors,
                                use_rep='X'
                            )
                            print(f"       ✅ Method 3 (with use_rep) succeeded")
                        except Exception as method3_e:
                            print(f"       ❌ All SnapATAC2 methods failed:")
                            print(f"           Method 1: {method1_e}")
                            print(f"           Method 2: {method2_e}")
                            print(f"           Method 3: {method3_e}")
                            raise method3_e
                
                # Restore original .X 
                adata.X = original_X
                
                print(f"       ✅ SnapATAC2 neighbors computed successfully")
                print(f"       📊 Neighbor structures created: {list(adata.uns.keys()) if 'neighbors' in adata.uns else 'No neighbors key'}")
                print(f"       📊 Graph matrices: {list(adata.obsp.keys())}")
                
                method = "SnapATAC2"
                
            except Exception as snapatac_e:
                # Restore original .X in case of failure
                adata.X = original_X
                print(f"       ❌ SnapATAC2 knn failed: {snapatac_e}")
                print(f"       🔍 SnapATAC2 debug info:")
                print(f"           adata.shape: {adata.shape}")
                print(f"           adata.X.shape: {adata.X.shape}")
                print(f"           spectral_features.shape: {spectral_features.shape}")
                print(f"           k_neighbors: {k_neighbors}")
                raise snapatac_e  # Re-raise to trigger fallback
            
        elif use_gpu and GPU_LEIDEN_AVAILABLE:
            print(f"       🚀 Using GPU neighbors computation...")
            
            # Create AnnData with reduced features in .X
            adata_for_neighbors = sc.AnnData(X=spectral_features.astype('float32'))
            for col in ['slide_name']:
                if col in adata.obs.columns:
                    adata_for_neighbors.obs[col] = adata.obs[col].values
            
            import rapids_singlecell as rsc
            rsc.pp.neighbors(
                adata_for_neighbors,
                n_neighbors=k_neighbors,
                metric='euclidean'
            )
            
            # Transfer back to main adata
            if 'neighbors' in adata_for_neighbors.uns:
                adata.uns['neighbors'] = adata_for_neighbors.uns['neighbors'].copy()
            for key in ['connectivities', 'distances']:
                if key in adata_for_neighbors.obsp:
                    adata.obsp[key] = adata_for_neighbors.obsp[key].copy()
            
            adata.obsm['X_spectral'] = spectral_features.astype('float32')
            method = "GPU"
            
        else:
            print(f"       💾 Using CPU neighbors computation...")
            
            # Create AnnData with reduced features in .X for scanpy
            adata_for_neighbors = sc.AnnData(X=spectral_features.astype('float32'))
            for col in ['slide_name']:
                if col in adata.obs.columns:
                    adata_for_neighbors.obs[col] = adata.obs[col].values
            
            # Use scanpy neighbors on reduced features
            sc.pp.neighbors(
                adata_for_neighbors,
                n_neighbors=k_neighbors,
                use_rep='X',  # Explicitly use .X (our reduced features)
                metric='euclidean',
                copy=False
            )
            
            # Transfer back to main adata
            if 'neighbors' in adata_for_neighbors.uns:
                adata.uns['neighbors'] = adata_for_neighbors.uns['neighbors'].copy()
            for key in ['connectivities', 'distances']:
                if key in adata_for_neighbors.obsp:
                    adata.obsp[key] = adata_for_neighbors.obsp[key].copy()
            
            adata.obsm['X_spectral'] = spectral_features.astype('float32')
            method = "CPU"
        
        neighbors_time = time.time() - start_time
        print(f"   ✅ Global neighbors computed in {neighbors_time:.1f}s ({method})")
        
    except Exception as e:
        print(f"   ❌ All neighbor methods failed: {e}")
        print(f"   🛑 SnapATAC2 must be fixed - no fallback allowed")
        print(f"   🔍 Debug information:")
        print(f"       SNAPATAC2_AVAILABLE: {SNAPATAC2_AVAILABLE}")
        print(f"       GPU_LEIDEN_AVAILABLE: {GPU_LEIDEN_AVAILABLE}")
        print(f"       spectral_features.shape: {spectral_features.shape}")
        print(f"       k_neighbors: {k_neighbors}")
        print(f"       adata.shape: {adata.shape}")
        if 'X_spectral' in adata.obsm:
            print(f"       adata.obsm['X_spectral'].shape: {adata.obsm['X_spectral'].shape}")
        print(f"   💡 Please check SnapATAC2 installation and requirements")
        raise e  # Force failure to diagnose the real issue
    
    # Store reduction metrics in adata
    adata.uns['reduction_metrics'] = reduction_metrics
    adata.uns['neighbors_time'] = neighbors_time
    adata.uns['neighbors_method'] = method
    
    # Verify the final adata has what we need
    print(f"   🔍 Final adata verification:")
    print(f"       Shape: {adata.shape}")
    print(f"       .X shape: {adata.X.shape}")
    if 'X_spectral' in adata.obsm:
        print(f"       .obsm['X_spectral'] shape: {adata.obsm['X_spectral'].shape}")
    print(f"       Neighbors computed: {'neighbors' in adata.uns}")
    if 'connectivities' in adata.obsp:
        print(f"       Connectivity matrix: {adata.obsp['connectivities'].shape}")
    
    return adata



def create_progress_bar(current, total, prefix="Progress", bar_length=40):
    """Create ASCII progress bar for terminal display"""
    if total == 0:
        return f"{prefix}: Complete"
    
    percent = current / total
    filled_length = int(bar_length * percent)
    bar = '█' * filled_length + '▒' * (bar_length - filled_length)
    
    return f"{prefix}: |{bar}| {current}/{total} ({percent*100:.1f}%)"

def display_optimization_progress(resolution_idx, total_resolutions, current_resolution, 
                                 current_score, best_score, best_resolution):
    """Display real-time optimization progress"""
    print(f"\n📊 OPTIMIZATION PROGRESS")
    print("=" * 60)
    
    # Progress bar
    progress = create_progress_bar(resolution_idx + 1, total_resolutions, "Resolution Testing")
    print(f"   {progress}")
    
    # Current testing info
    print(f"   🔬 Testing resolution: {current_resolution:.1f}")
    if current_score is not None:
        print(f"   📈 Current iLISI score: {current_score:.3f}")
    
    # Best so far
    if best_score > -np.inf:
        print(f"   🎯 Best resolution so far: {best_resolution:.1f} (iLISI: {best_score:.3f})")
    
    print("=" * 60)

def perform_global_crude_clustering_optimization_ilisi(adata, crude_resolutions, k_neighbors=90, batch_key='slide_name', use_gpu=True, output_dir=None):
    """
    Perform global crude clustering with multiple resolutions and iLISI optimization (batch effect aware)
    
    Args:
        adata: AnnData object with reduced features and metadata
        crude_resolutions: list of resolutions to test
        k_neighbors: number of neighbors for iLISI computation
        batch_key: column name for batch information (e.g., 'slide_name')
        use_gpu: whether to use GPU acceleration
    
    Returns:
        optimal_resolution, best_crude_labels, optimization_results
    """
    print(f"\n🧪 Global Crude Clustering Optimization with iLISI")
    print(f"   Testing resolutions: {crude_resolutions}")
    print(f"   Processing {adata.n_obs:,} tiles from {adata.obs[batch_key].nunique()} slides")
    print(f"   Using iLISI (batch effect aware) with K={k_neighbors}")
    
    if not SCIB_ILISI_AVAILABLE:
        print(f"   ⚠️  scib.metrics not available, falling back to legacy optimization")
        return perform_global_crude_clustering_optimization_legacy(adata, crude_resolutions, k_neighbors, use_gpu)
    
    optimization_results = []
    best_score = -np.inf
    optimal_resolution = crude_resolutions[0]
    best_crude_labels = None
    
    for resolution_idx, resolution in enumerate(crude_resolutions):
        # Display optimization progress
        display_optimization_progress(
            resolution_idx, len(crude_resolutions), resolution,
            None, best_score, optimal_resolution if best_score > -np.inf else None
        )
        
        print(f"      Testing global resolution {resolution:.1f}...")
        
        # Perform clustering
        leiden_labels, clustering_metrics = perform_global_leiden_clustering(
            adata, resolution=resolution, use_gpu=use_gpu
        )
        
        # Add cluster labels to adata for iLISI computation
        adata.obs['cluster_temp'] = leiden_labels.astype(str)
        
        # Generate UMAP visualization for this resolution
        if output_dir is None:
            output_dir = Path('./optimization_results')
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        umap_plot_path = generate_umap_visualization_for_resolution(
            adata, resolution, output_dir, method_name="iLISI_optimization", use_gpu=use_gpu
        )
        
        # Compute iLISI scores (batch effect aware)
        ilisi_score = compute_ilisi_score_gpu(
            adata, 
            batch_key=batch_key, 
            label_key='cluster_temp', 
            k_neighbors=k_neighbors, 
            use_gpu=use_gpu
        )
        
        if ilisi_score is not None:
            n_clusters = len(np.unique(leiden_labels))
            print(f"         Global iLISI score: {ilisi_score:.3f} (higher = better batch mixing)")
            print(f"         Clusters found: {n_clusters}")
            
            optimization_results.append({
                'resolution': resolution,
                'n_clusters': n_clusters,
                'ilisi_score': ilisi_score,
                'clustering_metrics': clustering_metrics
            })
            
            # iLISI: higher is better (good batch mixing)
            if ilisi_score > best_score:
                best_score = ilisi_score
                optimal_resolution = resolution
                best_crude_labels = leiden_labels.copy()
                print(f"         🎯 NEW BEST SCORE! Resolution {resolution:.1f} → iLISI {ilisi_score:.3f}")
            
            # Display updated progress with current score
            display_optimization_progress(
                resolution_idx, len(crude_resolutions), resolution,
                ilisi_score, best_score, optimal_resolution
            )
        else:
            print(f"         Global iLISI computation failed")
        
        # Cleanup temporary cluster column
        adata.obs.drop('cluster_temp', axis=1, inplace=True)
    
    print(f"   🎯 Optimal global crude resolution: {optimal_resolution:.1f} (iLISI: {best_score:.3f})")
    print(f"   📊 Best batch mixing achieved with {len(np.unique(best_crude_labels))} clusters")
    
    return optimal_resolution, best_crude_labels, optimization_results

def perform_global_crude_clustering_optimization_legacy(adata, crude_resolutions, k_neighbors=40, use_gpu=True):
    """
    Legacy clustering optimization using original LISI (fallback)
    """
    print(f"   🔄 Using legacy LISI optimization (fallback)")
    
    optimization_results = []
    best_score = -np.inf
    optimal_resolution = crude_resolutions[0]
    best_crude_labels = None
    
    for resolution in crude_resolutions:
        print(f"      Testing global resolution {resolution:.1f}...")
        
        # Perform clustering
        leiden_labels, clustering_metrics = perform_global_leiden_clustering(
            adata, resolution=resolution, use_gpu=use_gpu
        )
        
        # Compute legacy LISI scores
        lisi_metrics = evaluate_clustering_with_lisi_legacy(
            adata.X, leiden_labels, k_neighbors=k_neighbors, use_gpu=use_gpu
        )
        
        if lisi_metrics is not None:
            score = lisi_metrics['normalized_lisi']
            print(f"         Global LISI score: {lisi_metrics['mean_lisi']:.3f}, "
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
            print(f"         Global LISI computation failed")
    
    print(f"   🎯 Optimal global crude resolution: {optimal_resolution:.1f} (normalized LISI: {best_score:.3f})")
    
    return optimal_resolution, best_crude_labels, optimization_results



def display_realtime_clustering_metrics(labels, metadata, step_name="Clustering"):
    """Display real-time clustering quality metrics during processing"""
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    n_tiles = len(labels)
    
    print(f"\n⚡ REAL-TIME {step_name.upper()} METRICS")
    print("=" * 50)
    
    # Basic metrics
    avg_cluster_size = n_tiles / n_clusters if n_clusters > 0 else 0
    print(f"   🎯 Clusters Found: {n_clusters}")
    print(f"   📊 Average Size: {avg_cluster_size:.1f} tiles")
    
    # Size distribution
    cluster_sizes = []
    for cluster_id in unique_labels:
        size = np.sum(labels == cluster_id)
        cluster_sizes.append(size)
    
    if cluster_sizes:
        min_size = min(cluster_sizes)
        max_size = max(cluster_sizes)
        print(f"   📏 Size Range: {min_size:,} - {max_size:,} tiles")
        
        # Quality indicators
        very_small_clusters = sum(1 for size in cluster_sizes if size < 50)
        large_clusters = sum(1 for size in cluster_sizes if size > 1000)
        
        if very_small_clusters > 0:
            print(f"   ⚠️  Small clusters (<50 tiles): {very_small_clusters}")
        if large_clusters > 0:
            print(f"   📈 Large clusters (>1K tiles): {large_clusters}")
    
    # Slide diversity (if metadata available)
    if 'slide_name' in metadata.columns:
        slides_per_cluster = []
        single_slide_count = 0
        
        for cluster_id in unique_labels:
            cluster_mask = labels == cluster_id
            if hasattr(metadata, 'iloc'):
                cluster_metadata = metadata.iloc[cluster_mask] if len(metadata) == len(labels) else metadata[metadata.index.isin(np.where(cluster_mask)[0])]
            else:
                cluster_metadata = metadata[cluster_mask]
            
            if 'slide_name' in cluster_metadata.columns:
                n_slides = cluster_metadata['slide_name'].nunique()
                slides_per_cluster.append(n_slides)
                if n_slides == 1:
                    single_slide_count += 1
        
        if slides_per_cluster:
            avg_slides = np.mean(slides_per_cluster)
            print(f"   🗂️  Avg slides/cluster: {avg_slides:.1f}")
            if single_slide_count > 0:
                print(f"   ⚠️  Single-slide clusters: {single_slide_count}/{n_clusters} ({single_slide_count/n_clusters*100:.1f}%)")
    
    print("=" * 50)

def perform_global_leiden_clustering(adata, resolution=1.0, use_gpu=True):
    """Perform global Leiden clustering with real-time metrics"""
    print(f"   Global Leiden Clustering (resolution={resolution})")
    print(f"   Processing {adata.n_obs:,} tiles")
    
    # Verify that neighbors have been computed
    if 'neighbors' not in adata.uns:
        print(f"      ❌ No neighbor graph found in adata.uns")
        raise ValueError("Neighbor graph must be computed before clustering")
    
    if 'connectivities' not in adata.obsp:
        print(f"      ❌ No connectivity matrix found in adata.obsp")
        raise ValueError("Connectivity matrix must be computed before clustering")
    
    print(f"      ✅ Neighbor graph verified: {adata.obsp['connectivities'].shape}")
    
    start_time = time.time()
    
    try:
        if SNAPATAC2_AVAILABLE:
            print(f"      🚀 Using SnapATAC2 Leiden clustering...")
            
            # Ensure the graph is available for SnapATAC2
            snap.tl.leiden(
                adata,
                resolution=resolution,
                key_added='global_leiden'
            )
            leiden_labels = adata.obs['global_leiden'].astype(int).values
            method = "SnapATAC2"
            
        elif use_gpu and GPU_LEIDEN_AVAILABLE:
            print(f"      🚀 Using GPU Leiden clustering...")
            
            # Use rapids for GPU clustering
            import rapids_singlecell as rsc
            rsc.tl.leiden(adata, resolution=resolution, key_added='global_leiden')
            leiden_labels = adata.obs['global_leiden'].astype(int).values
            method = "GPU"
            
        else:
            print(f"      💾 Using CPU Leiden clustering...")
            
            # Standard scanpy leiden
            sc.tl.leiden(
                adata,
                resolution=resolution,
                key_added='global_leiden',
                n_iterations=10
            )
            leiden_labels = adata.obs['global_leiden'].astype(int).values
            method = "CPU"
        
        clustering_time = time.time() - start_time
        
        # Calculate metrics
        unique_clusters, counts = np.unique(leiden_labels, return_counts=True)
        n_clusters = len(unique_clusters)
        
        print(f"      ✅ Global Leiden clustering completed in {clustering_time:.1f}s ({method})")
        print(f"      📊 Global clusters found: {n_clusters}")
        print(f"      📊 Largest cluster: {max(counts):,} tiles")
        print(f"      📊 Smallest cluster: {min(counts):,} tiles")
        print(f"      📊 Average cluster size: {np.mean(counts):.1f} tiles")
        
        # Display real-time quality metrics
        display_realtime_clustering_metrics(leiden_labels, adata.obs, f"Global Leiden (res={resolution})")
        
        # Show cluster distribution
        if n_clusters <= 30:
            print(f"   📈 Global cluster distribution:")
            for cluster_id, count in zip(unique_clusters, counts):
                percentage = (count / len(leiden_labels)) * 100
                print(f"      Global Cluster {cluster_id:3d}: {count:5,} tiles ({percentage:5.1f}%)")
        else:
            print(f"   📈 Top 15 largest global clusters:")
            sorted_indices = np.argsort(counts)[::-1][:15]
            for i, idx in enumerate(sorted_indices):
                cluster_id = unique_clusters[idx]
                count = counts[idx]
                percentage = (count / len(leiden_labels)) * 100
                print(f"      #{i+1:2d} Global Cluster {cluster_id:3d}: {count:5,} tiles ({percentage:5.1f}%)")
        
        return leiden_labels, {
            'n_clusters': int(n_clusters),
            'clustering_time': float(clustering_time),
            'cluster_sizes': [int(x) for x in counts],
            'method': method,
            'resolution': float(resolution),
            'cluster_distribution': [(int(cluster_id), int(count)) for cluster_id, count in zip(unique_clusters, counts)]
        }
        
    except Exception as e:
        print(f"   ❌ Global Leiden clustering failed: {e}")
        print(f"   🔍 Debug info:")
        print(f"      adata.shape: {adata.shape}")
        print(f"      adata.X.shape: {adata.X.shape}")
        print(f"      'neighbors' in uns: {'neighbors' in adata.uns}")
        print(f"      'connectivities' in obsp: {'connectivities' in adata.obsp}")
        if 'X_spectral' in adata.obsm:
            print(f"      X_spectral.shape: {adata.obsm['X_spectral'].shape}")
        raise

def create_cluster_mapping(metadata, global_labels, slide_cluster_mapping):
    """Create local → global cluster mapping table"""
    print(f"\n🗺️  Creating Cluster Mapping Structure")
    
    # Create comprehensive mapping
    mapping_records = []
    
    # Add global cluster assignments to metadata
    metadata_with_global = metadata.copy()
    metadata_with_global['global_cluster_id'] = global_labels
    
    # Group by slide and phase1 cluster
    groups = metadata_with_global.groupby(['slide_name', 'phase1_cluster_id'])
    
    for (slide_name, phase1_cluster_id), group in groups:
        # Get global cluster assignments for this local cluster
        global_assignments = group['global_cluster_id'].values
        unique_global, counts = np.unique(global_assignments, return_counts=True)
        
        # Primary global cluster (most common assignment)
        primary_global_cluster = unique_global[np.argmax(counts)]
        primary_count = max(counts)
        total_tiles = len(group)
        
        # Calculate assignment confidence
        confidence = primary_count / total_tiles
        
        mapping_record = {
            'slide_name': slide_name,
            'phase1_cluster_id': phase1_cluster_id,
            'primary_global_cluster_id': primary_global_cluster,
            'assignment_confidence': confidence,
            'total_tiles_in_phase1_cluster': total_tiles,
            'tiles_in_primary_global_cluster': primary_count,
            'global_cluster_distribution': dict(zip(unique_global.tolist(), counts.tolist()))
        }
        
        mapping_records.append(mapping_record)
    
    mapping_df = pd.DataFrame(mapping_records)
    
    print(f"   ✅ Cluster mapping created")
    print(f"   📊 Local clusters mapped: {len(mapping_df)}")
    print(f"   📊 Average assignment confidence: {mapping_df['assignment_confidence'].mean():.3f}")
    print(f"   📊 High confidence mappings (>0.8): {(mapping_df['assignment_confidence'] > 0.8).sum()}")
    
    return mapping_df, metadata_with_global

def create_map_structure(features, knn_graph_info, global_labels, metadata, output_dir):
    """Create "Map Ultime" structure for David Knapp integration"""
    print(f"\n🗺️  Creating 'Map Ultime' Structure")
    
    map_structure = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'version': '1.0',
        'description': 'Hierarchical KNN + Leiden clustering map for rapid tile assignment',
        
        # Pre-computed structures for fast remapping
        'feature_index': {
            'n_tiles': len(features),
            'feature_dimensions': features.shape[1],
            'data_type': str(features.dtype)
        },
        
        'knn_graph': {
            'k_neighbors': knn_graph_info['k_neighbors'],
            'build_method': knn_graph_info['method'],
            'build_time': knn_graph_info['build_time']
        },
        
        'clustering': {
            'global_clusters': len(np.unique(global_labels)),
            'resolution': 1.0,  # Default from args
            'algorithm': 'Leiden'
        },
        
        # Mapping functions
        'remapping_api': {
            'description': 'API for assigning new tiles to existing clusters',
            'methods': ['knn_assignment', 'feature_similarity'],
            'supported_formats': ['single_tile', 'batch_tiles']
        }
    }
    
    # Save map structure metadata
    map_file = Path(output_dir) / 'map_structure.json'
    with open(map_file, 'w') as f:
        json.dump(convert_numpy_types_for_json(map_structure), f, indent=2)
    
    # Save pre-computed data for fast remapping
    print(f"   💾 Saving pre-computed remapping data...")
    
    # Save feature centroids for each global cluster
    cluster_centroids = {}
    for cluster_id in np.unique(global_labels):
        cluster_mask = global_labels == cluster_id
        cluster_features = features[cluster_mask]
        centroid = np.mean(cluster_features, axis=0)
        cluster_centroids[int(cluster_id)] = centroid.tolist()
    
    centroids_file = Path(output_dir) / 'global_cluster_centroids.json'
    with open(centroids_file, 'w') as f:
        json.dump(convert_numpy_types_for_json(cluster_centroids), f)
    
    # Save feature index mapping
    feature_mapping = {
        'tile_id_to_feature_index': {str(k): int(v) for k, v in metadata['global_tile_index'].to_dict().items()},
        'slide_to_tiles': {slide: [int(x) for x in tiles] for slide, tiles in metadata.groupby('slide_name')['global_tile_index'].apply(list).to_dict().items()},
        'phase1_cluster_to_tiles': {f"{slide}_cluster_{int(cluster_id)}": [int(x) for x in tiles]
                                   for (slide, cluster_id), tiles in 
                                   metadata.groupby(['slide_name', 'phase1_cluster_id'])['global_tile_index'].apply(list).to_dict().items()}
    }
    
    mapping_file = Path(output_dir) / 'feature_index_mapping.json'
    with open(mapping_file, 'w') as f:
        json.dump(convert_numpy_types_for_json(feature_mapping), f)
    
    print(f"   ✅ Map structure created and saved")
    print(f"   📁 Files: map_structure.json, global_cluster_centroids.json, feature_index_mapping.json")
    
    return map_structure

def perform_cluster_diagnostic_analysis(viz_metadata, viz_labels, diagnostic_categories):
    """Perform statistical analysis of cluster-diagnostic associations"""
    print(f"   🧪 Performing cluster-diagnostic analysis...")
    
    # Create DataFrame for analysis
    analysis_df = pd.DataFrame({
        'global_cluster_id': viz_labels,
        'diagnostic_category': diagnostic_categories
    })
    
    # Remove unknown diagnostics and normalize
    analysis_df = analysis_df[analysis_df['diagnostic_category'] != 'unknown'].copy()
    
    # Normalize diagnostic categories to lowercase
    analysis_df['diagnostic_normalized'] = analysis_df['diagnostic_category'].str.lower()
    
    # Map common variations to standard names
    analysis_df['diagnostic_normalized'] = analysis_df['diagnostic_normalized'].replace({
        'cancer': 'cancer',
        'nocancer': 'no_cancer',
        'no_cancer': 'no_cancer'
    })
    
    if len(analysis_df) == 0:
        print(f"      ❌ No valid diagnostic data for analysis")
        return None
    
    print(f"      📊 Analyzing {len(analysis_df)} tiles across {analysis_df['global_cluster_id'].nunique()} clusters")
    print(f"      🔍 Diagnostic categories found: {analysis_df['diagnostic_normalized'].value_counts().to_dict()}")
    
    # Check if scipy is available for statistical tests
    if not SCIPY_AVAILABLE:
        print(f"      ❌ scipy not available for statistical tests")
        return None
    
    # Perform Fisher's exact test for each cluster
    test_results = []
    unique_clusters = sorted(analysis_df['global_cluster_id'].unique())
    
    for cluster_id in unique_clusters:
        cluster_mask = analysis_df['global_cluster_id'] == cluster_id
        
        # Create 2x2 contingency table for this cluster using normalized diagnostics
        cluster_cancer = sum((cluster_mask) & (analysis_df['diagnostic_normalized'] == 'cancer'))
        cluster_no_cancer = sum((cluster_mask) & (analysis_df['diagnostic_normalized'] == 'no_cancer'))
        other_cancer = sum((~cluster_mask) & (analysis_df['diagnostic_normalized'] == 'cancer'))
        other_no_cancer = sum((~cluster_mask) & (analysis_df['diagnostic_normalized'] == 'no_cancer'))
        
        # Fisher's exact test
        if cluster_cancer + cluster_no_cancer > 0 and other_cancer + other_no_cancer > 0:
            try:
                odds_ratio, p_fisher = fisher_exact([[cluster_cancer, cluster_no_cancer],
                                                   [other_cancer, other_no_cancer]])
                
                # Determine enrichment direction
                cluster_cancer_prop = cluster_cancer / (cluster_cancer + cluster_no_cancer)
                overall_cancer_prop = (cluster_cancer + other_cancer) / len(analysis_df)
                
                enriched_in = 'cancer' if cluster_cancer_prop > overall_cancer_prop else 'no_cancer'
                
                # Calculate effect size (log odds ratio for heatmap)
                log_odds_ratio = np.log2(odds_ratio) if odds_ratio > 0 else 0
                
                test_result = {
                    'global_cluster_id': cluster_id,
                    'cluster_cancer': cluster_cancer,
                    'cluster_no_cancer': cluster_no_cancer,
                    'cluster_total': cluster_cancer + cluster_no_cancer,
                    'cluster_cancer_prop': cluster_cancer_prop,
                    'odds_ratio': odds_ratio,
                    'log_odds_ratio': log_odds_ratio,
                    'p_fisher': p_fisher,
                    'enriched_in': enriched_in,
                    'significant_fisher': p_fisher < 0.05,
                    'association_strength': abs(log_odds_ratio) if not np.isinf(log_odds_ratio) else 0
                }
                
                test_results.append(test_result)
                
            except Exception as e:
                print(f"         ⚠️  Failed to test cluster {cluster_id}: {e}")
    
    if test_results:
        test_df = pd.DataFrame(test_results)
        
        # Bonferroni correction
        n_tests = len(test_df)
        bonferroni_alpha = 0.05 / n_tests
        test_df['significant_fisher_bonferroni'] = test_df['p_fisher'] < bonferroni_alpha
        
        # Summary
        n_significant = test_df['significant_fisher'].sum()
        n_significant_bonferroni = test_df['significant_fisher_bonferroni'].sum()
        
        print(f"      📊 Test results:")
        print(f"         Significant clusters (p < 0.05): {n_significant}/{len(test_df)}")
        print(f"         Significant after Bonferroni: {n_significant_bonferroni}/{len(test_df)}")
        
        # Top significant clusters
        if n_significant > 0:
            top_significant = test_df[test_df['significant_fisher']].nsmallest(5, 'p_fisher')
            print(f"         Top significant clusters:")
            for _, row in top_significant.iterrows():
                cluster_id = row['global_cluster_id']
                p_val = row['p_fisher']
                enrichment = row['enriched_in']
                cancer_prop = row['cluster_cancer_prop']
                print(f"         Cluster {cluster_id:2d}: p={p_val:.2e}, {enrichment} enriched ({cancer_prop:.1%} cancer)")
        
        return test_df
    else:
        print(f"      ❌ No valid statistical tests performed")
        return None

def extract_diagnostic_from_metadata(metadata):
    """Extract diagnostic category from metadata (filename, diagnostic, etc.)"""
    print(f"   🔍 Extracting diagnostic information...")
    
    # Check if diagnostic columns already exist
    if 'diagnostic_category' in metadata.columns:
        print(f"      ✅ Found 'diagnostic_category' column")
        return metadata['diagnostic_category']
    elif 'diagnostic' in metadata.columns:
        print(f"      ✅ Found 'diagnostic' column, extracting category")
        def extract_category(diagnostic):
            if pd.isna(diagnostic):
                return 'unknown'
            diag_str = str(diagnostic).lower()
            if diag_str.startswith('cancer'):
                return 'cancer'
            elif diag_str.startswith('nocancer'):
                return 'no_cancer'
            else:
                return 'unknown'
        return metadata['diagnostic'].apply(extract_category)
    elif 'tile_filename' in metadata.columns:
        print(f"      ✅ Found 'tile_filename' column, extracting from filenames")
        def extract_from_filename(filename):
            if pd.isna(filename):
                return 'unknown'
            filename_str = str(filename).lower()
            if any(pattern in filename_str for pattern in ['nocancer100', 'nocancer200', 'nocancer']):
                return 'no_cancer'
            elif any(pattern in filename_str for pattern in ['cancer100', 'cancer200', 'cancer300', 'cancer']):
                return 'cancer'
            else:
                return 'unknown'
        return metadata['tile_filename'].apply(extract_from_filename)
    else:
        print(f"      ⚠️  No diagnostic information found, checking all columns...")
        # Check if any column contains diagnostic info
        for col in metadata.columns:
            if col.lower() in ['filename', 'file_path', 'path']:
                print(f"      🔍 Trying column: {col}")
                def extract_from_path(path):
                    if pd.isna(path):
                        return 'unknown'
                    path_str = str(path).lower()
                    if any(pattern in path_str for pattern in ['nocancer100', 'nocancer200', 'nocancer']):
                        return 'no_cancer'
                    elif any(pattern in path_str for pattern in ['cancer100', 'cancer200', 'cancer300', 'cancer']):
                        return 'cancer'
                    else:
                        return 'unknown'
                diagnostic_extracted = metadata[col].apply(extract_from_path)
                if (diagnostic_extracted != 'unknown').any():
                    print(f"      ✅ Successfully extracted from {col}")
                    return diagnostic_extracted
        
        print(f"      ❌ No diagnostic information found")
        return pd.Series(['unknown'] * len(metadata), index=metadata.index)

def analyze_cluster_slide_diversity_simple(metadata_with_global):
    """Simple slide diversity analysis - just count slides per cluster"""
    
    diversity_results = []
    
    for cluster_id in sorted(metadata_with_global['global_cluster_id'].unique()):
        cluster_mask = metadata_with_global['global_cluster_id'] == cluster_id
        cluster_data = metadata_with_global[cluster_mask]
        
        # Basic counts only
        n_slides = cluster_data['slide_name'].nunique()
        n_tiles = len(cluster_data)
        
        # Slide distribution
        slide_counts = cluster_data['slide_name'].value_counts()
        dominant_slide = slide_counts.index[0] if len(slide_counts) > 0 else 'None'
        dominant_slide_count = slide_counts.iloc[0] if len(slide_counts) > 0 else 0
        dominant_slide_pct = dominant_slide_count / n_tiles if n_tiles > 0 else 0
        
        # Flag single-slide clusters
        is_single_slide = n_slides == 1
        
        diversity_result = {
            'global_cluster_id': cluster_id,
            'n_slides': n_slides,
            'n_tiles': n_tiles,
            'dominant_slide': dominant_slide,
            'dominant_slide_pct': dominant_slide_pct,
            'is_single_slide': is_single_slide,
            'avg_tiles_per_slide': n_tiles / n_slides if n_slides > 0 else 0
        }
        
        diversity_results.append(diversity_result)
    
    diversity_df = pd.DataFrame(diversity_results)
    
    # Simple summary
    single_slide_clusters = diversity_df['is_single_slide'].sum()
    print(f"   📊 Slide diversity summary:")
    print(f"      Single-slide clusters: {single_slide_clusters}/{len(diversity_df)}")
    print(f"      Avg slides per cluster: {diversity_df['n_slides'].mean():.1f}")
    print(f"      Max slides in cluster: {diversity_df['n_slides'].max()}")
    
    return diversity_df

def generate_simple_cluster_stats(metadata_with_global, diversity_df):
    """Generate basic cluster statistics"""
    
    stats_list = []
    
    for cluster_id in sorted(metadata_with_global['global_cluster_id'].unique()):
        cluster_mask = metadata_with_global['global_cluster_id'] == cluster_id
        cluster_data = metadata_with_global[cluster_mask]
        diversity_row = diversity_df[diversity_df['global_cluster_id'] == cluster_id].iloc[0]
        
        # Basic counts
        n_tiles = len(cluster_data)
        n_slides = cluster_data['slide_name'].nunique()
        
        # Diagnostic distribution if available
        cancer_count = 0
        no_cancer_count = 0
        if 'diagnostic_category' in cluster_data.columns:
            diag_counts = cluster_data['diagnostic_category'].value_counts()
            cancer_count = diag_counts.get('Cancer', 0)
            no_cancer_count = diag_counts.get('NoCancer', 0)
        
        stats = {
            'global_cluster_id': cluster_id,
            'n_tiles': n_tiles,
            'n_slides': n_slides,
            'dominant_slide': diversity_row['dominant_slide'],
            'dominant_slide_pct': diversity_row['dominant_slide_pct'],
            'is_single_slide': diversity_row['is_single_slide'],
            'cancer_count': cancer_count,
            'no_cancer_count': no_cancer_count,
            'cancer_pct': cancer_count / n_tiles if n_tiles > 0 else 0
        }
        
        stats_list.append(stats)
    
    return pd.DataFrame(stats_list)

def create_simple_tile_galleries(metadata_with_global, phase1_dir, output_dir, max_tiles=20):
    """Create simple tile galleries with fewer tiles per cluster"""
    
    galleries_dir = Path(output_dir) / 'cluster_galleries'
    galleries_dir.mkdir(exist_ok=True)
    
    tile_galleries = {}
    
    for cluster_id in sorted(metadata_with_global['global_cluster_id'].unique()):
        cluster_mask = metadata_with_global['global_cluster_id'] == cluster_id
        cluster_data = metadata_with_global[cluster_mask]
        
        # Sample fewer tiles for simplicity
        sampled_tiles = cluster_data.sample(n=min(max_tiles, len(cluster_data)), random_state=42)
        
        # Create cluster gallery directory
        cluster_gallery_dir = galleries_dir / f'cluster_{cluster_id:03d}'
        cluster_gallery_dir.mkdir(exist_ok=True)
        
        # Copy tiles to gallery (simplified - just create placeholders for now)
        copied_tiles = []
        for idx, (_, tile_info) in enumerate(sampled_tiles.iterrows()):
            if idx >= max_tiles:  # Limit tiles
                break
                
            tile_filename = f'tile_{idx:03d}.jpg'
            copied_tiles.append({
                'filename': tile_filename,
                'slide_name': tile_info['slide_name'],
                'diagnostic': tile_info.get('diagnostic_category', 'unknown')
            })
        
        tile_galleries[cluster_id] = {
            'n_tiles': len(copied_tiles),
            'tiles': copied_tiles,
            'total_available': len(cluster_data)
        }
        
        if len(copied_tiles) > 0:
            print(f"      Cluster {cluster_id:3d}: {len(copied_tiles):2d} tiles")
    
    return tile_galleries

def generate_simple_interactive_html(umap_coords, global_labels, metadata_with_global, 
                                   cluster_stats, tile_galleries, output_dir):
    """Generate simplified interactive HTML"""
    
    # Prepare plot data
    plot_data = []
    for i, (coord, label) in enumerate(zip(umap_coords, global_labels)):
        tile_info = metadata_with_global.iloc[i]
        plot_data.append({
            'x': float(coord[0]),
            'y': float(coord[1]),
            'cluster': int(label),
            'slide': tile_info['slide_name'],
            'diagnostic': tile_info.get('diagnostic_category', 'unknown'),
        })
    
    html_template = f'''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Simple Cluster Explorer</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            display: flex;
            gap: 20px;
            height: 90vh;
        }}
        .left-panel {{
            width: 65%;
            background: white;
            border-radius: 8px;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .right-panel {{
            width: 35%;
            background: white;
            border-radius: 8px;
            padding: 20px;
            overflow-y: auto;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .stat-row {{
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid #eee;
        }}
        .stat-label {{ font-weight: bold; }}
        .stat-value {{ color: #007bff; }}
        .tile-gallery {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(60px, 1fr));
            gap: 5px;
            margin-top: 15px;
        }}
        .tile-gallery img {{
            width: 100%;
            height: 60px;
            object-fit: cover;
            border-radius: 4px;
            border: 1px solid #ddd;
        }}
        .cluster-title {{
            color: #007bff;
            font-size: 1.2em;
            font-weight: bold;
            margin-bottom: 15px;
        }}
        .warning {{
            background: #fff3cd;
            color: #856404;
            padding: 8px;
            border-radius: 4px;
            margin: 10px 0;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <h1>🧬 Simple Cluster Explorer</h1>
    
    <div class="container">
        <div class="left-panel">
            <div id="umap-plot" style="width: 100%; height: 85vh;"></div>
        </div>
        
        <div class="right-panel">
            <div id="cluster-details">
                <p>👆 Click on a cluster in the UMAP plot to view details</p>
            </div>
        </div>
    </div>

    <script>
        // Data
        const clusterStats = {json.dumps(cluster_stats.to_dict('records'))};
        const tileGalleries = {json.dumps(tile_galleries)};
        const plotData = {json.dumps(plot_data)};
        
        // Group by cluster
        const clusters = {{}};
        plotData.forEach(point => {{
            if (!clusters[point.cluster]) clusters[point.cluster] = [];
            clusters[point.cluster].push(point);
        }});
        
        // Create plot traces
        const traces = [];
        const colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'];
        
        Object.keys(clusters).forEach((clusterId, idx) => {{
            const clusterData = clusters[clusterId];
            traces.push({{
                x: clusterData.map(p => p.x),
                y: clusterData.map(p => p.y),
                mode: 'markers',
                type: 'scatter',
                name: `Cluster ${{clusterId}}`,
                text: clusterData.map(p => `Cluster: ${{p.cluster}}<br>Slide: ${{p.slide}}<br>Diagnostic: ${{p.diagnostic}}`),
                hovertemplate: '%{{text}}<extra></extra>',
                marker: {{
                    size: 4,
                    color: colors[idx % colors.length],
                    opacity: 0.7
                }},
                clusterId: parseInt(clusterId)
            }});
        }});
        
        // Plot layout
        const layout = {{
            title: 'UMAP Projection of Global Clusters',
            xaxis: {{ title: 'UMAP 1' }},
            yaxis: {{ title: 'UMAP 2' }},
            hovermode: 'closest',
            showlegend: false,
            height: 700
        }};
        
        // Create plot
        Plotly.newPlot('umap-plot', traces, layout);
        
        // Click handler
        document.getElementById('umap-plot').on('plotly_click', function(data) {{
            const clusterId = data.points[0].data.clusterId;
            updateClusterDetails(clusterId);
        }});
        
        function updateClusterDetails(clusterId) {{
            const stats = clusterStats.find(s => s.global_cluster_id === clusterId);
            const gallery = tileGalleries[clusterId] || {{}};
            
            if (!stats) return;
            
            let warning = '';
            if (stats.is_single_slide) {{
                warning = '<div class="warning">⚠️ Single-slide cluster - may indicate batch effect</div>';
            }} else if (stats.dominant_slide_pct > 0.8) {{
                warning = '<div class="warning">⚠️ Highly dominated by one slide (' + (stats.dominant_slide_pct * 100).toFixed(0) + '%)</div>';
            }}
            
            let galleryHtml = '';
            if (gallery.tiles && gallery.tiles.length > 0) {{
                galleryHtml = `
                    <h4>📸 Sample Tiles (${{gallery.n_tiles}} shown)</h4>
                    <div class="tile-gallery">
                        ${{gallery.tiles.map(tile => `
                            <img src="cluster_galleries/cluster_${{clusterId.toString().padStart(3, '0')}}/${{tile.filename}}" 
                                 alt="${{tile.slide_name}}" title="${{tile.slide_name}} - ${{tile.diagnostic}}">
                        `).join('')}}
                    </div>
                `;
            }}
            
            const detailsHtml = `
                <div class="cluster-title">🎯 Cluster ${{clusterId}}</div>
                
                ${{warning}}
                
                <div class="stat-row">
                    <span class="stat-label">Total Tiles:</span>
                    <span class="stat-value">${{stats.n_tiles.toLocaleString()}}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Unique Slides:</span>
                    <span class="stat-value">${{stats.n_slides}}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Dominant Slide:</span>
                    <span class="stat-value">${{stats.dominant_slide}}</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">Dominance:</span>
                    <span class="stat-value">${{(stats.dominant_slide_pct * 100).toFixed(1)}}%</span>
                </div>
                ${{stats.cancer_count > 0 || stats.no_cancer_count > 0 ? `
                <div class="stat-row">
                    <span class="stat-label">Cancer Tiles:</span>
                    <span class="stat-value">${{stats.cancer_count}} (${{(stats.cancer_pct * 100).toFixed(1)}}%)</span>
                </div>
                <div class="stat-row">
                    <span class="stat-label">No-Cancer Tiles:</span>
                    <span class="stat-value">${{stats.no_cancer_count}}</span>
                </div>
                ` : ''}}
                
                ${{galleryHtml}}
            `;
            
            document.getElementById('cluster-details').innerHTML = detailsHtml;
        }}
        
        // Initialize with first cluster
        if (Object.keys(clusters).length > 0) {{
            updateClusterDetails(parseInt(Object.keys(clusters)[0]));
        }}
    </script>
</body>
</html>
    '''
    
    return html_template

def create_simple_interactive_explorer(features, metadata_with_global, global_labels, 
                                     phase1_dir, output_dir, umap_coords=None):
    """
    Simple interactive exploration tool - just UMAP + basic stats + tile gallery
    """
    
    print(f"\n🎨 Creating Simple Interactive Cluster Explorer...")
    
    # Generate UMAP if not provided
    if umap_coords is None:
        print(f"   🔄 Computing UMAP coordinates...")
        if UMAP_AVAILABLE:
            reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
            umap_coords = reducer.fit_transform(features)
        else:
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features)//4))
            umap_coords = reducer.fit_transform(features)
    
    # Simple slide diversity analysis
    diversity_df = analyze_cluster_slide_diversity_simple(metadata_with_global)
    
    # Create tile galleries
    print(f"   📸 Creating tile galleries...")
    tile_galleries = create_simple_tile_galleries(metadata_with_global, phase1_dir, output_dir)
    
    # Generate basic cluster stats
    cluster_stats = generate_simple_cluster_stats(metadata_with_global, diversity_df)
    
    # Create interactive HTML
    html_content = generate_simple_interactive_html(
        umap_coords, global_labels, metadata_with_global, 
        cluster_stats, tile_galleries, output_dir
    )
    
    # Save interactive explorer
    explorer_file = Path(output_dir) / 'interactive_cluster_explorer.html'
    with open(explorer_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"   ✅ Interactive explorer saved: {explorer_file}")
    print(f"   🌐 Open in browser to explore clusters!")
    
    return explorer_file



def create_terminal_histograms(data_dict, title="Histograms", width=60):
    """Create ASCII histograms for terminal display"""
    print(f"\n📊 {title}")
    print("=" * min(width, 60))
    
    for name, values in data_dict.items():
        if len(values) == 0:
            continue
            
        print(f"\n{name}:")
        
        # Calculate histogram
        hist, bin_edges = np.histogram(values, bins=20)
        max_count = max(hist) if len(hist) > 0 else 1
        
        # Scale bars to terminal width
        bar_width = width - 20
        
        for i, (count, start, end) in enumerate(zip(hist, bin_edges[:-1], bin_edges[1:])):
            if max_count > 0:
                bar_len = int((count / max_count) * bar_width)
                bar = '█' * bar_len
                print(f"{start:6.1f}-{end:6.1f} |{bar:<{bar_width}} {count:4d}")

def create_terminal_cluster_table(metadata_with_global, title="Cluster Summary"):
    """Create formatted cluster statistics table for terminal"""
    print(f"\n📊 {title}")
    print("=" * 80)
    
    # Calculate cluster statistics
    cluster_stats = []
    for cluster_id in sorted(metadata_with_global['global_cluster_id'].unique()):
        cluster_data = metadata_with_global[metadata_with_global['global_cluster_id'] == cluster_id]
        
        stats = {
            'cluster': cluster_id,
            'tiles': len(cluster_data),
            'slides': cluster_data['slide_name'].nunique(),
            'pct': len(cluster_data) / len(metadata_with_global) * 100
        }
        
        # Add diagnostic info if available
        if 'diagnostic_category' in cluster_data.columns:
            diag_counts = cluster_data['diagnostic_category'].value_counts()
            stats['cancer'] = diag_counts.get('cancer', 0)
            stats['no_cancer'] = diag_counts.get('no_cancer', 0)
        
        cluster_stats.append(stats)
    
    # Print table header
    if 'cancer' in cluster_stats[0]:
        print(f"{'Cluster':>7} {'Tiles':>8} {'Slides':>6} {'%Total':>6} {'Cancer':>7} {'No-Ca':>6} {'Quality':>8}")
        print("-" * 80)
    else:
        print(f"{'Cluster':>7} {'Tiles':>8} {'Slides':>6} {'%Total':>6} {'Quality':>8}")
        print("-" * 50)
    
    # Print cluster rows
    for stats in cluster_stats:
        cluster_id = stats['cluster']
        tiles = stats['tiles']
        slides = stats['slides']
        pct = stats['pct']
        
        # Quality indicators
        quality = "Good"
        if slides == 1:
            quality = "Single-slide"
        elif slides < 3:
            quality = "Low-diversity"
        elif tiles < 100:
            quality = "Small"
        
        if 'cancer' in stats:
            cancer = stats['cancer']
            no_cancer = stats['no_cancer']
            print(f"{cluster_id:7d} {tiles:8,} {slides:6d} {pct:5.1f}% {cancer:7d} {no_cancer:6d} {quality:>8}")
        else:
            print(f"{cluster_id:7d} {tiles:8,} {slides:6d} {pct:5.1f}% {quality:>8}")

def create_visualizations(features, global_labels, metadata, output_dir, args=None):
    """Create comprehensive visualizations including terminal displays"""
    if not VISUALIZATION_AVAILABLE:
        print(f"\n⚠️  Visualization libraries not available - skipping file-based visualizations")
        print(f"📊 Creating terminal-based visualizations instead...")
    else:
        print(f"\n🎨 Creating Visualizations (File + Terminal)")
    
    # Add terminal visualization flag
    create_terminal_viz = True
    
    # Use all data for visualization (no sampling)
    print(f"   📊 Using all {len(features):,} points for visualization")
    viz_features = features
    viz_labels = global_labels
    viz_metadata = metadata
    
    # Extract diagnostic information
    diagnostic_categories = extract_diagnostic_from_metadata(viz_metadata)
    print(f"   📊 Diagnostic distribution:")
    diagnostic_counts = diagnostic_categories.value_counts()
    for diag, count in diagnostic_counts.items():
        percentage = (count / len(diagnostic_categories)) * 100
        print(f"      {diag}: {count:,} tiles ({percentage:.1f}%)")
    
    # Perform cluster-diagnostic statistical analysis
    test_results_df = perform_cluster_diagnostic_analysis(viz_metadata, viz_labels, diagnostic_categories)
    
    # Dimensionality reduction for visualization
    print(f"   🔄 Computing 2D projection...")
    
    # Try SnapATAC2 UMAP first if available
    if SNAPATAC2_AVAILABLE and len(viz_features) > 1000:
        try:
            print(f"   🚀 Using SnapATAC2 UMAP for 2D projection...")
            
            # Create temporary AnnData for SnapATAC2 UMAP
            viz_adata = sc.AnnData(X=viz_features.astype('float32'))
            for col in viz_metadata.columns:
                viz_adata.obs[col] = viz_metadata[col].values
            
            # Use SnapATAC2 UMAP
            snap.tl.umap(viz_adata)
            
            if 'X_umap' in viz_adata.obsm:
                embedding_2d = viz_adata.obsm['X_umap']
                method = "SnapATAC2_UMAP"
                print(f"   ✅ SnapATAC2 UMAP completed")
            else:
                raise Exception("X_umap not found in adata.obsm")
                
        except Exception as e:
            print(f"   ⚠️  SnapATAC2 UMAP failed: {e}, falling back to standard UMAP...")
            if UMAP_AVAILABLE:
                reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
                embedding_2d = reducer.fit_transform(viz_features)
                method = "UMAP"
            else:
                print(f"   Using t-SNE for 2D projection...")
                reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(viz_features)//4))
                embedding_2d = reducer.fit_transform(viz_features)
                method = "t-SNE"
    elif UMAP_AVAILABLE and len(viz_features) > 1000:
        print(f"   Using UMAP for 2D projection...")
        reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        embedding_2d = reducer.fit_transform(viz_features)
        method = "UMAP"
    else:
        print(f"   Using t-SNE for 2D projection...")
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(viz_features)//4))
        embedding_2d = reducer.fit_transform(viz_features)
        method = "t-SNE"
    
    # TERMINAL VISUALIZATIONS - Show immediately after dimensionality reduction
    if create_terminal_viz:
        print(f"\n" + "="*70)
        print(f"🖥️  TERMINAL VISUALIZATIONS")
        print(f"="*70)
        
        # 1. ASCII scatter plot of clusters
        # Sample points for terminal display (too many points make ASCII plot unreadable)
        max_points_terminal = 2000
        if len(embedding_2d) > max_points_terminal:
            print(f"   📊 Sampling {max_points_terminal:,} points for terminal display (from {len(embedding_2d):,} total)")
            sample_indices = np.random.choice(len(embedding_2d), max_points_terminal, replace=False)
            terminal_coords = embedding_2d[sample_indices]
            terminal_labels = viz_labels[sample_indices]
        else:
            terminal_coords = embedding_2d
            terminal_labels = viz_labels
        
        # Simple cluster distribution display
        print(f"\n📊 Global Clusters ({method} projection)")
        print("=" * 60)
        print(f"Visualizing {len(terminal_coords):,} sampled points (from {len(embedding_2d):,} total)")
        
        # Show cluster distribution
        unique_labels = np.unique(terminal_labels)
        print(f"📈 Cluster distribution:")
        for i, label in enumerate(sorted(unique_labels)[:15]):  # Limit to first 15 clusters
            count = np.sum(terminal_labels == label)
            percentage = count / len(terminal_labels) * 100
            bar_length = int(percentage / 2)  # Scale to reasonable bar length
            bar = '█' * bar_length
            print(f"  Cluster {label:2d}: {bar:<25} {count:5,} ({percentage:4.1f}%)")
        
        if len(unique_labels) > 15:
            remaining = len(unique_labels) - 15
            print(f"  ... and {remaining} more clusters")
        print()
        
        # 2. Cluster statistics table
        create_terminal_cluster_table(viz_metadata, title="Global Cluster Statistics")
        
        # 3. Diagnostic distribution histograms if available
        if len(diagnostic_categories.unique()) > 1:
            hist_data = {}
            
            # Cluster size distribution
            cluster_sizes = []
            for cluster_id in np.unique(viz_labels):
                cluster_size = np.sum(viz_labels == cluster_id)
                cluster_sizes.append(cluster_size)
            hist_data["Cluster Sizes"] = cluster_sizes
            
            # Slides per cluster
            slides_per_cluster = []
            for cluster_id in np.unique(viz_labels):
                cluster_mask = viz_metadata['global_cluster_id'] == cluster_id
                cluster_data = viz_metadata[cluster_mask]
                n_slides = cluster_data['slide_name'].nunique()
                slides_per_cluster.append(n_slides)
            hist_data["Slides per Cluster"] = slides_per_cluster
            
            create_terminal_histograms(hist_data, title="Cluster Distribution Statistics")
        
        # 4. Real-time quality metrics
        print(f"\n📊 CLUSTERING QUALITY METRICS")
        print("=" * 50)
        
        # Basic metrics
        n_clusters = len(np.unique(viz_labels))
        n_slides = viz_metadata['slide_name'].nunique()
        avg_cluster_size = len(viz_labels) / n_clusters
        
        print(f"   🎯 Total Clusters Found: {n_clusters}")
        print(f"   🗂️  Unique Slides: {n_slides}")
        print(f"   📊 Average Cluster Size: {avg_cluster_size:.1f} tiles")
        
        # Slide diversity analysis
        single_slide_clusters = 0
        well_mixed_clusters = 0
        
        for cluster_id in np.unique(viz_labels):
            cluster_mask = viz_metadata['global_cluster_id'] == cluster_id
            cluster_data = viz_metadata[cluster_mask]
            n_slides_in_cluster = cluster_data['slide_name'].nunique()
            
            if n_slides_in_cluster == 1:
                single_slide_clusters += 1
            elif n_slides_in_cluster >= 3:
                well_mixed_clusters += 1
        
        print(f"   ⚠️  Single-slide clusters: {single_slide_clusters}/{n_clusters} ({single_slide_clusters/n_clusters*100:.1f}%)")
        print(f"   ✅ Well-mixed clusters (≥3 slides): {well_mixed_clusters}/{n_clusters} ({well_mixed_clusters/n_clusters*100:.1f}%)")
        
        # Diagnostic distribution if available
        if 'diagnostic_category' in viz_metadata.columns:
            diag_dist = viz_metadata['diagnostic_category'].value_counts()
            print(f"\n   🔬 Diagnostic Distribution:")
            for diag, count in diag_dist.items():
                pct = count / len(viz_metadata) * 100
                print(f"      {diag}: {count:,} tiles ({pct:.1f}%)")
        
        print(f"\n" + "="*70)
    
    # Save 2D coordinates for reuse (NEW!)
    print(f"   💾 Saving 2D coordinates for reuse...")
    coordinates_df = pd.DataFrame({
        'umap_x': embedding_2d[:, 0],
        'umap_y': embedding_2d[:, 1]
    })
    
    # Save to output directory
    coords_file = Path(output_dir) / f'{method.lower()}_2d.csv'
    coordinates_df.to_csv(coords_file, index=False)
    print(f"   ✅ 2D coordinates saved to {coords_file}")
    
    # Save features for survival analysis (NEW!) - DISABLED for faster transfers
    # print(f"   💾 Saving features for reuse...")
    # features_file = Path(output_dir) / 'final_features.npz'
    # np.savez_compressed(features_file, features=viz_features)
    # print(f"   ✅ Features saved to {features_file}")
    
    # Create visualization plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Global clusters
    ax1 = axes[0, 0]
    scatter = ax1.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=viz_labels, cmap='tab20', s=1, alpha=0.7)
    ax1.set_title(f'Global Clusters ({method} projection)')
    ax1.set_xlabel(f'{method} 1')
    ax1.set_ylabel(f'{method} 2')
    plt.colorbar(scatter, ax=ax1, shrink=0.8)
    
    # Plot 2: Diagnostic Distribution (Cancer vs No Cancer)
    ax2 = axes[0, 1]
    
    # Plot each diagnostic category with explicit color mapping
    print(f"      🔍 Diagnostic categories found: {list(diagnostic_categories.unique())}")
    
    for diagnostic in diagnostic_categories.unique():
        if pd.notna(diagnostic):
            diagnostic_mask = diagnostic_categories == diagnostic
            if diagnostic_mask.any():
                # Explicit color mapping based on content
                diagnostic_lower = str(diagnostic).lower()
                if 'cancer' in diagnostic_lower and 'no' not in diagnostic_lower:
                    color = '#d62728'  # Rouge pour cancer
                    label = 'Cancer'
                elif 'no' in diagnostic_lower and 'cancer' in diagnostic_lower:
                    color = '#1f77b4'  # Bleu pour no cancer
                    label = 'No Cancer'
                else:
                    color = '#808080'  # Gris pour inconnu
                    label = str(diagnostic).replace('_', ' ').title()
                
                count = diagnostic_mask.sum()
                print(f"      🎨 Plotting {diagnostic} -> {label}: {count} points with color {color}")
                ax2.scatter(embedding_2d[diagnostic_mask, 0], embedding_2d[diagnostic_mask, 1], 
                           c=color, label=f'{label} ({count:,})', s=1, alpha=0.7)
    
    ax2.set_title(f'Diagnostic Distribution ({method} projection)')
    ax2.set_xlabel(f'{method} 1')
    ax2.set_ylabel(f'{method} 2')
    ax2.legend()
    
    # Plot 3: Volcano Plot (Statistical Significance vs Effect Size)
    ax3 = axes[1, 0]
    if test_results_df is not None and len(test_results_df) > 0:
        # Prepare volcano plot data
        valid_data = test_results_df[
            (test_results_df['odds_ratio'].notna()) & 
            (test_results_df['odds_ratio'] > 0) & 
            (test_results_df['odds_ratio'] != np.inf)
        ].copy()
        
        if len(valid_data) > 0:
            # Calculate coordinates
            x_values = np.log2(valid_data['odds_ratio'])
            y_values = -np.log10(valid_data['p_fisher'].clip(lower=1e-300))  # Avoid log(0)
            
            # Color points by significance and enrichment
            colors = []
            for _, row in valid_data.iterrows():
                if row['significant_fisher']:
                    if row['enriched_in'] == 'cancer':
                        colors.append('#d62728')  # Rouge pour cancer enriched significatif
                    else:
                        colors.append('#1f77b4')  # Bleu pour no cancer enriched significatif
                else:
                    colors.append('#808080')  # Gris pour non significatif
            
            # Create scatter plot
            scatter = ax3.scatter(x_values, y_values, c=colors, s=50, alpha=0.7, 
                                edgecolors='black', linewidth=0.5)
            
            # Add significance threshold line
            ax3.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, 
                       linewidth=2, label='p = 0.05')
            
            # Add effect size threshold lines (optional)
            ax3.axvline(x=1, color='gray', linestyle=':', alpha=0.5, label='2-fold change')
            ax3.axvline(x=-1, color='gray', linestyle=':', alpha=0.5)
            ax3.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            
            # Annotate most significant clusters
            top_significant = valid_data.nsmallest(8, 'p_fisher')  # Top 8 most significant
            for _, row in top_significant.iterrows():
                cluster_id = row['global_cluster_id']
                x = np.log2(row['odds_ratio'])
                y = -np.log10(row['p_fisher'])
                
                # Add cluster label with background for readability
                ax3.annotate(f'C{cluster_id}', (x, y), xytext=(5, 5), 
                           textcoords='offset points', fontsize=8, fontweight='bold',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
            
            # Labels and title
            ax3.set_xlabel('log2(Odds Ratio)\n← No Cancer enriched | Cancer enriched →')
            ax3.set_ylabel('-log10(p-value)')
            ax3.set_title('Volcano Plot: Cluster-Diagnostic Associations')
            ax3.grid(True, alpha=0.3)
            ax3.legend(loc='upper right', fontsize=8)
            
            # Add summary text
            n_cancer_sig = len(valid_data[(valid_data['significant_fisher']) & (valid_data['enriched_in'] == 'cancer')])
            n_no_cancer_sig = len(valid_data[(valid_data['significant_fisher']) & (valid_data['enriched_in'] == 'no_cancer')])
            
            summary_text = f'Significant clusters:\n🔴 Cancer: {n_cancer_sig}\n🔵 No Cancer: {n_no_cancer_sig}'
            ax3.text(0.02, 0.98, summary_text, transform=ax3.transAxes, 
                    verticalalignment='top', fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))
            
        else:
            ax3.text(0.5, 0.5, 'No valid odds ratios\nfor volcano plot\n(insufficient data variation)', 
                    ha='center', va='center', transform=ax3.transAxes, fontsize=12)
            ax3.set_title('Volcano Plot: Cluster-Diagnostic Associations')
    else:
        ax3.text(0.5, 0.5, 'Statistical analysis\nnot available\n(insufficient data)', 
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Volcano Plot: Cluster-Diagnostic Associations')
    
    # Plot 4: UMAP with Association Strength Heatmap
    ax4 = axes[1, 1]
    if test_results_df is not None and len(test_results_df) > 0:
        # Create cluster to association strength mapping
        cluster_to_strength = {}
        cluster_to_enrichment = {}
        
        for _, row in test_results_df.iterrows():
            cluster_id = int(row['global_cluster_id'])  # Convert to Python int
            # Use association strength (absolute log odds ratio) for heatmap intensity
            strength = row['association_strength'] if row['significant_fisher'] else 0
            cluster_to_strength[cluster_id] = strength
            cluster_to_enrichment[cluster_id] = row['enriched_in']
        
        # Map association strengths to visualization points
        point_strengths = []
        point_enrichments = []
        
        for cluster_id in viz_labels:
            strength = cluster_to_strength.get(cluster_id, 0)
            enrichment = cluster_to_enrichment.get(cluster_id, 'none')
            point_strengths.append(strength)
            point_enrichments.append(enrichment)
        
        point_strengths = np.array(point_strengths)
        
        # Create color map based on enrichment and strength
        colors = []
        for strength, enrichment in zip(point_strengths, point_enrichments):
            if strength > 0:  # Significant association
                if enrichment == 'cancer':
                    # Red intensity based on strength
                    intensity = min(strength / 2.0, 1.0)  # Normalize to [0,1]
                    colors.append((1.0, 1.0-intensity, 1.0-intensity))  # Red gradient
                elif enrichment == 'no_cancer':
                    # Blue intensity based on strength
                    intensity = min(strength / 2.0, 1.0)
                    colors.append((1.0-intensity, 1.0-intensity, 1.0))  # Blue gradient
                else:
                    colors.append((0.5, 0.5, 0.5))  # Gray for mixed
            else:
                colors.append((0.9, 0.9, 0.9))  # Light gray for non-significant
        
        # Scatter plot with association strength coloring
        scatter = ax4.scatter(embedding_2d[:, 0], embedding_2d[:, 1], 
                             c=colors, s=1, alpha=0.7)
        
        ax4.set_title(f'UMAP: Association Strength Heatmap\n(Red=Cancer enriched, Blue=No-Cancer enriched)')
        ax4.set_xlabel(f'{method} 1')
        ax4.set_ylabel(f'{method} 2')
        
        # Add custom legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.7, label='Cancer enriched'),
            Patch(facecolor='blue', alpha=0.7, label='No Cancer enriched'),
            Patch(facecolor='lightgray', alpha=0.7, label='Not significant')
        ]
        ax4.legend(handles=legend_elements, loc='upper right', fontsize=8)
        
    else:
        # Fallback: show regular cluster coloring
        scatter = ax4.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=viz_labels, cmap='tab20', s=1, alpha=0.7)
        ax4.set_title(f'Global Clusters ({method} projection)')
        ax4.set_xlabel(f'{method} 1')
        ax4.set_ylabel(f'{method} 2')
        plt.colorbar(scatter, ax=ax4, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'global_clustering_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create dedicated diagnostic visualization (as requested)
    plt.figure(figsize=(12, 10))
    
    # Define colors: Red for cancer, Blue for no cancer
    diagnostic_colors = {
        'cancer': '#d62728',      # Rouge
        'no_cancer': '#1f77b4',   # Bleu
        'unknown': '#808080'      # Gris pour inconnu
    }
    
    # Plot each diagnostic category with larger points for better visibility
    print(f"      🔍 Creating dedicated plot - Diagnostic categories: {list(diagnostic_categories.unique())}")
    for diagnostic in diagnostic_categories.unique():
        if pd.notna(diagnostic):
            diagnostic_mask = diagnostic_categories == diagnostic
            if diagnostic_mask.any():
                # Make color matching more robust
                diagnostic_lower = str(diagnostic).lower()
                if 'cancer' in diagnostic_lower and 'no' not in diagnostic_lower:
                    color = '#d62728'  # Rouge pour cancer
                    label = 'Cancer'
                elif 'no' in diagnostic_lower and 'cancer' in diagnostic_lower:
                    color = '#1f77b4'  # Bleu pour no cancer
                    label = 'No Cancer' 
                else:
                    color = '#808080'  # Gris pour inconnu
                    label = str(diagnostic).replace('_', ' ').title()
                
                count = diagnostic_mask.sum()
                print(f"      🎨 Plotting {diagnostic} -> {label}: {count} points with color {color}")
                plt.scatter(embedding_2d[diagnostic_mask, 0], embedding_2d[diagnostic_mask, 1], 
                           c=color, label=f'{label} ({count:,} tiles)', s=2, alpha=0.7)
    
    plt.title(f'Global Clusters: Diagnostic Distribution\n({method} projection)', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel(f'{method} 1', fontsize=12)
    plt.ylabel(f'{method} 2', fontsize=12)
    plt.legend(fontsize=12, markerscale=3)  # Larger markers in legend
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'global_clustering_diagnostic_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Summary statistics plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Slides per global cluster
    ax1 = axes[0]
    slides_per_cluster = viz_metadata.groupby('global_cluster_id')['slide_name'].nunique()
    ax1.hist(slides_per_cluster.values, bins=20, alpha=0.7, color='green')
    ax1.set_xlabel('Number of Slides per Global Cluster')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Slide Diversity in Global Clusters')
    ax1.grid(True, alpha=0.3)
    
    # Phase 1 clusters per global cluster
    ax2 = axes[1]
    if 'phase1_cluster_id' in viz_metadata.columns:
        phase1_per_global = viz_metadata.groupby('global_cluster_id')['phase1_cluster_id'].nunique()
        ax2.hist(phase1_per_global.values, bins=20, alpha=0.7, color='orange')
        ax2.set_xlabel('Number of Phase 1 Clusters per Global Cluster')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Phase 1 Cluster Consolidation')
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'clustering_statistics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save statistical results if available
    if test_results_df is not None:
        test_results_df.to_csv(Path(output_dir) / 'cluster_diagnostic_associations.csv', index=False)
        print(f"   📊 Statistical results saved to cluster_diagnostic_associations.csv")
    
    print(f"   ✅ Visualizations saved")
    print(f"   📁 Files: global_clustering_visualization.png, global_clustering_diagnostic_visualization.png, clustering_statistics.png")
    
    # Add simple interactive explorer
    try:
        # Use existing UMAP coordinates if available
        umap_coords = embedding_2d  # from existing visualization code above
        
        # Create simple interactive explorer
        explorer_file = create_simple_interactive_explorer(
            features=viz_features,
            metadata_with_global=viz_metadata, 
            global_labels=viz_labels,
            phase1_dir=getattr(args, 'phase1_dir', './phase1_results') if args else './phase1_results',
            output_dir=output_dir,
            umap_coords=umap_coords
        )
        
        print(f"   🌐 Simple interactive explorer ready: {explorer_file.name}")
        
    except Exception as e:
        print(f"   ⚠️  Interactive explorer creation failed: {e}")
        print(f"   📄 Static visualizations still available")

def save_global_results(features, metadata, global_labels, knn_info, clustering_metrics, 
                       mapping_df, map_structure, args, total_time, output_dir):
    """Save comprehensive global clustering results"""
    print(f"\n💾 Saving Global Results")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Main results CSV
    print(f"   📊 Saving main results CSV...")
    results_df = metadata.copy()
    results_df['global_cluster_id'] = global_labels
    results_df['global_tile_id'] = range(len(results_df))
    results_df.to_csv(output_path / 'final_clusters.csv', index=False)
    
    # Cluster mapping
    print(f"   🗺️  Saving cluster mapping...")
    mapping_df.to_csv(output_path / 'cluster_mapping.csv', index=False)
    
    # Global cluster centers
    print(f"   📊 Saving cluster centers...")
    cluster_centers = []
    for cluster_id in np.unique(global_labels):
        cluster_mask = global_labels == cluster_id
        cluster_features = features[cluster_mask]
        center = np.mean(cluster_features, axis=0)
        
        cluster_centers.append({
            'global_cluster_id': int(cluster_id),  # Convert to Python int
            'cluster_size': int(np.sum(cluster_mask)),  # Convert to Python int
            'centroid': [float(x) for x in center]  # Convert each value to Python float
        })
    
    centers_df = pd.DataFrame([{
        'global_cluster_id': c['global_cluster_id'],
        'cluster_size': c['cluster_size']
    } for c in cluster_centers])
    centers_df.to_csv(output_path / 'global_cluster_centers.csv', index=False)
    
    # Save detailed centroids (all values are now Python native types)
    centroids_data = {c['global_cluster_id']: c['centroid'] for c in cluster_centers}
    with open(output_path / 'cluster_centroids_detailed.json', 'w') as f:
        json.dump(convert_numpy_types_for_json(centroids_data), f)
    
    # Comprehensive metadata
    print(f"   📋 Saving metadata...")
    global_metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_processing_time': total_time,
        'parameters': {
            'k_neighbors': args.k_neighbors,
            'leiden_resolution': args.leiden_resolution,
            'gpu_mode': args.gpu_mode,
            'phase1_dir': args.phase1_dir
        },
        'data_summary': {
            'total_tiles_processed': len(features),
            'feature_dimensions': features.shape[1],
            'unique_slides': metadata['slide_name'].nunique(),
            'phase1_clusters_total': metadata['phase1_cluster_id'].nunique(),
            'global_clusters_found': len(np.unique(global_labels))
        },
        'knn_graph_info': knn_info,
        'clustering_metrics': clustering_metrics,
        'performance': {
            'granularity_improvement': f"{len(np.unique(global_labels))}x more granular than K=40",
            'consolidation_ratio': metadata['phase1_cluster_id'].nunique() / len(np.unique(global_labels))
        },
        'map_structure': map_structure
    }
    
    with open(output_path / 'metadata.json', 'w') as f:
        json.dump(convert_numpy_types_for_json(global_metadata), f, indent=2)
    
    print(f"   ✅ Global results saved successfully!")
    print(f"   📁 Main files:")
    print(f"      • final_clusters.csv - Complete results with global cluster assignments")
    print(f"      • cluster_mapping.csv - Local → global cluster mapping")
    print(f"      • global_cluster_centers.csv - Cluster centroids and sizes")
    print(f"      • [final_features.npz - DISABLED for faster transfers]")
    print(f"      • umap_2d.csv / tsne_2d.csv - 2D coordinates for interactive interfaces")
    print(f"      • metadata.json - Comprehensive analysis metadata")
    print(f"      • map_structure.json - David Knapp integration structure")

def main():
    parser = argparse.ArgumentParser(description="Phase 2: Global Crude + High Resolution Clustering with SnapATAC2 + iLISI")
    parser.add_argument('--phase1-dir', required=True, help='Phase 1 results directory')
    parser.add_argument('--k-neighbors', type=int, default=40, help='Number of KNN neighbors for global clustering (default: 40)')
    
    # SnapATAC2 dimensionality reduction parameters
    parser.add_argument('--n-components', type=int, default=50, 
                       help='Number of components for SnapATAC2 dimensionality reduction (default: 50)')
    
    # iLISI optimization parameters
    parser.add_argument('--ilisi-k-neighbors', type=int, default=90,
                       help='Number of neighbors for iLISI computation (default: 90, higher = more robust)')
    parser.add_argument('--batch-key', type=str, default='slide_name',
                       help='Column name for batch information in iLISI (default: slide_name)')
    
    # Clustering parameters
    parser.add_argument('--crude-resolutions', type=str, default='0.1,0.2,0.3', 
                       help='Comma-separated crude clustering resolutions to test (default: 0.1,0.2,0.3)')
    parser.add_argument('--skip-lisi-optimization', action='store_true',
                       help='Skip iLISI optimization - use first crude resolution directly (much faster)')
    
    # Output and validation parameters
    parser.add_argument('--output-dir', default='global_clustering_results', help='Output directory')
    parser.add_argument('--seed-cluster-validation', action='store_true', help='Enable seedCluster validation for reproducibility')
    parser.add_argument('--seed-cluster-methods', type=str, default='euclidean,pearson,spearman',
                       help='Comma-separated methods for seedCluster validation (default: euclidean,pearson,spearman)')
    parser.add_argument('--validation-test-fraction', type=float, default=0.2,
                       help='Fraction of data to use for validation testing (default: 0.2, lower = easier validation)')
    parser.add_argument('--validation-pca-components', type=int, default=50,
                       help='Number of PCA components for validation (default: 50, higher may improve accuracy)')
    parser.add_argument('--gpu-mode', action='store_true', help='Enable GPU acceleration (auto-detect)')
    parser.add_argument('--skip-visualizations', action='store_true', help='Skip visualization generation')
    
    # Legacy parameters for backward compatibility
    parser.add_argument('--leiden-resolution', type=float, default=1.0, help='Legacy parameter - ignored in crude mode')
    parser.add_argument('--create-map-structure', action='store_true', help='Legacy parameter - always enabled now')
    
    args = parser.parse_args()
    
    # Parse crude resolutions
    try:
        args.crude_resolutions = [float(x.strip()) for x in args.crude_resolutions.split(',')]
    except ValueError:
        print("Error: --crude-resolutions must be comma-separated floats (e.g., 0.1,0.2,0.3)")
        sys.exit(1)
    
    # Parse seedCluster methods
    try:
        args.seed_cluster_methods = [x.strip() for x in args.seed_cluster_methods.split(',')]
    except ValueError:
        print("Error: --seed-cluster-methods must be comma-separated strings")
        sys.exit(1)
    
    print("="*70)
    print("PHASE 2: GLOBAL CRUDE CLUSTERING WITH SNAPATAC2 + iLISI")
    print("="*70)
    print(f"Phase 1 directory: {args.phase1_dir}")
    print(f"K neighbors (clustering): {args.k_neighbors}")
    print(f"SnapATAC2 components: {args.n_components}")
    print(f"iLISI K neighbors: {args.ilisi_k_neighbors}")
    print(f"Batch key: {args.batch_key}")
    print(f"Crude resolutions: {args.crude_resolutions}")
    print(f"Skip iLISI optimization: {args.skip_lisi_optimization}")
    print(f"Output directory: {args.output_dir}")
    print(f"seedCluster validation: {args.seed_cluster_validation}")
    if args.seed_cluster_validation:
        print(f"seedCluster methods: {args.seed_cluster_methods}")
    print(f"GPU mode: {args.gpu_mode}")
    print("="*70)
    
    total_start_time = time.time()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load Phase 1 results
    features, metadata, slide_cluster_mapping, phase1_metadata = load_phase1_results(args.phase1_dir)
    
    # Step 2: Create global scanpy object with SnapATAC2 dimensionality reduction
    adata = create_global_scanpy_object_with_reduction(
        features, metadata, args.k_neighbors, n_components=args.n_components, use_gpu=args.gpu_mode
    )
    
    # Step 3: Global crude clustering with iLISI optimization (batch effect aware)
    if args.skip_lisi_optimization:
        print(f"\nStep 3: Global Crude Clustering (No iLISI - Using Fixed Resolution)")
        fixed_resolution = args.crude_resolutions[0]  # Use first resolution
        print(f"   Using fixed resolution: {fixed_resolution}")
        
        # Perform single clustering without optimization
        final_labels, clustering_metrics = perform_global_leiden_clustering(
            adata, resolution=fixed_resolution, use_gpu=args.gpu_mode
        )
        
        # Generate UMAP for the fixed resolution
        adata.obs['global_leiden'] = final_labels.astype(str)
        umap_plot_path = generate_umap_visualization_for_resolution(
            adata, fixed_resolution, output_dir, method_name="fixed_resolution", use_gpu=args.gpu_mode
        )
        
        optimal_crude_resolution = fixed_resolution
        crude_optimization = [{
            'resolution': fixed_resolution,
            'n_clusters': clustering_metrics['n_clusters'],
            'ilisi_score': None,
            'clustering_metrics': clustering_metrics,
            'ilisi_skipped': True
        }]
        
        print(f"   ✅ Fixed resolution clustering completed: {clustering_metrics['n_clusters']} clusters")
    else:
        print(f"\nStep 3: Global Crude Clustering with iLISI Optimization (Batch Effect Aware)")
        optimal_crude_resolution, final_labels, crude_optimization = perform_global_crude_clustering_optimization_ilisi(
            adata, args.crude_resolutions, k_neighbors=args.ilisi_k_neighbors, 
            batch_key=args.batch_key, use_gpu=args.gpu_mode, output_dir=output_dir
        )
    
    # Final clustering results are now just the crude clustering results
    print(f"\n✅ CRUDE CLUSTERING COMPLETED!")
    unique_final_clusters = np.unique(final_labels)
    print(f"   Final clusters: {len(unique_final_clusters)}")
    
    # Show cluster distribution
    unique_clusters, counts = np.unique(final_labels, return_counts=True)
    print(f"   📈 Final cluster distribution:")
    for cluster_id, count in zip(unique_clusters, counts):
        percentage = (count / len(final_labels)) * 100
        print(f"      Cluster {cluster_id:3d}: {count:5,} tiles ({percentage:5.1f}%)")
    
    # Step 4: seedCluster validation (if requested)
    validation_results = None
    if args.seed_cluster_validation:
        print(f"\nStep 4: seedCluster Validation")
        validation_results = {}
        
        for method in args.seed_cluster_methods:
            print(f"   Testing method: {method}")
            accuracy, confusion_metrics = validate_clustering_reproducibility(
                features, final_labels, method=method, use_pca=True, 
                n_components=args.validation_pca_components, test_fraction=args.validation_test_fraction, use_gpu=args.gpu_mode
            )
            
            if accuracy is not None:
                print(f"      Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
                validation_results[method] = {
                    'accuracy': accuracy,
                    'confusion_metrics': confusion_metrics
                }
            else:
                print(f"      Validation failed for method {method}")
        
        # Report best method
        if validation_results:
            best_method = max(validation_results.keys(), key=lambda k: validation_results[k]['accuracy'])
            best_accuracy = validation_results[best_method]['accuracy']
            print(f"   Best method: {best_method} (accuracy: {best_accuracy:.3f})")
            
            if best_accuracy > 0.9:
                print(f"   Clustering is highly reproducible (>90%)")
            elif best_accuracy > 0.8:
                print(f"   Clustering is adequately reproducible (>80%)")
            else:
                print(f"   Warning: Low clustering reproducibility (<80%)")
    
    # Combine clustering metrics
    unique_final_clusters = np.unique(final_labels)
    clustering_metrics = {
        'crude_clustering': {
            'optimal_resolution': optimal_crude_resolution,
            'n_final_clusters': len(unique_final_clusters),
            'optimization_results': crude_optimization
        },
        'validation_results': validation_results,
        'clustering_method': 'global_crude_only'
    }
    
    # Create knn_info for compatibility
    knn_info = {
        'build_time': 0,  # Integrated in scanpy object creation
        'method': 'GPU' if args.gpu_mode and GPU_LEIDEN_AVAILABLE else 'CPU',
        'k_neighbors': args.k_neighbors,
        'n_tiles': len(features)
    }
    
    # Step 5: Create cluster mapping
    mapping_df, metadata_with_global = create_cluster_mapping(metadata, final_labels, slide_cluster_mapping)
    
    # Step 6: Create map structure (always enabled)
    map_structure = create_map_structure(features, knn_info, final_labels, metadata_with_global, output_dir)
    
    # Step 7: Create visualizations
    if not args.skip_visualizations:
        create_visualizations(features, final_labels, metadata_with_global, output_dir, args)
    
    # Step 8: Save results
    total_time = time.time() - total_start_time
    save_global_results(
        features, metadata_with_global, final_labels, knn_info, clustering_metrics,
        mapping_df, map_structure, args, total_time, output_dir
    )
    
    print("\n" + "="*70)
    print("PHASE 2 COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"Total tiles processed: {len(features):,}")
    print(f"Final clusters found: {len(np.unique(final_labels)):,}")
    print(f"Optimal resolution: {optimal_crude_resolution}")
    if validation_results:
        best_method = max(validation_results.keys(), key=lambda k: validation_results[k]['accuracy'])
        best_accuracy = validation_results[best_method]['accuracy']
        print(f"Best reproducibility: {best_accuracy:.1%} ({best_method})")
        if best_accuracy > 0.8:
            print(f"✅ Good validation score achieved!")
        elif best_accuracy > 0.6:
            print(f"⚠️  Moderate validation score - consider adjusting parameters")
        else:
            print(f"❌ Low validation score - try different resolutions")
    print(f"Total processing time: {total_time/60:.1f} minutes")
    print(f"Results saved to: {args.output_dir}")
    
    # Display diagnostic statistics if available
    if 'diagnostic' in metadata_with_global.columns:
        print(f"\nDIAGNOSTIC STATISTICS:")
        diagnostic_counts = metadata_with_global['diagnostic'].value_counts()
        for diagnostic, count in diagnostic_counts.items():
            if 'diagnostic_category' in metadata_with_global.columns:
                category = metadata_with_global[metadata_with_global['diagnostic'] == diagnostic]['diagnostic_category'].iloc[0]
                slides = metadata_with_global[metadata_with_global['diagnostic'] == diagnostic]['slide_name'].nunique()
                print(f"   {diagnostic} ({category}): {count:,} tiles from {slides} slides")
            else:
                print(f"   {diagnostic}: {count:,} tiles")
        
        # Global cluster distribution per diagnostic
        print(f"\nGLOBAL CLUSTERS PER DIAGNOSTIC:")
        for diagnostic in diagnostic_counts.index:
            diag_mask = metadata_with_global['diagnostic'] == diagnostic
            diag_clusters = len(np.unique(metadata_with_global[diag_mask]['global_cluster_id']))
            print(f"   {diagnostic}: {diag_clusters} unique global clusters")
    
    print("="*70)
    print("\nGLOBAL CRUDE CLUSTERING PIPELINE COMPLETED!")
    print("Ready for biological analysis and downstream applications.")

if __name__ == "__main__":
    main() 