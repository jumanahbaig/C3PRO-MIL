#!/usr/bin/env python3
"""
Single GPU UMAP+KMeans Clustering for Large-Scale Datasets
Optimized for datasets with millions of tiles using memory-efficient chunked processing

Usage Examples:
    # Basic clustering with default parameters
    python 05_UMAPKmeans_LL.py --npz-file features.npz --k 40
    
    # Custom UMAP parameters with larger sample
    python 05_UMAPKmeans_LL.py --npz-file features.npz --k 200 \
        --umap-sample-size 500000 --umap-neighbors 30 --umap-min-dist 0.05 --umap-dimensions 2
    
    # High-memory processing with larger chunks and custom dimensions
    python 05_UMAPKmeans_LL.py --npz-file features.npz --k 100 \
        --chunk-size-gb 15 --umap-sample-size 1000000 --umap-dimensions 5
    
    # Use cached data for faster subsequent runs
    python 05_UMAPKmeans_LL.py --use-cache --k 50

Input Format:
    NPZ file must contain:
    - 'features': numpy array (N_cells, N_features) 
    - 'sample_info': structured array or dict with metadata
    
    Example data structure:
    features.shape = (24000000, 1536)  # 24M tiles, 1536 features
    sample_info columns: ['tile_filename', 'slide_name', ...]

Output Files:
    - clustering_results.csv: Complete results with UMAP coords and cluster labels
    - umap_embedding.csv: UMAP coordinates only
    - cluster_centers.csv: Cluster centroids in UMAP space
    - clustering_metadata.json: Processing parameters and metrics

Requirements:
    - NVIDIA GPU with cuML support (A100/H100 recommended)
    - cuML, CuPy for GPU acceleration
    - Fallback to CPU UMAP if GPU fails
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
from sklearn.metrics import silhouette_score
import warnings
import psutil
import os
import gc
warnings.filterwarnings("ignore")

# GPU imports with CPU fallback
try:
    from cuml.manifold import UMAP as cuUMAP
    from cuml.cluster import KMeans as cuKMeans
    import cupy as cp
    GPU_AVAILABLE = True
    print("GPU cuML libraries loaded successfully")
except ImportError as e:
    print(f"GPU libraries not available: {e}")
    print("Install with: conda install -c rapidsai cuml")
    GPU_AVAILABLE = False

# CPU UMAP fallback
try:
    from umap import UMAP as CPU_UMAP
    CPU_UMAP_AVAILABLE = True
    print("CPU UMAP available as fallback")
except ImportError:
    CPU_UMAP_AVAILABLE = False
    print("CPU UMAP not available - install with: pip install umap-learn")

def detect_gpu_setup():
    """Detect available GPU configuration"""
    print("Detecting GPU configuration...")
    
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            gpu_info = result.stdout.strip().split('\n')
            print(f"Found {len(gpu_info)} GPU(s):")
            
            for i, info in enumerate(gpu_info):
                print(f"  GPU {i}: {info}")
                if "A100" in info or "H100" in info:
                    memory_gb = int(info.split(', ')[2].split(' ')[0]) // 1024
                    print(f"    High-memory GPU detected: {memory_gb}GB - larger chunks supported")
                
            return len(gpu_info), gpu_info
        else:
            raise Exception("nvidia-smi failed")
    except Exception as e:
        print(f"GPU detection failed: {e}")
        return 1, ["Unknown GPU"]

def save_data_cache(features, sample_info, chunk_size_rows, cache_file="data_cache.pkl"):
    """Save loaded data to cache for faster subsequent runs"""
    print(f"Saving data cache to {cache_file}...")
    start_time = time.time()
    
    cache_data = {
        'features': features,
        'sample_info': sample_info,
        'chunk_size_rows': chunk_size_rows,
        'timestamp': time.time(),
        'shape': features.shape,
        'size_gb': features.nbytes / 1e9
    }
    
    with open(cache_file, 'wb') as f:
        pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    cache_time = time.time() - start_time
    print(f"Data cache saved in {cache_time:.1f}s")
    print(f"Cache file size: {Path(cache_file).stat().st_size / 1e9:.1f} GB")
    
def load_data_cache(cache_file="data_cache.pkl"):
    """Load data from cache (much faster than reloading NPZ)"""
    if not Path(cache_file).exists():
        print(f"Cache file not found: {cache_file}")
        return None
    
    print(f"Loading data from cache: {cache_file}")
    start_time = time.time()
    
    with open(cache_file, 'rb') as f:
        cache_data = pickle.load(f)
    
    load_time = time.time() - start_time
    
    print(f"Data loaded from cache in {load_time:.1f}s")
    print(f"  Shape: {cache_data['shape']}")
    print(f"  Total cells: {cache_data['shape'][0]:,}")
    print(f"  Features: {cache_data['shape'][1]}")
    print(f"  Data size: {cache_data['size_gb']:.1f} GB")
    print(f"  Cache created: {time.ctime(cache_data['timestamp'])}")
    
    return cache_data['features'], cache_data['sample_info'], cache_data['chunk_size_rows']

def load_npz_data_chunked(npz_path, chunk_size_gb=20):
    """Load features from .npz file with memory-efficient chunking"""
    print(f"Loading data from {npz_path}")
    
    if not Path(npz_path).exists():
        print(f"File not found: {npz_path}")
        sys.exit(1)
    
    start_time = time.time()
    
    # Load .npz file
    data = np.load(npz_path, allow_pickle=True)
    
    # Extract features and sample info
    features = data['features']
    sample_info_raw = data['sample_info']
    
    # Convert sample_info back to DataFrame
    if isinstance(sample_info_raw, np.ndarray):
        sample_info = pd.DataFrame(sample_info_raw.item() if sample_info_raw.ndim == 0 else sample_info_raw.tolist())
    else:
        sample_info = pd.DataFrame(sample_info_raw)
    
    load_time = time.time() - start_time
    
    print(f"Data loaded successfully in {load_time:.1f}s")
    print(f"  Shape: {features.shape}")
    print(f"  Total cells: {len(features):,}")
    print(f"  Features: {features.shape[1]}")
    print(f"  Data size: {features.nbytes / 1e9:.1f} GB")
    print(f"  Data type: {features.dtype}")
    
    if 'slide_name' in sample_info.columns:
        print(f"  Unique slides: {sample_info['slide_name'].nunique()}")
    
    # Calculate optimal chunk size for processing
    bytes_per_element = features.dtype.itemsize
    chunk_size_bytes = chunk_size_gb * 1e9
    chunk_size_rows = int(chunk_size_bytes / (features.shape[1] * bytes_per_element))
    
    print(f"  Calculated chunk size: {chunk_size_rows:,} rows per chunk")
    
    return features, sample_info, chunk_size_rows

# Remove all multi-GPU functions - not needed for single GPU version

def get_gpu_memory_info():
    """Get current GPU memory usage"""
    try:
        import cupy as cp
        mempool = cp.get_default_memory_pool()
        used_bytes = mempool.used_bytes()
        total_bytes = mempool.total_bytes()
        free_bytes = cp.cuda.runtime.memGetInfo()[0]
        return used_bytes, total_bytes, free_bytes
    except:
        return 0, 0, 0

def aggressive_gpu_cleanup():
    """Aggressive GPU memory cleanup"""
    try:
        import cupy as cp
        import gc
        
        # Force Python garbage collection
        gc.collect()
        
        # Clear all CuPy arrays
        cp.get_default_memory_pool().free_all_blocks()
        
        # Force CUDA context synchronization
        cp.cuda.runtime.deviceSynchronize()
        
        # Additional cleanup
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
    except Exception as e:
        print(f"   ⚠️  Cleanup warning: {e}")

def perform_single_gpu_clustering(features, sample_info, k=40, chunk_size_gb=5, 
                                 umap_sample_size=50000, umap_neighbors=15, umap_min_dist=0.1, 
                                 umap_dimensions=3, kmeans_n_init=10):
    """Single GPU UMAP+KMeans clustering with chunked processing for large datasets"""
    print(f"\nSingle GPU UMAP+KMeans Clustering")
    print(f"Processing dataset: {len(features):,} cells")
    print(f"UMAP sample size: {umap_sample_size:,} cells")
    print(f"UMAP parameters: neighbors={umap_neighbors}, min_dist={umap_min_dist}, dimensions={umap_dimensions}")
    print(f"KMeans parameters: k={k}, n_init={kmeans_n_init}")
    
    # Calculate optimal chunk size
    bytes_per_sample = features.shape[1] * 4  # float32 = 4 bytes
    target_chunk_gb = chunk_size_gb
    chunk_size = int((target_chunk_gb * 1e9) / bytes_per_sample)
    chunk_size = min(chunk_size, len(features))  # Don't exceed dataset size
    
    print(f"Chunk size: {chunk_size:,} cells per chunk (~{target_chunk_gb}GB)")
    print(f"Number of chunks: {np.ceil(len(features) / chunk_size):.0f}")
    
    # Initial GPU memory check
    used, total, free = get_gpu_memory_info()
    print(f"Initial GPU memory: {used/1e9:.1f}GB used, {free/1e9:.1f}GB free")
    
    # UMAP fitting phase
    print("Running UMAP fitting and transform...")
    start_time = time.time()
    
    # Fit UMAP on representative sample
    actual_sample_size = min(umap_sample_size, len(features))
    sample_indices = np.random.choice(len(features), actual_sample_size, replace=False)
    sample_features = features[sample_indices]
    
    print(f"Fitting UMAP on {actual_sample_size:,} representative cells...")
    
    # Aggressive cleanup before fitting
    aggressive_gpu_cleanup()
    
    # Try GPU UMAP first, fallback to CPU if it fails
    try:
        if GPU_AVAILABLE:
            umap_reducer = cuUMAP(
                n_neighbors=umap_neighbors,
                min_dist=umap_min_dist,
                n_components=umap_dimensions,
                random_state=42
            )
            
            sample_gpu = cp.asarray(sample_features.astype('float32'))
            umap_reducer.fit(sample_gpu)
            del sample_gpu
            aggressive_gpu_cleanup()
            
            use_gpu_umap = True
            print(f"GPU UMAP fitted successfully")
        else:
            raise Exception("GPU not available")
        
    except Exception as e:
        print(f"GPU UMAP failed: {e}")
        print(f"Falling back to CPU UMAP...")
        
        # CPU UMAP fallback
        if not CPU_UMAP_AVAILABLE:
            raise Exception("CPU UMAP not available - install with: pip install umap-learn")
        umap_reducer = CPU_UMAP(
            n_neighbors=umap_neighbors,
            min_dist=umap_min_dist,
            n_components=umap_dimensions,
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        )
        umap_reducer.fit(sample_features.astype('float32'))
        use_gpu_umap = False
        print(f"CPU UMAP fitted successfully")
    
    # Transform all data in chunks
    print(f"Transforming all {len(features):,} cells in chunks...")
    embeddings_list = []
    
    # Dynamic chunk size reduction on OOM
    current_chunk_size = chunk_size
    consecutive_failures = 0
    
    i = 0
    while i < len(features):
        end_idx = min(i + current_chunk_size, len(features))
        chunk_features = features[i:end_idx]
        
        chunk_num = i//current_chunk_size + 1
        total_chunks = int(np.ceil(len(features) / current_chunk_size))
        
        # Memory monitoring before chunk
        used, total, free = get_gpu_memory_info()
        actual_chunk_gb = chunk_features.nbytes / 1e9
        print(f"Processing chunk {chunk_num}/{total_chunks}: cells {i:,} to {end_idx:,}")
        print(f"  Chunk size: {actual_chunk_gb:.1f}GB, GPU free: {free/1e9:.1f}GB")
        
        try:
            if use_gpu_umap:
                # Extra aggressive cleanup before chunk
                aggressive_gpu_cleanup()
                
                # Try GPU transform with memory protection
                try:
                    chunk_gpu = cp.asarray(chunk_features.astype('float32'))
                    chunk_embedding_gpu = umap_reducer.transform(chunk_gpu)
                    chunk_embedding = cp.asnumpy(chunk_embedding_gpu)
                    
                    # Clean up GPU memory immediately
                    del chunk_gpu, chunk_embedding_gpu
                    aggressive_gpu_cleanup()
                    
                    consecutive_failures = 0  # Reset failure counter
                    
                except (cp.cuda.memory.OutOfMemoryError, RuntimeError) as gpu_error:
                    print(f"  GPU OOM in chunk {chunk_num}: {gpu_error}")
                    
                    # Force aggressive cleanup
                    aggressive_gpu_cleanup()
                    
                    consecutive_failures += 1
                    
                    if consecutive_failures >= 2:
                        print(f"  Multiple OOM failures - reducing chunk size by 50%")
                        current_chunk_size = max(current_chunk_size // 2, 1000)  # Minimum 1k cells
                        consecutive_failures = 0
                        continue  # Retry with smaller chunk
                    
                    print(f"  Falling back to CPU for this chunk...")
                    # Fallback to CPU for this chunk
                    chunk_embedding = umap_reducer.transform(chunk_features.astype('float32'))
            else:
                # CPU transform
                chunk_embedding = umap_reducer.transform(chunk_features.astype('float32'))
            
            embeddings_list.append(chunk_embedding)
            
            # Move to next chunk
            i = end_idx
            
        except Exception as e:
            print(f"  Chunk {chunk_num} failed with error: {e}")
            
            if use_gpu_umap:
                print(f"  Retrying chunk {chunk_num} with CPU UMAP...")
                # Fallback to CPU for this chunk
                if not CPU_UMAP_AVAILABLE:
                    print(f"  CPU UMAP not available - chunk {chunk_num} failed permanently")
                    i = end_idx  # Skip this chunk
                    continue
                cpu_umap = CPU_UMAP(
                    n_neighbors=umap_neighbors,
                    min_dist=umap_min_dist,
                    n_components=umap_dimensions,
                    random_state=42,
                    n_jobs=-1
                )
                # Refit on sample for consistency
                cpu_umap.fit(sample_features.astype('float32'))
                chunk_embedding = cpu_umap.transform(chunk_features.astype('float32'))
                embeddings_list.append(chunk_embedding)
                print(f"  Chunk {chunk_num} completed with CPU")
            else:
                print(f"  Chunk {chunk_num} failed completely - skipping")
            
            # Move to next chunk
            i = end_idx
    
    # Combine all embeddings
    embedding = np.vstack(embeddings_list)
    
    umap_time = time.time() - start_time
    print(f"UMAP completed in {umap_time:.1f}s ({umap_time/60:.1f}min)")
    print(f"Final embedding shape: {embedding.shape}")
    print(f"Processing mode: {'GPU' if use_gpu_umap else 'CPU'} UMAP")
    
    # Final memory check
    used, total, free = get_gpu_memory_info()
    print(f"Final GPU memory: {used/1e9:.1f}GB used, {free/1e9:.1f}GB free")
    
    # KMeans clustering
    print("Running KMeans clustering...")
    start_time = time.time()
    
    # For clustering, we can fit on full embedding (3D is small)
    embedding_size_gb = embedding.nbytes / 1e9
    print(f"Embedding size: {embedding_size_gb:.1f}GB")
    
    # Aggressive cleanup before clustering
    aggressive_gpu_cleanup()
    
    try:
        if embedding_size_gb < 20 and GPU_AVAILABLE:  # Try GPU clustering
            print("Using GPU clustering")
            gpu_kmeans = cuKMeans(n_clusters=k, random_state=42, n_init=kmeans_n_init)
            embedding_gpu = cp.asarray(embedding.astype('float32'))
            labels_gpu = gpu_kmeans.fit_predict(embedding_gpu)
            labels = cp.asnumpy(labels_gpu)
            centers = cp.asnumpy(gpu_kmeans.cluster_centers_)
            del embedding_gpu, labels_gpu
            aggressive_gpu_cleanup()
        else:
            raise Exception("Using CPU clustering")
            
    except Exception as e:
        print("Using CPU clustering")
        # Use sklearn for clustering
        from sklearn.cluster import KMeans
        sklearn_kmeans = KMeans(n_clusters=k, random_state=42, n_init=kmeans_n_init, n_jobs=-1)
        labels = sklearn_kmeans.fit_predict(embedding)
        centers = sklearn_kmeans.cluster_centers_
    
    clustering_time = time.time() - start_time
    print(f"Clustering completed in {clustering_time:.1f}s")
    
    # Calculate metrics
    if len(embedding) > 1000000:  # More than 1M points
        print(f"Skipping silhouette score (dataset too large: {len(embedding):,} points)")
        print(f"Silhouette score computation would take hours/days with {len(embedding):,} points")
        silhouette_avg = -1.0  # Placeholder value
    else:
        print(f"Computing silhouette score for {len(embedding):,} points...")
        silhouette_avg = silhouette_score(embedding, labels)
        print(f"Silhouette score: {silhouette_avg:.3f}")
    
    unique_clusters, counts = np.unique(labels, return_counts=True)
    print(f"Clusters found: {len(unique_clusters)}")
    print(f"Largest cluster: {max(counts):,} cells")
    print(f"Smallest cluster: {min(counts):,} cells")
    
    metrics = {
        'silhouette_score': silhouette_avg,
        'clustering_time': clustering_time,
        'umap_time': umap_time,
        'cluster_sizes': counts.tolist(),
        'chunked': True,
        'chunk_size': current_chunk_size,
        'processing_mode': 'GPU' if use_gpu_umap else 'CPU',
        'umap_sample_size': actual_sample_size,
        'umap_neighbors': umap_neighbors,
        'umap_min_dist': umap_min_dist,
        'umap_dimensions': umap_dimensions,
        'kmeans_k': k,
        'kmeans_n_init': kmeans_n_init
    }
    
    return embedding, labels, centers, metrics, sample_info

def save_results(features, sample_info, embedding, labels, centers, metrics, output_dir):
    """Save comprehensive clustering results"""
    print(f"\nSaving results to {output_dir}")
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Create comprehensive results DataFrame
    results_df = sample_info.copy()
    
    # Add UMAP coordinates (flexible for different dimensions)
    for i in range(embedding.shape[1]):
        if i == 0:
            results_df['umap_x'] = embedding[:, i]
        elif i == 1:
            results_df['umap_y'] = embedding[:, i]
        elif i == 2:
            results_df['umap_z'] = embedding[:, i]
        else:
            results_df[f'umap_dim_{i+1}'] = embedding[:, i]
    
    results_df['cluster'] = labels
    results_df['cell_index'] = range(len(labels))
    
    # Save main results
    print("Saving CSV files...")
    results_df.to_csv(output_path / 'clustering_results.csv', index=False)
    
    # Save embedding separately
    embedding_df = pd.DataFrame()
    for i in range(embedding.shape[1]):
        if i == 0:
            embedding_df['umap_x'] = embedding[:, i]
        elif i == 1:
            embedding_df['umap_y'] = embedding[:, i]
        elif i == 2:
            embedding_df['umap_z'] = embedding[:, i]
        else:
            embedding_df[f'umap_dim_{i+1}'] = embedding[:, i]
    embedding_df['cluster'] = labels
    embedding_df.to_csv(output_path / 'umap_embedding.csv', index=False)
    
    # Save cluster centers
    center_columns = []
    for i in range(centers.shape[1]):
        if i == 0:
            center_columns.append('umap_x')
        elif i == 1:
            center_columns.append('umap_y')
        elif i == 2:
            center_columns.append('umap_z')
        else:
            center_columns.append(f'umap_dim_{i+1}')
    
    centers_df = pd.DataFrame(centers, columns=center_columns)
    centers_df['cluster'] = range(len(centers))
    centers_df.to_csv(output_path / 'cluster_centers.csv', index=False)
    
    # Enhanced metadata
    metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_cells': len(features),
        'cells_clustered': len(embedding),
        'n_clusters': len(centers),
        'feature_dimensions': features.shape[1],
        **metrics
    }
    
    with open(output_path / 'clustering_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Results saved successfully!")
    print(f"Files: clustering_results.csv, umap_embedding.csv, cluster_centers.csv, clustering_metadata.json")

def create_visualizations(embedding, labels, output_dir, max_points=100000):
    """Create visualizations (optimized for large datasets)"""
    print(f"\nCreating visualizations...")
    
    output_path = Path(output_dir)
    
    # Sample for visualization if dataset is too large
    if len(embedding) > max_points:
        print(f"Sampling {max_points:,} points for visualization")
        indices = np.random.choice(len(embedding), max_points, replace=False)
        viz_embedding = embedding[indices]
        viz_labels = labels[indices]
    else:
        viz_embedding = embedding
        viz_labels = labels
    
    # Create appropriate visualization based on dimensions
    if embedding.shape[1] >= 3:
        # 3D scatter plot
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(
            viz_embedding[:, 0], viz_embedding[:, 1], viz_embedding[:, 2],
            c=viz_labels, cmap='tab20', s=1, alpha=0.6
        )
        
        plt.colorbar(scatter, shrink=0.5, aspect=5)
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2') 
        ax.set_zlabel('UMAP 3')
        ax.set_title(f'{embedding.shape[1]}D UMAP Projection ({len(np.unique(viz_labels))} Clusters)')
        
        plt.savefig(output_path / 'umap_3d_clusters.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    elif embedding.shape[1] == 2:
        # 2D scatter plot
        fig = plt.figure(figsize=(12, 9))
        
        scatter = plt.scatter(
            viz_embedding[:, 0], viz_embedding[:, 1],
            c=viz_labels, cmap='tab20', s=1, alpha=0.6
        )
        
        plt.colorbar(scatter, shrink=0.5, aspect=5)
        plt.xlabel('UMAP 1')
        plt.ylabel('UMAP 2')
        plt.title(f'2D UMAP Projection ({len(np.unique(viz_labels))} Clusters)')
        
        plt.savefig(output_path / 'umap_2d_clusters.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    else:
        # 1D histogram
        fig = plt.figure(figsize=(12, 6))
        
        for cluster_id in np.unique(viz_labels):
            cluster_mask = viz_labels == cluster_id
            plt.hist(viz_embedding[cluster_mask, 0], alpha=0.7, bins=50, 
                    label=f'Cluster {cluster_id}')
        
        plt.xlabel('UMAP 1')
        plt.ylabel('Frequency')
        plt.title(f'1D UMAP Projection ({len(np.unique(viz_labels))} Clusters)')
        plt.legend()
        
        plt.savefig(output_path / 'umap_1d_clusters.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # Cluster size distribution
    unique_clusters, counts = np.unique(labels, return_counts=True)
    
    plt.figure(figsize=(15, 6))
    bars = plt.bar(unique_clusters, counts, alpha=0.7, color='steelblue')
    plt.xlabel('Cluster ID')
    plt.ylabel('Number of Cells')
    plt.title(f'Cluster Size Distribution (k={len(unique_clusters)})')
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(counts),
                f'{count:,}', ha='center', va='bottom', fontsize=8, rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_path / 'cluster_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Print appropriate visualization message based on dimensions
    if embedding.shape[1] >= 3:
        print(f"Visualizations saved: umap_3d_clusters.png, cluster_distribution.png")
    elif embedding.shape[1] == 2:
        print(f"Visualizations saved: umap_2d_clusters.png, cluster_distribution.png")
    else:
        print(f"Visualizations saved: umap_1d_clusters.png, cluster_distribution.png")

def main():
    parser = argparse.ArgumentParser(description="Single GPU UMAP+KMeans Clustering for Large-Scale Datasets")
    
    # Data input/output
    parser.add_argument('--npz-file', help='Path to .npz features file')
    parser.add_argument('--use-cache', action='store_true', help='Use cached data instead of loading NPZ')
    parser.add_argument('--cache-file', default='data_cache.pkl', help='Cache file path')
    parser.add_argument('--output-dir', default='clustering_results', help='Output directory')
    parser.add_argument('--skip-viz', action='store_true', help='Skip visualizations')
    
    # KMeans parameters
    parser.add_argument('--k', type=int, default=40, help='Number of clusters (default: 40)')
    parser.add_argument('--kmeans-n-init', type=int, default=10, help='Number of KMeans initializations (default: 10)')
    
    # UMAP parameters
    parser.add_argument('--umap-sample-size', type=int, default=50000, help='Sample size for UMAP fitting (default: 50000)')
    parser.add_argument('--umap-neighbors', type=int, default=15, help='UMAP n_neighbors parameter (default: 15)')
    parser.add_argument('--umap-min-dist', type=float, default=0.1, help='UMAP min_dist parameter (default: 0.1)')
    parser.add_argument('--umap-dimensions', type=int, default=3, help='UMAP n_components parameter (default: 3)')
    
    # Memory management
    parser.add_argument('--chunk-size-gb', type=float, default=8, help='Chunk size in GB (default: 8GB, increase for H100)')
    
    args = parser.parse_args()
    
    print("="*70)
    print("SINGLE GPU UMAP+KMEANS CLUSTERING")
    print("="*70)
    print(f"Use cache: {args.use_cache}")
    if not args.use_cache:
        print(f"NPZ file: {args.npz_file}")
    print(f"Cache file: {args.cache_file}")
    print(f"Output directory: {args.output_dir}")
    print(f"Chunk size: {args.chunk_size_gb}GB")
    print(f"KMeans clusters: {args.k}")
    print(f"KMeans n_init: {args.kmeans_n_init}")
    print(f"UMAP sample size: {args.umap_sample_size:,}")
    print(f"UMAP neighbors: {args.umap_neighbors}")
    print(f"UMAP min_dist: {args.umap_min_dist}")
    print(f"UMAP dimensions: {args.umap_dimensions}")
    print("="*70)
    
    total_start_time = time.time()
    
    # 1. Detect GPU configuration
    n_gpus, gpu_info = detect_gpu_setup()
    
    # 2. Load data (from cache or NPZ)
    if args.use_cache:
        cache_result = load_data_cache(args.cache_file)
        if cache_result is None:
            print("Cache not found. Run without --use-cache first to create cache.")
            sys.exit(1)
        features, sample_info, chunk_size_rows = cache_result
    else:
        if not args.npz_file:
            print("--npz-file required when not using cache")
            sys.exit(1)
        features, sample_info, chunk_size_rows = load_npz_data_chunked(args.npz_file, args.chunk_size_gb)
        
        # Save cache for next time
        save_data_cache(features, sample_info, chunk_size_rows, args.cache_file)
    
    # 3. Run single GPU clustering
    print(f"\nUsing Single GPU mode")
    embedding, labels, centers, metrics, sample_info = perform_single_gpu_clustering(
        features, sample_info, 
        k=args.k, 
        chunk_size_gb=args.chunk_size_gb,
        umap_sample_size=args.umap_sample_size,
        umap_neighbors=args.umap_neighbors,
        umap_min_dist=args.umap_min_dist,
        umap_dimensions=args.umap_dimensions,
        kmeans_n_init=args.kmeans_n_init
    )
    
    # 4. Save results
    save_results(features, sample_info, embedding, labels, centers, metrics, args.output_dir)
    
    # 5. Create visualizations
    if not args.skip_viz:
        create_visualizations(embedding, labels, args.output_dir)
    
    total_time = time.time() - total_start_time
    
    print("\n" + "="*70)
    print("CLUSTERING COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"Total processing time: {total_time/60:.1f} minutes")
    print(f"Total cells: {len(features):,}")
    print(f"Cells clustered: {len(embedding):,}")
    print(f"Clusters found: {args.k}")
    print(f"Silhouette score: {metrics['silhouette_score']:.3f}")
    print(f"Processing mode: {metrics.get('processing_mode', 'Single GPU')}")
    print(f"Results saved to: {args.output_dir}")
    print(f"Cache saved to: {args.cache_file}")
    print("Next run: Use --use-cache to skip data loading!")
    print("="*70)

if __name__ == "__main__":
    main() 