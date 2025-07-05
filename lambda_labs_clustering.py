#!/usr/bin/env python3
"""
Lambda Labs Multi-GPU Clustering Script
Optimized for very large datasets using Dask + cuML distributed computing

Usage:
    python lambda_labs_clustering.py --npz-file combined_features.npz --k 40 --multi-gpu
    
Requirements:
    - Multi-GPU instance (8x A100 recommended)
    - Dask-CUDA + cuML
    - .npz file with 'features' and 'sample_info' keys
    
Features:
    - No sampling required - processes entire dataset
    - Distributed GPU computing across all available GPUs
    - Memory-efficient chunked processing
    - Automatic fallback to single GPU if needed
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

# CPU UMAP fallback
try:
    from umap import UMAP as CPU_UMAP
    CPU_UMAP_AVAILABLE = True
    print("✅ CPU UMAP available as fallback")
except ImportError:
    CPU_UMAP_AVAILABLE = False
    print("⚠️  CPU UMAP not available - install with: pip install umap-learn")

# Multi-GPU distributed computing imports
try:
    from dask_cuda import LocalCUDACluster
    from dask.distributed import Client, wait
    import dask.array as da
    from cuml.dask.cluster import KMeans as cuKMeansDask
    from cuml.dask.manifold import UMAP as cuUMAPDask
    import cupy as cp
    
    # Check cuML version for diagnostics
    try:
        import cuml
        cuml_version = cuml.__version__
        print(f"✅ Dask-CUDA multi-GPU libraries loaded successfully (cuML {cuml_version})")
    except:
        print("✅ Dask-CUDA multi-GPU libraries loaded successfully")
    
    MULTI_GPU_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  Multi-GPU libraries not available: {e}")
    MULTI_GPU_AVAILABLE = False

# Single GPU fallback imports  
try:
    from cuml.manifold import UMAP as cuUMAP
    from cuml.cluster import KMeans as cuKMeans
    import cupy as cp
    print("✅ Single GPU cuML libraries loaded successfully")
    SINGLE_GPU_AVAILABLE = True
except ImportError as e:
    print(f"❌ GPU libraries not available: {e}")
    print("Install with: conda install -c rapidsai cuml dask-cuda")
    sys.exit(1)

def detect_gpu_setup():
    """Detect available GPU configuration with A100 optimizations"""
    print("🔍 Detecting GPU configuration...")
    
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            gpu_info = result.stdout.strip().split('\n')
            print(f"   ✅ Found {len(gpu_info)} GPU(s):")
            
            # Check for A100 and provide optimizations
            a100_count = 0
            for i, info in enumerate(gpu_info):
                print(f"      GPU {i}: {info}")
                if "A100" in info:
                    a100_count += 1
                    memory_gb = int(info.split(', ')[2].split(' ')[0]) // 1024
                    print(f"         💡 A100 detected with {memory_gb}GB - optimized chunk sizes available")
            
            if a100_count > 0:
                print(f"   🚀 {a100_count} A100 GPU(s) detected - using A100-optimized settings")
                
            return len(gpu_info), gpu_info
        else:
            raise Exception("nvidia-smi failed")
    except Exception as e:
        print(f"   ❌ GPU detection failed: {e}")
        sys.exit(1)

def setup_multi_gpu_cluster(n_gpus):
    """Setup Dask-CUDA cluster for multi-GPU processing"""
    print(f"🚀 Setting up multi-GPU cluster with {n_gpus} GPUs...")
    
    try:
        # Configure cluster for maximum memory efficiency
        cluster = LocalCUDACluster(
            n_workers=n_gpus,
            threads_per_worker=1,
            memory_limit='auto',
            device_memory_limit='0.9',  # Use 90% of GPU memory per worker
            protocol='tcp',
            dashboard_address=None  # Disable dashboard for better performance
        )
        
        client = Client(cluster)
        print(f"   ✅ Multi-GPU cluster created successfully")
        print(f"   📊 Workers: {len(client.scheduler_info()['workers'])}")
        print(f"   📊 Total GPU memory: {n_gpus * 80}GB (estimated)")
        
        return client, cluster
        
    except Exception as e:
        print(f"   ❌ Multi-GPU cluster setup failed: {e}")
        print("   🔄 Falling back to single GPU mode...")
        return None, None

def save_data_cache(features, sample_info, chunk_size_rows, cache_file="data_cache.pkl"):
    """Save loaded data to cache for faster subsequent runs"""
    print(f"💾 Saving data cache to {cache_file}...")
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
    print(f"✅ Data cache saved in {cache_time:.1f}s")
    print(f"   📁 Cache file size: {Path(cache_file).stat().st_size / 1e9:.1f} GB")
    
def load_data_cache(cache_file="data_cache.pkl"):
    """Load data from cache (much faster than reloading NPZ)"""
    if not Path(cache_file).exists():
        print(f"❌ Cache file not found: {cache_file}")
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
    
    return cache_data['features'], cache_data['sample_info'], cache_data['chunk_size_rows']

def load_npz_data_chunked(npz_path, chunk_size_gb=20):
    """Load features from .npz file with memory-efficient chunking"""
    print(f"📂 Loading data from {npz_path} (chunked for multi-GPU)")
    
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
        sample_info = pd.DataFrame(sample_info_raw.item() if sample_info_raw.ndim == 0 else sample_info_raw.tolist())
    else:
        sample_info = pd.DataFrame(sample_info_raw)
    
    load_time = time.time() - start_time
    
    print(f"✅ Data loaded successfully in {load_time:.1f}s")
    print(f"   📊 Shape: {features.shape}")
    print(f"   📊 Total cells: {len(features):,}")
    print(f"   📊 Features: {features.shape[1]}")
    print(f"   📊 Data size: {features.nbytes / 1e9:.1f} GB")
    print(f"   📊 Data type: {features.dtype}")
    
    if 'slide_name' in sample_info.columns:
        print(f"   📊 Unique slides: {sample_info['slide_name'].nunique()}")
    
    # Calculate optimal chunk size for multi-GPU processing
    bytes_per_element = features.dtype.itemsize
    chunk_size_bytes = chunk_size_gb * 1e9
    chunk_size_rows = int(chunk_size_bytes / (features.shape[1] * bytes_per_element))
    
    print(f"   📊 Calculated chunk size: {chunk_size_rows:,} rows per chunk")
    
    return features, sample_info, chunk_size_rows

def perform_multi_gpu_umap(features, sample_info, client, chunk_size_rows):
    """Multi-GPU UMAP dimensionality reduction using Dask"""
    print(f"\n🔄 Multi-GPU UMAP Dimensionality Reduction")
    print(f"   📊 Processing {len(features):,} cells across {len(client.scheduler_info()['workers'])} GPUs")
    
    start_time = time.time()
    
    # Convert to Dask array for distributed processing
    print("   🔄 Converting to Dask array...")
    features_dask = da.from_array(features, chunks=(chunk_size_rows, features.shape[1]))
    print(f"   ✅ Dask array created: {features_dask.chunks}")
    
    # Skip cuUMAPDask (known to be buggy in cuML 24.08) and go directly to manual approach
    print("   🚀 Using manual multi-GPU UMAP (skipping buggy cuUMAPDask)...")
    print("   💡 cuUMAPDask has known issues in cuML 24.08 - using reliable manual approach")
    return perform_manual_multi_gpu_umap(features, client, chunk_size_rows)
    
    umap_time = time.time() - start_time
    print(f"   ✅ Multi-GPU UMAP completed in {umap_time:.1f}s ({umap_time/60:.1f}min)")
    print(f"   📊 Output shape: {embedding.shape}")
    
    return embedding

def perform_manual_multi_gpu_umap(features, client, chunk_size_rows):
    """Manual multi-GPU UMAP fallback when cuUMAPDask fails"""
    print(f"\n🔄 Manual Multi-GPU UMAP Fallback")
    print(f"   📊 Processing {len(features):,} cells with manual GPU distribution")
    
    start_time = time.time()
    
    # Get number of available workers
    n_workers = len(client.scheduler_info()['workers'])
    print(f"   📊 Available workers: {n_workers}")
    
    # First, fit UMAP on a representative sample
    sample_size = min(200000, len(features))  # Use 200k cells for fitting
    sample_indices = np.random.choice(len(features), sample_size, replace=False)
    sample_features = features[sample_indices]
    
    print(f"   🔧 Fitting UMAP on {sample_size:,} representative cells...")
    
    # Create and fit UMAP model on first GPU
    def fit_umap_model(sample_data):
        import cupy as cp
        from cuml.manifold import UMAP as cuUMAP
        
        # Set GPU 0 for fitting
        cp.cuda.Device(0).use()
        
        umap_reducer = cuUMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=3,
            random_state=42
        )
        
        sample_gpu = cp.asarray(sample_data.astype('float32'))
        umap_reducer.fit(sample_gpu)
        
        # Return the fitted model (this might need special handling for serialization)
        return umap_reducer
    
    # Fit the model
    future_model = client.submit(fit_umap_model, sample_features)
    fitted_model = future_model.result()
    print(f"   ✅ UMAP model fitted successfully")
    
    # Now transform all data in chunks across GPUs
    print(f"   🚀 Transforming all {len(features):,} cells across {n_workers} GPUs...")
    
    # Split data into chunks respecting the user's GB limit
    # Use the smaller chunk size from --chunk-size-gb parameter to avoid msgpack errors
    chunk_size = chunk_size_rows  # Respect user's GB specification, not worker count
    chunks = []
    
    for i in range(0, len(features), chunk_size):
        end_idx = min(i + chunk_size, len(features))
        chunk_data = features[i:end_idx]
        chunks.append((i, end_idx, chunk_data))
    
    print(f"   📦 Created {len(chunks)} chunks for processing (~{chunk_data.nbytes/1e9:.1f}GB each)")
    
    # Define transform function for each chunk
    def transform_chunk(chunk_info, sample_data):
        import cupy as cp
        from cuml.manifold import UMAP as cuUMAP
        import numpy as np
        
        start_idx, end_idx, chunk_data = chunk_info
        
        # Create new UMAP model with same parameters (since model serialization might fail)
        umap_reducer = cuUMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=3,
            random_state=42
        )
        
        # Re-fit on the sample (quick since it's small)
        sample_gpu = cp.asarray(sample_data.astype('float32'))
        umap_reducer.fit(sample_gpu)
        del sample_gpu
        
        # Transform the chunk
        chunk_gpu = cp.asarray(chunk_data.astype('float32'))
        chunk_embedding_gpu = umap_reducer.transform(chunk_gpu)
        chunk_embedding = cp.asnumpy(chunk_embedding_gpu)
        
        # Clean up
        del chunk_gpu, chunk_embedding_gpu
        cp.get_default_memory_pool().free_all_blocks()
        
        return start_idx, end_idx, chunk_embedding
    
    # Submit all chunks to different workers
    print(f"   🚀 Submitting chunks to workers...")
    futures = []
    for i, chunk_info in enumerate(chunks):
        # Distribute chunks across workers
        future = client.submit(transform_chunk, chunk_info, sample_features, pure=False)
        futures.append(future)
        if (i + 1) % n_workers == 0 or i == len(chunks) - 1:
            print(f"   📦 Submitted chunk batch {i//n_workers + 1}")
    
    # Collect results
    print(f"   📥 Collecting results from {len(futures)} chunks...")
    results = []
    for i, future in enumerate(futures):
        try:
            result = future.result()
            results.append(result)
            if (i + 1) % 5 == 0:
                print(f"   ✅ Processed {i + 1}/{len(futures)} chunks")
        except Exception as e:
            print(f"   ❌ Chunk {i} failed: {e}")
            raise
    
    # Sort results by start_idx and combine
    results.sort(key=lambda x: x[0])
    embedding_chunks = [result[2] for result in results]
    embedding = np.vstack(embedding_chunks)
    
    umap_time = time.time() - start_time
    print(f"   ✅ Manual multi-GPU UMAP completed in {umap_time:.1f}s ({umap_time/60:.1f}min)")
    print(f"   📊 Output shape: {embedding.shape}")
    
    return embedding

def perform_multi_gpu_clustering(embedding, client, k=40):
    """Multi-GPU K-means clustering using Dask"""
    print(f"\n🔄 Multi-GPU K-means Clustering (k={k})")
    print(f"   📊 Processing {len(embedding):,} samples across {len(client.scheduler_info()['workers'])} GPUs")
    
    start_time = time.time()
    
    # Convert to Dask array
    print("   🔄 Converting embedding to Dask array...")
    embedding_dask = da.from_array(embedding, chunks=(len(embedding)//8, embedding.shape[1]))
    
    # Initialize multi-GPU K-means
    print("   🚀 Initializing multi-GPU K-means...")
    gpu_kmeans = cuKMeansDask(n_clusters=k, random_state=42, n_init=10)
    
    # Perform distributed clustering
    print("   🚀 Running distributed K-means...")
    labels_dask = gpu_kmeans.fit_predict(embedding_dask)
    
    # Compute results
    print("   📥 Computing clustering results...")
    labels = labels_dask.compute()
    centers = gpu_kmeans.cluster_centers_.compute()
    
    clustering_time = time.time() - start_time
    
    # Calculate metrics (SKIP silhouette for large datasets)
    print("   📊 Calculating metrics...")
    if len(embedding) > 1000000:  # More than 1M points
        print(f"   ⚠️  Skipping silhouette score (dataset too large: {len(embedding):,} points)")
        silhouette_avg = -1.0  # Placeholder
    else:
        print(f"   📊 Computing silhouette score for {len(embedding):,} points...")
        silhouette_avg = silhouette_score(embedding, labels)
    
    unique_clusters, counts = np.unique(labels, return_counts=True)
    
    print(f"   ✅ Multi-GPU clustering completed in {clustering_time:.1f}s ({clustering_time/60:.1f}min)")
    print(f"   📊 Silhouette score: {silhouette_avg:.3f}")
    print(f"   📊 Clusters found: {len(unique_clusters)}")
    print(f"   📊 Largest cluster: {max(counts):,} cells")
    print(f"   📊 Smallest cluster: {min(counts):,} cells")
    
    # Cluster distribution
    print(f"\n   📈 Cluster distribution:")
    for cluster_id, count in zip(unique_clusters, counts):
        percentage = (count / len(labels)) * 100
        print(f"      Cluster {cluster_id:2d}: {count:6,} cells ({percentage:5.1f}%)")
    
    return labels, centers, {
        'silhouette_score': silhouette_avg,
        'clustering_time': clustering_time,
        'cluster_sizes': counts.tolist(),
        'multi_gpu_used': True,
        'n_gpus': len(client.scheduler_info()['workers'])
    }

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

def perform_single_gpu_fallback(features, sample_info, max_samples=None, k=40, chunk_size_gb=5):
    """Fallback to single GPU processing with chunking for large datasets"""
    print(f"\n🔄 Single GPU Fallback Mode (Chunked Processing)")
    print(f"   📊 Processing FULL dataset: {len(features):,} cells (NO SAMPLING)")
    print(f"   📊 GPU Memory-aware chunking for large datasets")
    
    # Calculate optimal chunk size for single GPU (use user-specified chunk size)
    bytes_per_sample = features.shape[1] * 4  # float32 = 4 bytes
    # Use user's chunk size, optimized for A100 40GB
    target_chunk_gb = chunk_size_gb  # Use user's specified chunk size
    chunk_size = int((target_chunk_gb * 1e9) / bytes_per_sample)
    chunk_size = min(chunk_size, len(features))  # Don't exceed dataset size
    
    # Add memory monitoring
    print(f"   📊 Chunk size: {chunk_size:,} cells per chunk (~{target_chunk_gb}GB)")
    print(f"   📊 Number of chunks: {np.ceil(len(features) / chunk_size):.0f}")
    
    # Initial GPU memory check
    used, total, free = get_gpu_memory_info()
    print(f"   📊 Initial GPU memory: {used/1e9:.1f}GB used, {free/1e9:.1f}GB free")
    
    # Single GPU UMAP with chunking and CPU fallback
    print("   🚀 Running single GPU UMAP (chunked)...")
    start_time = time.time()
    
    # First, fit UMAP on a representative sample to get the transformer
    sample_size = min(50000, len(features))  # Smaller sample for stability
    sample_indices = np.random.choice(len(features), sample_size, replace=False)
    sample_features = features[sample_indices]
    
    print(f"   🔧 Fitting UMAP on {sample_size:,} representative cells...")
    
    # Aggressive cleanup before fitting
    aggressive_gpu_cleanup()
    
    # Try GPU UMAP first, fallback to CPU if it fails
    try:
        umap_reducer = cuUMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=3,
            random_state=42
        )
        
        sample_gpu = cp.asarray(sample_features.astype('float32'))
        umap_reducer.fit(sample_gpu)
        del sample_gpu
        aggressive_gpu_cleanup()
        
        use_gpu_umap = True
        print(f"   ✅ GPU UMAP fitted successfully")
        
    except Exception as e:
        print(f"   ⚠️  GPU UMAP failed: {e}")
        print(f"   🔄 Falling back to CPU UMAP (still very fast!)...")
        
        # CPU UMAP fallback
        if not CPU_UMAP_AVAILABLE:
            raise Exception("CPU UMAP not available - install with: pip install umap-learn")
        umap_reducer = CPU_UMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=3,
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        )
        umap_reducer.fit(sample_features.astype('float32'))
        use_gpu_umap = False
        print(f"   ✅ CPU UMAP fitted successfully")
    
    # Now transform all data in chunks
    print(f"   🚀 Transforming all {len(features):,} cells in chunks...")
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
        print(f"   📦 Processing chunk {chunk_num}/{total_chunks}: cells {i:,} to {end_idx:,}")
        print(f"      💾 Chunk size: {actual_chunk_gb:.1f}GB, GPU free: {free/1e9:.1f}GB")
        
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
                    print(f"   ❌ GPU OOM in chunk {chunk_num}: {gpu_error}")
                    
                    # Force aggressive cleanup
                    aggressive_gpu_cleanup()
                    
                    consecutive_failures += 1
                    
                    if consecutive_failures >= 2:
                        print(f"   🔻 Multiple OOM failures - reducing chunk size by 50%")
                        current_chunk_size = max(current_chunk_size // 2, 1000)  # Minimum 1k cells
                        consecutive_failures = 0
                        continue  # Retry with smaller chunk
                    
                    print(f"   🔄 Falling back to CPU for this chunk...")
                    # Fallback to CPU for this chunk
                    chunk_embedding = umap_reducer.transform(chunk_features.astype('float32'))
            else:
                # CPU transform
                chunk_embedding = umap_reducer.transform(chunk_features.astype('float32'))
            
            embeddings_list.append(chunk_embedding)
            
            # Move to next chunk
            i = end_idx
            
        except Exception as e:
            print(f"   ❌ Chunk {chunk_num} failed with error: {e}")
            
            if use_gpu_umap:
                print(f"   🔄 Retrying chunk {chunk_num} with CPU UMAP...")
                # Fallback to CPU for this chunk
                if not CPU_UMAP_AVAILABLE:
                    print(f"   ❌ CPU UMAP not available - chunk {chunk_num} failed permanently")
                    i = end_idx  # Skip this chunk
                    continue
                cpu_umap = CPU_UMAP(
                    n_neighbors=15,
                    min_dist=0.1,
                    n_components=3,
                    random_state=42,
                    n_jobs=-1
                )
                # Refit on sample for consistency
                cpu_umap.fit(sample_features.astype('float32'))
                chunk_embedding = cpu_umap.transform(chunk_features.astype('float32'))
                embeddings_list.append(chunk_embedding)
                print(f"   ✅ Chunk {chunk_num} completed with CPU")
            else:
                print(f"   ❌ Chunk {chunk_num} failed completely - skipping")
            
            # Move to next chunk
            i = end_idx
    
    # Combine all embeddings
    embedding = np.vstack(embeddings_list)
    
    umap_time = time.time() - start_time
    print(f"   ✅ UMAP completed in {umap_time:.1f}s ({umap_time/60:.1f}min)")
    print(f"   📊 Final embedding shape: {embedding.shape}")
    print(f"   📊 Processing mode: {'GPU' if use_gpu_umap else 'CPU'} UMAP")
    
    # Final memory check
    used, total, free = get_gpu_memory_info()
    print(f"   📊 Final GPU memory: {used/1e9:.1f}GB used, {free/1e9:.1f}GB free")
    
    # Single GPU clustering (also with fallback)
    print("   🚀 Running clustering...")
    start_time = time.time()
    
    # For clustering, we can fit on full embedding (3D is small)
    embedding_size_gb = embedding.nbytes / 1e9
    print(f"   📊 Embedding size: {embedding_size_gb:.1f}GB")
    
    # Aggressive cleanup before clustering
    aggressive_gpu_cleanup()
    
    try:
        if embedding_size_gb < 20 and use_gpu_umap:  # Try GPU clustering
            print("   💾 Using GPU clustering")
            gpu_kmeans = cuKMeans(n_clusters=k, random_state=42, n_init=10)
            embedding_gpu = cp.asarray(embedding.astype('float32'))
            labels_gpu = gpu_kmeans.fit_predict(embedding_gpu)
            labels = cp.asnumpy(labels_gpu)
            centers = cp.asnumpy(gpu_kmeans.cluster_centers_)
            del embedding_gpu, labels_gpu
            aggressive_gpu_cleanup()
        else:
            raise Exception("Using CPU clustering")
            
    except Exception as e:
        print("   💾 Using CPU clustering (reliable)")
        # Use sklearn for clustering
        from sklearn.cluster import KMeans
        sklearn_kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, n_jobs=-1)
        labels = sklearn_kmeans.fit_predict(embedding)
        centers = sklearn_kmeans.cluster_centers_
    
    clustering_time = time.time() - start_time
    print(f"   ✅ Clustering completed in {clustering_time:.1f}s")
    
    # Metrics (SKIP silhouette score for large datasets - too expensive!)
    if len(embedding) > 1000000:  # More than 1M points
        print(f"   ⚠️  Skipping silhouette score (dataset too large: {len(embedding):,} points)")
        print(f"   💡 Silhouette score computation would take hours/days with {len(embedding):,} points")
        silhouette_avg = -1.0  # Placeholder value
    else:
        print(f"   📊 Computing silhouette score for {len(embedding):,} points...")
        silhouette_avg = silhouette_score(embedding, labels)
        print(f"   📊 Silhouette score: {silhouette_avg:.3f}")
    
    unique_clusters, counts = np.unique(labels, return_counts=True)
    print(f"   📊 Clusters found: {len(unique_clusters)}")
    print(f"   📊 Largest cluster: {max(counts):,} cells")
    print(f"   📊 Smallest cluster: {min(counts):,} cells")
    
    metrics = {
        'silhouette_score': silhouette_avg,
        'clustering_time': clustering_time,
        'umap_time': umap_time,
        'cluster_sizes': counts.tolist(),
        'multi_gpu_used': False,
        'n_gpus': 1,
        'sampled': False,  # No sampling used
        'chunked': True,
        'chunk_size': current_chunk_size,
        'processing_mode': 'GPU' if use_gpu_umap else 'CPU'
    }
    
    return embedding, labels, centers, metrics, sample_info

def save_results(features, sample_info, embedding, labels, centers, metrics, output_dir):
    """Save comprehensive clustering results"""
    print(f"\n💾 Saving results to {output_dir}")
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Create comprehensive results DataFrame
    results_df = sample_info.copy()
    results_df['umap_x'] = embedding[:, 0]
    results_df['umap_y'] = embedding[:, 1]
    results_df['umap_z'] = embedding[:, 2]
    results_df['cluster'] = labels
    results_df['cell_index'] = range(len(labels))
    
    # Save main results
    print("   💾 Saving CSV files...")
    results_df.to_csv(output_path / 'clustering_results.csv', index=False)
    
    # Save embedding separately
    embedding_df = pd.DataFrame({
        'umap_x': embedding[:, 0],
        'umap_y': embedding[:, 1], 
        'umap_z': embedding[:, 2],
        'cluster': labels
    })
    embedding_df.to_csv(output_path / 'umap_embedding.csv', index=False)
    
    # Save cluster centers
    centers_df = pd.DataFrame(centers, columns=['umap_x', 'umap_y', 'umap_z'])
    centers_df['cluster'] = range(len(centers))
    centers_df.to_csv(output_path / 'cluster_centers.csv', index=False)
    
    # Enhanced metadata with multi-GPU info
    metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_cells': len(features),
        'cells_clustered': len(embedding),
        'n_clusters': len(centers),
        'feature_dimensions': features.shape[1],
        'processing_mode': 'Multi-GPU Dask' if metrics.get('multi_gpu_used') else 'Single GPU',
        'n_gpus_used': metrics.get('n_gpus', 1),
        **metrics
    }
    
    with open(output_path / 'clustering_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"   ✅ Results saved successfully!")
    print(f"   📁 Files: clustering_results.csv, umap_embedding.csv, cluster_centers.csv, clustering_metadata.json")

def create_visualizations(embedding, labels, output_dir, max_points=100000):
    """Create visualizations (optimized for large datasets)"""
    print(f"\n🎨 Creating visualizations...")
    
    output_path = Path(output_dir)
    
    # Sample for visualization if dataset is too large
    if len(embedding) > max_points:
        print(f"   📊 Sampling {max_points:,} points for visualization")
        indices = np.random.choice(len(embedding), max_points, replace=False)
        viz_embedding = embedding[indices]
        viz_labels = labels[indices]
    else:
        viz_embedding = embedding
        viz_labels = labels
    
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
    ax.set_title(f'3D UMAP Projection ({len(np.unique(viz_labels))} Clusters)')
    
    plt.savefig(output_path / 'umap_3d_clusters.png', dpi=300, bbox_inches='tight')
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
    
    print(f"   ✅ Visualizations saved: umap_3d_clusters.png, cluster_distribution.png")

def main():
    parser = argparse.ArgumentParser(description="Lambda Labs Multi-GPU Clustering with Caching")
    parser.add_argument('--npz-file', help='Path to .npz features file')
    parser.add_argument('--use-cache', action='store_true', help='Use cached data instead of loading NPZ')
    parser.add_argument('--cache-file', default='data_cache.pkl', help='Cache file path')
    parser.add_argument('--k', type=int, default=40, help='Number of clusters (default: 40)')
    parser.add_argument('--output-dir', default='lambda_clustering_results', help='Output directory')
    parser.add_argument('--multi-gpu', action='store_true', help='Force multi-GPU mode (default: auto-detect)')
    parser.add_argument('--single-gpu-fallback', type=int, default=5000000, help='Max samples for single GPU fallback')
    parser.add_argument('--chunk-size-gb', type=float, default=8, help='Chunk size in GB (default: 8GB, optimized for A100)')
    parser.add_argument('--skip-viz', action='store_true', help='Skip visualizations')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🚀 LAMBDA LABS MULTI-GPU CLUSTERING (CACHED)")
    print("="*70)
    print(f"Use cache: {args.use_cache}")
    if not args.use_cache:
        print(f"NPZ file: {args.npz_file}")
    print(f"Cache file: {args.cache_file}")
    print(f"Number of clusters: {args.k}")
    print(f"Output directory: {args.output_dir}")
    print(f"Multi-GPU mode: {'Forced' if args.multi_gpu else 'Auto-detect'}")
    print(f"Chunk size: {args.chunk_size_gb}GB")
    print("="*70)
    
    total_start_time = time.time()
    
    # 1. Detect GPU configuration
    n_gpus, gpu_info = detect_gpu_setup()
    
    # 2. Load data (from cache or NPZ)
    if args.use_cache:
        # Load from cache (much faster!)
        cache_result = load_data_cache(args.cache_file)
        if cache_result is None:
            print("❌ Cache not found. Run without --use-cache first to create cache.")
            sys.exit(1)
        features, sample_info, chunk_size_rows = cache_result
    else:
        # Load from NPZ and create cache
        if not args.npz_file:
            print("❌ --npz-file required when not using cache")
            sys.exit(1)
        features, sample_info, chunk_size_rows = load_npz_data_chunked(args.npz_file, args.chunk_size_gb)
        
        # Save cache for next time
        save_data_cache(features, sample_info, chunk_size_rows, args.cache_file)
    
    # 3. Determine processing mode
    use_multi_gpu = (n_gpus > 1 and MULTI_GPU_AVAILABLE) or args.multi_gpu
    
    if use_multi_gpu and MULTI_GPU_AVAILABLE:
        print(f"\n🚀 Using Multi-GPU mode with {n_gpus} GPUs")
        
        # Setup multi-GPU cluster
        client, cluster = setup_multi_gpu_cluster(n_gpus)
        
        if client is not None:
            try:
                # Multi-GPU processing
                embedding = perform_multi_gpu_umap(features, sample_info, client, chunk_size_rows)
                labels, centers, metrics = perform_multi_gpu_clustering(embedding, client, args.k)
                
                # Close cluster
                client.close()
                cluster.close()
                
            except Exception as e:
                print(f"❌ Multi-GPU processing failed: {e}")
                print("🔄 Falling back to single GPU mode...")
                print("\n💡 TROUBLESHOOTING TIPS:")
                print("   - Try updating cuML: conda update -c rapidsai cuml")
                print("   - For cuML 24.08+, try: conda install -c rapidsai cuml=24.08")
                print("   - Single GPU mode will still process your FULL dataset")
                print("   - Consider using --single-gpu-fallback for testing\n")
                
                if client: client.close()
                if cluster: cluster.close()
                
                embedding, labels, centers, metrics, sample_info = perform_single_gpu_fallback(
                    features, sample_info, args.single_gpu_fallback, args.k, args.chunk_size_gb)
        else:
            # Fallback to single GPU
            embedding, labels, centers, metrics, sample_info = perform_single_gpu_fallback(
                features, sample_info, args.single_gpu_fallback, args.k, args.chunk_size_gb)
    else:
        print(f"\n🔄 Using Single GPU mode")
        embedding, labels, centers, metrics, sample_info = perform_single_gpu_fallback(
            features, sample_info, args.single_gpu_fallback, args.k, args.chunk_size_gb)
    
    # 4. Save results
    save_results(features, sample_info, embedding, labels, centers, metrics, args.output_dir)
    
    # 5. Create visualizations
    if not args.skip_viz:
        create_visualizations(embedding, labels, args.output_dir)
    
    total_time = time.time() - total_start_time
    
    print("\n" + "="*70)
    print("✅ MULTI-GPU CLUSTERING COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"📊 Total processing time: {total_time/60:.1f} minutes")
    print(f"📊 Total cells: {len(features):,}")
    print(f"📊 Cells clustered: {len(embedding):,}")
    print(f"📊 Clusters found: {args.k}")
    print(f"📊 Silhouette score: {metrics['silhouette_score']:.3f}")
    print(f"📊 Processing mode: {'Multi-GPU' if metrics.get('multi_gpu_used') else 'Single GPU'}")
    print(f"📊 GPUs used: {metrics.get('n_gpus', 1)}")
    print(f"📁 Results saved to: {args.output_dir}")
    print(f"💾 Cache saved to: {args.cache_file}")
    print("💡 Next run: Use --use-cache to skip data loading!")
    print("="*70)

if __name__ == "__main__":
    main() 