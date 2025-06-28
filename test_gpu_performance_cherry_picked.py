#!/usr/bin/env python3
"""
GPU Performance Test - Cherry Picked Data (5.4M cells)
Tests UMAP + GPU clustering performance on existing combined features

Copyright (c) 2024 Maxence PELLOUX
"""

import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from pathlib import Path
import psutil
import os
import sys

# GPU validation first
try:
    from cuml.cluster import KMeans as cuKMeans
    print("cuML GPU available")
except ImportError:
    print("ERROR: cuML not available - exiting")
    sys.exit(1)

try:
    from cuml.manifold import UMAP as cuUMAP
    import cupy as cp
    print("cuML UMAP GPU available")
    GPU_UMAP_AVAILABLE = True
except ImportError:
    try:
        import umap
        print("Standard UMAP available (CPU fallback)")
        GPU_UMAP_AVAILABLE = False
    except ImportError:
        print("ERROR: No UMAP implementation available - exiting")
        sys.exit(1)

def get_memory_usage():
    """Get current memory usage in GB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024 / 1024

def format_time(seconds):
    """Format seconds to readable time"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"

def load_cherry_picked_data():
    """Load existing cherry picked combined features"""
    print("="*70)
    print("LOADING CHERRY PICKED DATA (16 slides)")
    print("="*70)
    
    data_path = Path("/u/trinhvq/Documents/maxencepelloux/HE/THESIS_PANK_DEV/output/clustering_results_cherry_picked/combined_features.npz")
    
    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}")
        sys.exit(1)
    
    print(f"Loading: {data_path}")
    start_time = time.time()
    
    data = np.load(data_path, allow_pickle=True)
    features = data['features']
    sample_info_dict = data['sample_info']
    
    load_time = time.time() - start_time
    memory_gb = get_memory_usage()
    
    print(f"Data loaded successfully!")
    print(f"   Shape: {features.shape}")
    print(f"   Cells: {len(features):,}")
    print(f"   Features: {features.shape[1]}")
    print(f"   Load time: {load_time:.1f}s")
    print(f"   Memory: {memory_gb:.1f} GB")
    print(f"   Data size: {features.nbytes / 1e9:.1f} GB")
    
    return features, sample_info_dict

def test_umap_performance(features, max_samples=2000000):
    """Test UMAP performance with GPU memory optimization"""
    print("\n" + "="*70)
    print("TESTING UMAP PERFORMANCE")
    print("="*70)
    
    n_cells = len(features)
    
    # Smart sampling for UMAP
    if n_cells > max_samples:
        sampling_ratio = max_samples / n_cells * 100
        print(f"Sampling {max_samples:,} cells from {n_cells:,} total ({sampling_ratio:.1f}%)")
        
        indices = np.random.choice(n_cells, max_samples, replace=False)
        features_umap = features[indices]
    else:
        print(f"Using all {n_cells:,} cells for UMAP")
        features_umap = features
    
    print(f"UMAP input: {len(features_umap):,} samples, {features_umap.shape[1]} features")
    
    # UMAP parameters - use GPU acceleration if available
    if GPU_UMAP_AVAILABLE:
        print("Using GPU-accelerated cuML UMAP")
        reducer = cuUMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=3,
            random_state=42
        )
    else:
        print("Using CPU UMAP (fallback)")
        reducer = umap.UMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=3,
            random_state=42,
            verbose=False
        )
    
    print("Starting UMAP transformation...")
    start_time = time.time()
    start_memory = get_memory_usage()
    
    # Ensure data is in correct format for cuML
    if GPU_UMAP_AVAILABLE:
        # Convert to cupy array for GPU processing
        features_gpu = cp.asarray(features_umap.astype('float32'))
        embedding = reducer.fit_transform(features_gpu)
        # Convert back to CPU for compatibility
        embedding = cp.asnumpy(embedding)
    else:
        embedding = reducer.fit_transform(features_umap)
    
    umap_time = time.time() - start_time
    end_memory = get_memory_usage()
    memory_increase = end_memory - start_memory
    
    print(f"UMAP completed!")
    print(f"   Time: {format_time(umap_time)}")
    print(f"   Output shape: {embedding.shape}")
    print(f"   Memory increase: +{memory_increase:.1f} GB")
    print(f"   Total memory: {end_memory:.1f} GB")
    
    # Performance metrics
    cells_per_minute = len(features_umap) / (umap_time / 60)
    print(f"   Performance: {cells_per_minute:,.0f} cells/minute")
    
    return embedding, umap_time

def test_gpu_clustering(embedding, k=40):
    """Test GPU clustering performance"""
    print("\n" + "="*70)
    print(f"TESTING GPU CLUSTERING (k={k})")
    print("="*70)
    
    print(f"Clustering input: {len(embedding):,} samples, {embedding.shape[1]} dimensions")
    
    start_time = time.time()
    start_memory = get_memory_usage()
    
    print("Starting GPU K-means clustering...")
    gpu_kmeans = cuKMeans(n_clusters=k, random_state=42, n_init=10)
    labels = gpu_kmeans.fit_predict(embedding)
    
    clustering_time = time.time() - start_time
    end_memory = get_memory_usage()
    memory_increase = end_memory - start_memory
    
    # Calculate cluster statistics
    unique_clusters, counts = np.unique(labels, return_counts=True)
    
    print(f"GPU Clustering completed!")
    print(f"   Time: {format_time(clustering_time)}")
    print(f"   Clusters found: {len(unique_clusters)}")
    print(f"   Largest cluster: {max(counts):,} cells")
    print(f"   Smallest cluster: {min(counts):,} cells")
    print(f"   Memory increase: +{memory_increase:.1f} GB")
    print(f"   Total memory: {end_memory:.1f} GB")
    
    # Performance metrics
    cells_per_second = len(embedding) / clustering_time
    print(f"   Performance: {cells_per_second:,.0f} cells/second")
    
    return labels, clustering_time

def estimate_240_slides_performance(cherry_cells, umap_time, clustering_time):
    """Estimate performance for 240 slides based on cherry picked results"""
    print("\n" + "="*70)
    print("EXTRAPOLATION TO 240 SLIDES")
    print("="*70)
    
    # Estimations
    estimated_240_cells = cherry_cells * (240 / 16)  # Linear scaling
    umap_sample_size = 2_000_000  # Fixed UMAP sampling
    
    print(f"Cherry picked: {cherry_cells:,} cells (16 slides)")
    print(f"Estimated 240 slides: {estimated_240_cells:,} cells")
    
    # Time estimations
    loading_time = estimated_240_cells / cherry_cells * 2  # Loading scales linearly
    umap_time_240 = umap_time  # Same since we sample 2M
    clustering_time_240 = clustering_time * (umap_sample_size / len(embedding))  # Scales with sample size
    visualization_time = 3 * 60  # 3 minutes
    
    total_time = loading_time + umap_time_240 + clustering_time_240 + visualization_time
    
    print(f"\nEstimated timing for 240 slides:")
    print(f"   • Loading features: {format_time(loading_time * 60)}")
    print(f"   • UMAP (2M samples): {format_time(umap_time_240)}")
    print(f"   • GPU K-means (k=40): {format_time(clustering_time_240)}")
    print(f"   • Visualizations: {format_time(visualization_time)}")
    print(f"   • TOTAL: {format_time(total_time)}")
    
    print(f"\nEstimated memory for 240 slides:")
    memory_240 = estimated_240_cells * 1024 * 4 / 1e9  # 4 bytes per float32, 1024 features
    print(f"   • Peak memory: {memory_240:.1f} GB")
    print(f"   • Recommended: {memory_240 * 1.5:.0f}+ GB RAM")

def main():
    """Main performance test"""
    print("GPU PERFORMANCE TEST - CHERRY PICKED DATA")
    print("Testing GPU performance on 16 slides before 240 slides run")
    print("="*70)
    
    # Test sequence
    try:
        # 1. Load data
        features, sample_info = load_cherry_picked_data()
        
        # 2. Test UMAP
        embedding, umap_time = test_umap_performance(features)
        
        # 3. Test GPU clustering
        labels, clustering_time = test_gpu_clustering(embedding)
        
        # 4. Estimate 240 slides performance
        estimate_240_slides_performance(len(features), umap_time, clustering_time)
        
        # Final summary
        total_test_time = umap_time + clustering_time
        print("\n" + "="*70)
        print("GPU PERFORMANCE TEST SUMMARY")
        print("="*70)
        print(f"Test completed successfully!")
        print(f"Tested on: {len(features):,} cells (16 slides)")
        print(f"Total test time: {format_time(total_test_time)}")
        print(f"Peak memory: {get_memory_usage():.1f} GB")
        
        print(f"\nGPU Performance Rating:")
        if total_test_time < 300:  # < 5 minutes
            print("   ★★★ EXCELLENT - Ready for 240 slides!")
        elif total_test_time < 600:  # < 10 minutes
            print("   ★★ GOOD - 240 slides will be manageable")
        else:
            print("   ★ ACCEPTABLE - 240 slides will take longer")
        
        print(f"\nNext steps:")
        print("1. GPU performance validated")
        print("2. Ready for full 240 slides analysis")
        print("3. Run: ./run_pipeline_05_clustering_analysis.sh --run-only")
        
    except Exception as e:
        print(f"\nERROR: Test failed: {e}")
        raise

if __name__ == "__main__":
    main() 