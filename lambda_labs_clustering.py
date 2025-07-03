#!/usr/bin/env python3
"""
Lambda Labs GPU Clustering Script
Optimized for cloud GPU instances - Loads from .npz file and performs clustering

Usage:
    python lambda_labs_clustering.py --npz-file combined_features.npz --k 40
    
Requirements:
    - GPU instance with CUDA + cuML
    - .npz file with 'features' and 'sample_info' keys
"""

import numpy as np
import pandas as pd
import sys
import time
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

# GPU imports
try:
    from cuml.manifold import UMAP as cuUMAP
    from cuml.cluster import KMeans as cuKMeans
    import cupy as cp
    print("✅ cuML GPU libraries loaded successfully")
    GPU_AVAILABLE = True
except ImportError as e:
    print(f"❌ GPU libraries not available: {e}")
    print("Install with: conda install -c rapidsai cuml")
    sys.exit(1)

def validate_gpu():
    """Quick GPU validation"""
    print("🔍 Validating GPU setup...")
    try:
        # Test CUDA
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(f"   ✅ GPU: {result.stdout.strip()}")
        else:
            raise Exception("nvidia-smi failed")
        
        # Test cuML GPU clustering
        print("   🧪 Testing GPU clustering...")
        test_data = cp.random.randn(1000, 50, dtype=cp.float32)
        gpu_kmeans = cuKMeans(n_clusters=5, random_state=42)
        labels = gpu_kmeans.fit_predict(test_data)
        print(f"   ✅ GPU clustering test successful: {len(cp.unique(labels))} clusters")
        
        return True
    except Exception as e:
        print(f"   ❌ GPU validation failed: {e}")
        sys.exit(1)

def load_npz_data(npz_path):
    """Load features and metadata from .npz file"""
    print(f"📂 Loading data from {npz_path}")
    
    if not Path(npz_path).exists():
        print(f"❌ File not found: {npz_path}")
        sys.exit(1)
    
    start_time = time.time()
    
    # Load .npz file
    data = np.load(npz_path, allow_pickle=True)
    
    # Extract features and sample info
    features = data['features']
    sample_info_raw = data['sample_info']
    
    # Convert sample_info back to DataFrame if it's stored as dict records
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
    
    if 'slide_name' in sample_info.columns:
        print(f"   📊 Unique slides: {sample_info['slide_name'].nunique()}")
    
    return features, sample_info

def perform_gpu_umap(features, max_samples=2000000):
    """GPU UMAP dimensionality reduction"""
    print(f"\n🔄 UMAP Dimensionality Reduction (GPU)")
    
    # Sample if dataset too large
    if len(features) > max_samples:
        print(f"   📊 Sampling {max_samples:,} cells from {len(features):,} total")
        indices = np.random.choice(len(features), max_samples, replace=False)
        features_sampled = features[indices]
        print(f"   ✅ Sampled shape: {features_sampled.shape}")
    else:
        features_sampled = features
        indices = np.arange(len(features))
    
    # GPU UMAP
    print(f"   🚀 Running GPU UMAP...")
    start_time = time.time()
    
    umap_reducer = cuUMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=3,
        random_state=42
    )
    
    # Convert to GPU array
    features_gpu = cp.asarray(features_sampled.astype('float32'))
    embedding_gpu = umap_reducer.fit_transform(features_gpu)
    
    # Convert back to CPU
    embedding = cp.asnumpy(embedding_gpu)
    
    # Clean up GPU memory
    del features_gpu, embedding_gpu
    cp.get_default_memory_pool().free_all_blocks()
    
    umap_time = time.time() - start_time
    print(f"   ✅ UMAP completed in {umap_time:.1f}s ({umap_time/60:.1f}min)")
    print(f"   📊 Output shape: {embedding.shape}")
    
    return embedding, indices

def perform_gpu_clustering(embedding, k=40):
    """GPU K-means clustering"""
    print(f"\n🔄 GPU K-means Clustering (k={k})")
    
    start_time = time.time()
    
    # GPU K-means
    print(f"   🚀 Running GPU K-means...")
    gpu_kmeans = cuKMeans(n_clusters=k, random_state=42, n_init=10)
    
    # Convert to GPU array
    embedding_gpu = cp.asarray(embedding.astype('float32'))
    labels_gpu = gpu_kmeans.fit_predict(embedding_gpu)
    
    # Convert results back to CPU
    labels = cp.asnumpy(labels_gpu)
    centers = cp.asnumpy(gpu_kmeans.cluster_centers_)
    
    # Clean up GPU memory
    del embedding_gpu, labels_gpu
    cp.get_default_memory_pool().free_all_blocks()
    
    clustering_time = time.time() - start_time
    
    # Calculate metrics
    silhouette_avg = silhouette_score(embedding, labels)
    unique_clusters, counts = np.unique(labels, return_counts=True)
    
    print(f"   ✅ Clustering completed in {clustering_time:.1f}s")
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
        'cluster_sizes': counts.tolist()
    }

def save_results(features, sample_info, embedding, labels, centers, metrics, output_dir, sampled_indices=None):
    """Save clustering results"""
    print(f"\n💾 Saving results to {output_dir}")
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Prepare results DataFrame
    if sampled_indices is not None:
        # Map sampled results back to full dataset
        print("   📊 Mapping results back to full dataset...")
        full_results = pd.DataFrame({
            'cell_index': range(len(features)),
            'cluster': -1,  # Unassigned
            'umap_x': np.nan,
            'umap_y': np.nan,
            'umap_z': np.nan
        })
        
        # Add sample info if available
        if len(sample_info) == len(features):
            for col in sample_info.columns:
                full_results[col] = sample_info[col].values
        
        # Map sampled results
        for i, original_idx in enumerate(sampled_indices):
            full_results.loc[original_idx, 'cluster'] = labels[i]
            full_results.loc[original_idx, 'umap_x'] = embedding[i, 0]
            full_results.loc[original_idx, 'umap_y'] = embedding[i, 1] 
            full_results.loc[original_idx, 'umap_z'] = embedding[i, 2]
        
        results_df = full_results
    else:
        # Direct mapping
        results_df = sample_info.copy() if len(sample_info) == len(features) else pd.DataFrame()
        results_df['umap_x'] = embedding[:, 0]
        results_df['umap_y'] = embedding[:, 1]
        results_df['umap_z'] = embedding[:, 2]
        results_df['cluster'] = labels
        results_df['cell_index'] = range(len(labels))
    
    # Save files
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
    
    # Save metadata
    metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_cells': len(features),
        'cells_clustered': len(embedding),
        'n_clusters': len(centers),
        'feature_dimensions': features.shape[1],
        'gpu_acceleration': 'cuML',
        **metrics
    }
    
    with open(output_path / 'clustering_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"   ✅ Results saved successfully!")
    print(f"   📁 Files: clustering_results.csv, umap_embedding.csv, cluster_centers.csv, clustering_metadata.json")

def create_visualizations(embedding, labels, output_dir):
    """Create basic visualizations"""
    print(f"\n🎨 Creating visualizations...")
    
    output_path = Path(output_dir)
    
    # 3D scatter plot
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    scatter = ax.scatter(
        embedding[:, 0], embedding[:, 1], embedding[:, 2],
        c=labels, cmap='Spectral', s=1, alpha=0.6
    )
    
    plt.colorbar(scatter, shrink=0.5, aspect=5)
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2') 
    ax.set_zlabel('UMAP 3')
    ax.set_title(f'3D UMAP Clustering Results (k={len(np.unique(labels))})')
    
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
                f'{count}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path / 'cluster_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Visualizations saved: umap_3d_clusters.png, cluster_distribution.png")

def main():
    parser = argparse.ArgumentParser(description="Lambda Labs GPU Clustering")
    parser.add_argument('--npz-file', required=True, help='Path to .npz features file')
    parser.add_argument('--k', type=int, default=40, help='Number of clusters (default: 40)')
    parser.add_argument('--output-dir', default='lambda_clustering_results', help='Output directory')
    parser.add_argument('--max-umap-samples', type=int, default=2000000, help='Max samples for UMAP')
    parser.add_argument('--skip-viz', action='store_true', help='Skip visualizations')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🚀 LAMBDA LABS GPU CLUSTERING")
    print("="*70)
    print(f"NPZ file: {args.npz_file}")
    print(f"Number of clusters: {args.k}")
    print(f"Output directory: {args.output_dir}")
    print(f"Max UMAP samples: {args.max_umap_samples:,}")
    print("="*70)
    
    start_time = time.time()
    
    # 1. Validate GPU
    validate_gpu()
    
    # 2. Load data
    features, sample_info = load_npz_data(args.npz_file)
    
    # 3. UMAP
    embedding, sampled_indices = perform_gpu_umap(features, args.max_umap_samples)
    
    # 4. Clustering
    labels, centers, metrics = perform_gpu_clustering(embedding, args.k)
    
    # 5. Save results
    save_results(features, sample_info, embedding, labels, centers, metrics, 
                args.output_dir, sampled_indices if len(sampled_indices) < len(features) else None)
    
    # 6. Visualizations
    if not args.skip_viz:
        create_visualizations(embedding, labels, args.output_dir)
    
    total_time = time.time() - start_time
    
    print("\n" + "="*70)
    print("✅ CLUSTERING COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"📊 Total processing time: {total_time/60:.1f} minutes")
    print(f"📊 Total cells: {len(features):,}")
    print(f"📊 Cells clustered: {len(embedding):,}")
    print(f"📊 Clusters found: {args.k}")
    print(f"📊 Silhouette score: {metrics['silhouette_score']:.3f}")
    print(f"📁 Results saved to: {args.output_dir}")
    print("="*70)

if __name__ == "__main__":
    main() 