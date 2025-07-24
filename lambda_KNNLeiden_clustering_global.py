#!/usr/bin/env python3
"""
Phase 2: Global KNN + Leiden Clustering - Hierarchical Pipeline
Consolidation of Phase 1 results into global "Map Ultime" structure

This script aggregates representative tiles from Phase 1 per-slide clustering
and performs global KNN + Leiden clustering for biological consolidation.

Usage:
    python lambda_KNNLeiden_clustering_global.py \
        --phase1-dir phase1_results \
        --k-neighbors 40 \
        --leiden-resolution 1.0 \
        --output-dir global_clustering_results \
        --create-map-structure \
        --gpu-mode

Key Features:
    - Aggregates all Phase 1 sampled tiles (~100K tiles expected)
    - Global KNN graph construction (K=40 for consolidation)
    - Leiden clustering on representative tiles
    - Creates "Map Ultime" structure for David Knapp integration
    - Traceability: local_cluster → global_cluster mapping
    - GPU acceleration with CPU fallback
    - Remapping API for new tile assignment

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
import shutil
warnings.filterwarnings("ignore")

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
    print("⚠️  Scipy not available - statistical tests will be limited")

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

def load_phase1_results(phase1_dir):
    """Load and aggregate all Phase 1 results"""
    print(f"📂 Loading Phase 1 results from {phase1_dir}")
    
    phase1_path = Path(phase1_dir)
    if not phase1_path.exists():
        print(f"❌ Phase 1 directory not found: {phase1_dir}")
        sys.exit(1)
    
    start_time = time.time()
    
    # Load global metadata
    metadata_file = phase1_path / 'phase1_metadata.json'
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            phase1_metadata = json.load(f)
        print(f"   ✅ Phase 1 metadata loaded")
        print(f"   📊 Processed slides: {phase1_metadata['results_summary']['successful_slides']}")
        print(f"   📊 Total clusters found: {phase1_metadata['results_summary']['total_clusters_found']}")
        print(f"   📊 Sampled tiles: {phase1_metadata['results_summary']['total_sampled_tiles']}")
    else:
        print(f"   ⚠️  No Phase 1 metadata found")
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
            print(f"      Progress: {group_idx}/{total_groups} groups processed")
        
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

def create_global_scanpy_object(features, metadata, k_neighbors, use_gpu=True):
    """Create scanpy object for global clustering using standard neighbors computation"""
    print(f"\n🧬 Creating Global Scanpy Object")
    print(f"   📊 Tiles: {len(features):,}")
    print(f"   📊 Features: {features.shape[1]}")
    
    # Create AnnData object
    adata = sc.AnnData(X=features.astype('float32'))
    
    # Add metadata as observations
    for col in metadata.columns:
        adata.obs[col] = metadata[col].values
    
    print(f"   ✅ Global scanpy object created")
    
    # Compute neighbors using scanpy/rapids (proper way)
    print(f"   🔗 Computing global neighbors graph (K={k_neighbors})...")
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
        print(f"   ✅ Global neighbors computed in {neighbors_time:.1f}s ({method})")
        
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

def perform_global_leiden_clustering(adata, resolution=1.0, use_gpu=True):
    """Perform global Leiden clustering"""
    print(f"\n🎯 Global Leiden Clustering (resolution={resolution})")
    print(f"   📊 Processing {adata.n_obs:,} tiles")
    
    start_time = time.time()
    
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:
            print(f"   🚀 Using GPU Leiden clustering...")
            rsc.tl.leiden(adata, resolution=resolution, key_added='global_leiden')
            leiden_labels = adata.obs['global_leiden'].astype(int).values
            method = "GPU"
        else:
            print(f"   💾 Using CPU Leiden clustering...")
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
        
        print(f"   ✅ Global Leiden clustering completed in {clustering_time:.1f}s ({method})")
        print(f"   📊 Global clusters found: {n_clusters}")
        print(f"   📊 Largest cluster: {max(counts):,} tiles")
        print(f"   📊 Smallest cluster: {min(counts):,} tiles")
        print(f"   📊 Average cluster size: {np.mean(counts):.1f} tiles")
        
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
            'n_clusters': n_clusters,
            'clustering_time': clustering_time,
            'cluster_sizes': counts.tolist(),
            'method': method,
            'resolution': resolution,
            'cluster_distribution': list(zip(unique_clusters.tolist(), counts.tolist()))
        }
        
    except Exception as e:
        print(f"   ❌ Global Leiden clustering failed: {e}")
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
        json.dump(map_structure, f, indent=2)
    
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
        json.dump(cluster_centroids, f)
    
    # Save feature index mapping
    feature_mapping = {
        'tile_id_to_feature_index': {str(k): v for k, v in metadata['global_tile_index'].to_dict().items()},
        'slide_to_tiles': metadata.groupby('slide_name')['global_tile_index'].apply(list).to_dict(),
        'phase1_cluster_to_tiles': {f"{slide}_cluster_{cluster_id}": tiles 
                                   for (slide, cluster_id), tiles in 
                                   metadata.groupby(['slide_name', 'phase1_cluster_id'])['global_tile_index'].apply(list).to_dict().items()}
    }
    
    mapping_file = Path(output_dir) / 'feature_index_mapping.json'
    with open(mapping_file, 'w') as f:
        json.dump(feature_mapping, f)
    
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

def create_visualizations(features, global_labels, metadata, output_dir):
    """Create comprehensive visualizations"""
    if not VISUALIZATION_AVAILABLE:
        print(f"\n⚠️  Visualization libraries not available - skipping")
        return
    
    print(f"\n🎨 Creating Visualizations")
    
    # Sample for visualization if too large
    max_points = 50000
    if len(features) > max_points:
        print(f"   📊 Sampling {max_points:,} points for visualization")
        # Fix random seed for reproducible visualization
        np.random.seed(42)
        indices = np.random.choice(len(features), max_points, replace=False)
        viz_features = features[indices]
        viz_labels = global_labels[indices]
        viz_metadata = metadata.iloc[indices]
    else:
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
    
    if UMAP_AVAILABLE and len(viz_features) > 1000:
        print(f"   Using UMAP for 2D projection...")
        reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        embedding_2d = reducer.fit_transform(viz_features)
        method = "UMAP"
    else:
        print(f"   Using t-SNE for 2D projection...")
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(viz_features)//4))
        embedding_2d = reducer.fit_transform(viz_features)
        method = "t-SNE"
    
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
    
    # Plot 3: Cluster-Diagnostic Heatmap (like cluster_diagnostic_analysis)
    ax3 = axes[1, 0]
    if test_results_df is not None and len(test_results_df) > 0:
        # Create heatmap data matrix: clusters x diagnostics with association strength
        cluster_ids = sorted(test_results_df['global_cluster_id'].unique())
        
        # Calculate cluster proportions per diagnosis (like cluster_diagnostic_analysis.py)
        # For each diagnostic: what proportion of that diagnostic's tiles are in each cluster
        
        # Create analysis dataframe for this visualization scope
        viz_analysis_df = pd.DataFrame({
            'global_cluster_id': viz_labels,
            'diagnostic_category': diagnostic_categories
        })
        viz_analysis_df = viz_analysis_df[viz_analysis_df['diagnostic_category'] != 'unknown'].copy()
        
        # Normalize diagnostic categories
        viz_analysis_df['diagnostic_normalized'] = viz_analysis_df['diagnostic_category'].str.lower()
        viz_analysis_df['diagnostic_normalized'] = viz_analysis_df['diagnostic_normalized'].replace({
            'cancer': 'cancer',
            'nocancer': 'no_cancer',
            'no_cancer': 'no_cancer'
        })
        
        # Count total tiles per diagnostic
        cancer_total = len(viz_analysis_df[viz_analysis_df['diagnostic_normalized'] == 'cancer'])
        no_cancer_total = len(viz_analysis_df[viz_analysis_df['diagnostic_normalized'] == 'no_cancer'])
        
        heatmap_data = []
        cluster_labels = []
        
        for cluster_id in cluster_ids:
            cluster_row = test_results_df[test_results_df['global_cluster_id'] == cluster_id]
            if len(cluster_row) > 0:
                row = cluster_row.iloc[0]
                
                # Calculate what proportion of each diagnostic is in this cluster
                cancer_in_cluster = row['cluster_cancer']
                no_cancer_in_cluster = row['cluster_no_cancer']
                
                cancer_proportion = cancer_in_cluster / cancer_total if cancer_total > 0 else 0
                no_cancer_proportion = no_cancer_in_cluster / no_cancer_total if no_cancer_total > 0 else 0
                
                heatmap_data.append([cancer_proportion, no_cancer_proportion])
                cluster_labels.append(f"C{cluster_id}")
        
        if len(heatmap_data) > 0:
            heatmap_matrix = np.array(heatmap_data)
            
            # Sort by significance first, then by proportion variance (most polarized clusters)
            # Calculate variance of proportions for each cluster (high variance = more polarized)
            proportion_variances = np.var(heatmap_matrix, axis=1)
            
            # Get significance info for sorting
            significance_scores = []
            for cluster_id in cluster_ids:
                cluster_row = test_results_df[test_results_df['global_cluster_id'] == cluster_id]
                if len(cluster_row) > 0:
                    row = cluster_row.iloc[0]
                    # Higher score for more significant + more polarized
                    sig_score = (1 if row['significant_fisher'] else 0) * 1000 + proportion_variances[len(significance_scores)]
                    significance_scores.append(sig_score)
                else:
                    significance_scores.append(0)
            
            # Take top 20 most significant and polarized clusters
            top_indices = np.argsort(significance_scores)[-20:]
            
            heatmap_matrix_top = heatmap_matrix[top_indices]
            cluster_labels_top = [cluster_labels[i] for i in top_indices]
            
            # Create heatmap with proportion colorscale
            im = ax3.imshow(heatmap_matrix_top, cmap='YlOrRd', aspect='auto', 
                           vmin=0, vmax=1)  # Proportions from 0 to 1
            
            # Set ticks and labels
            ax3.set_xticks([0, 1])
            ax3.set_xticklabels(['Cancer', 'No Cancer'])
            ax3.set_yticks(range(len(cluster_labels_top)))
            ax3.set_yticklabels(cluster_labels_top)
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax3, shrink=0.8)
            cbar.set_label('Proportion of Diagnostic\nin Cluster')
            
            # Add text annotations for all proportions
            for i in range(len(cluster_labels_top)):
                for j in range(2):
                    value = heatmap_matrix_top[i, j]
                    # Show percentage (only if > 1% to avoid clutter)
                    if value > 0.01:
                        percentage = value * 100
                        color = 'white' if value > 0.05 else 'black'
                        ax3.text(j, i, f'{percentage:.1f}%', ha='center', va='center', 
                               color=color, fontsize=7, fontweight='bold')
            
            ax3.set_title('Cluster Proportions per Diagnosis')
            ax3.set_xlabel('Diagnostic Category')
            ax3.set_ylabel('Global Clusters')
        else:
            ax3.text(0.5, 0.5, 'No data available\nfor heatmap', 
                    ha='center', va='center', transform=ax3.transAxes, fontsize=12)
            ax3.set_title('Cluster-Diagnostic Associations')
    else:
        ax3.text(0.5, 0.5, 'Statistical analysis\nnot available\n(insufficient data)', 
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Cluster-Diagnostic Associations')
    
    # Plot 4: UMAP with Association Strength Heatmap
    ax4 = axes[1, 1]
    if test_results_df is not None and len(test_results_df) > 0:
        # Create cluster to association strength mapping
        cluster_to_strength = {}
        cluster_to_enrichment = {}
        
        for _, row in test_results_df.iterrows():
            cluster_id = row['global_cluster_id']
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
        json.dump(centroids_data, f)
    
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
        json.dump(global_metadata, f, indent=2)
    
    print(f"   ✅ Global results saved successfully!")
    print(f"   📁 Main files:")
    print(f"      • final_clusters.csv - Complete results with global cluster assignments")
    print(f"      • cluster_mapping.csv - Local → global cluster mapping")
    print(f"      • global_cluster_centers.csv - Cluster centroids and sizes")
    print(f"      • metadata.json - Comprehensive analysis metadata")
    print(f"      • map_structure.json - David Knapp integration structure")

def main():
    parser = argparse.ArgumentParser(description="Phase 2: Global KNN + Leiden Clustering")
    parser.add_argument('--phase1-dir', required=True, help='Phase 1 results directory')
    parser.add_argument('--k-neighbors', type=int, default=40, help='Number of KNN neighbors for global clustering (default: 40)')
    parser.add_argument('--leiden-resolution', type=float, default=1.0, help='Leiden resolution (default: 1.0)')
    parser.add_argument('--output-dir', default='global_clustering_results', help='Output directory')
    parser.add_argument('--create-map-structure', action='store_true', help='Create map structure for David Knapp integration')
    parser.add_argument('--gpu-mode', action='store_true', help='Enable GPU acceleration (auto-detect)')
    parser.add_argument('--skip-visualizations', action='store_true', help='Skip visualization generation')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🚀 PHASE 2: GLOBAL KNN + LEIDEN CLUSTERING")
    print("="*70)
    print(f"Phase 1 directory: {args.phase1_dir}")
    print(f"K neighbors: {args.k_neighbors}")
    print(f"Leiden resolution: {args.leiden_resolution}")
    print(f"Output directory: {args.output_dir}")
    print(f"Create map structure: {args.create_map_structure}")
    print(f"GPU mode: {args.gpu_mode}")
    print("="*70)
    
    total_start_time = time.time()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load Phase 1 results
    features, metadata, slide_cluster_mapping, phase1_metadata = load_phase1_results(args.phase1_dir)
    
    # Step 2: Create global scanpy object with neighbors computation
    adata = create_global_scanpy_object(features, metadata, args.k_neighbors, use_gpu=args.gpu_mode)
    
    # Create knn_info for compatibility
    knn_info = {
        'build_time': 0,  # Integrated in scanpy object creation
        'method': 'GPU' if args.gpu_mode and GPU_LEIDEN_AVAILABLE else 'CPU',
        'k_neighbors': args.k_neighbors,
        'n_tiles': len(features)
    }
    
    # Step 3: Global Leiden clustering
    global_labels, clustering_metrics = perform_global_leiden_clustering(
        adata, 
        resolution=args.leiden_resolution,
        use_gpu=args.gpu_mode
    )
    
    # Step 4: Create cluster mapping
    mapping_df, metadata_with_global = create_cluster_mapping(metadata, global_labels, slide_cluster_mapping)
    
    # Step 5: Create map structure (if requested)
    if args.create_map_structure:
        map_structure = create_map_structure(features, knn_info, global_labels, metadata_with_global, output_dir)
    else:
        map_structure = None
    
    # Step 6: Create visualizations
    if not args.skip_visualizations:
        create_visualizations(features, global_labels, metadata_with_global, output_dir)
    
    # Step 7: Save results
    total_time = time.time() - total_start_time
    save_global_results(
        features, metadata_with_global, global_labels, knn_info, clustering_metrics,
        mapping_df, map_structure, args, total_time, output_dir
    )
    
    print("\n" + "="*70)
    print("✅ PHASE 2 COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"📊 Total tiles processed: {len(features):,}")
    print(f"📊 Global clusters found: {len(np.unique(global_labels)):,}")
    print(f"📊 Granularity improvement: {len(np.unique(global_labels))}x vs K=40")
    print(f"⏱️  Total processing time: {total_time/60:.1f} minutes")
    print(f"📁 Results saved to: {args.output_dir}")
    
    # Display diagnostic statistics if available
    if 'diagnostic' in metadata_with_global.columns:
        print(f"\n📊 DIAGNOSTIC STATISTICS:")
        diagnostic_counts = metadata_with_global['diagnostic'].value_counts()
        for diagnostic, count in diagnostic_counts.items():
            if 'diagnostic_category' in metadata_with_global.columns:
                category = metadata_with_global[metadata_with_global['diagnostic'] == diagnostic]['diagnostic_category'].iloc[0]
                slides = metadata_with_global[metadata_with_global['diagnostic'] == diagnostic]['slide_name'].nunique()
                print(f"   {diagnostic} ({category}): {count:,} tiles from {slides} slides")
            else:
                print(f"   {diagnostic}: {count:,} tiles")
        
        # Global cluster distribution per diagnostic
        print(f"\n📊 GLOBAL CLUSTERS PER DIAGNOSTIC:")
        for diagnostic in diagnostic_counts.index:
            diag_mask = metadata_with_global['diagnostic'] == diagnostic
            diag_clusters = len(np.unique(metadata_with_global[diag_mask]['global_cluster_id']))
            print(f"   {diagnostic}: {diag_clusters} unique global clusters")
    
    print("="*70)
    print("\n🎯 HIERARCHICAL PIPELINE COMPLETED!")
    print("Ready for biological analysis and David Knapp integration.")

if __name__ == "__main__":
    main() 