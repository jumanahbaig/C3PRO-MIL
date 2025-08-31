#!/usr/bin/env python3
"""
Simple Global KNN-Leiden Clustering

Aggregates Phase 1 results and performs simple global clustering:
- Load all Phase 1 sampled tiles (or subset in test mode)
- KNN + Leiden clustering (configurable parameters)
- UMAP visualization and statistical analysis
- GPU accelerated processing

Usage:
    python 06_KNNLeiden_clustering_global.py \
        --phase1-dir phase1_results \
        --k-neighbors 40 \
        --resolution 0.3 \
        --gpu-mode
    
    # Test mode (10 slides: 5 cancer + 5 no-cancer)
    python 06_KNNLeiden_clustering_global.py \
        --phase1-dir phase1_results \
        --test-mode \
        --output-dir test_clustering_results
    
    # With Harmony batch correction
    python 06_KNNLeiden_clustering_global.py \
        --phase1-dir phase1_results \
        --harmony \
        --gpu-mode
"""

import numpy as np
import pandas as pd
import sys
import time
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
import traceback
import os
import gc
from collections import defaultdict
warnings.filterwarnings("ignore")

# Core ML libraries
try:
    import scanpy as sc
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors
    SCANPY_AVAILABLE = True
except ImportError as e:
    print(f"Error: {e}")
    print("Install with: pip install scanpy igraph-python leidenalg")
    sys.exit(1)

# UMAP for visualization
try:
    from umap import UMAP
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("Warning: UMAP not available")

# GPU acceleration (optional)
try:
    from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

# GPU Leiden (optional)
try:
    import rapids_singlecell as rsc
    GPU_LEIDEN_AVAILABLE = True
except ImportError:
    GPU_LEIDEN_AVAILABLE = False

# Harmony for batch correction (optional)
try:
    import torch
    from harmony import harmonize
    HARMONY_AVAILABLE = True
except ImportError:
    HARMONY_AVAILABLE = False

# Statistical analysis
try:
    from scipy.stats import fisher_exact
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

class GPUMemoryManager:
    @staticmethod
    def cleanup_gpu_memory():
        if GPU_AVAILABLE:
            try:
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
                cp.cuda.runtime.deviceSynchronize()
                gc.collect()
            except:
                pass

def apply_harmony_correction(features, metadata):
    """
    Applique la correction d'effet de lot Harmony en suivant la documentation officielle.
    La fonction attend un array NumPy et gère le transfert GPU automatiquement.
    """
    try:
        from harmony import harmonize
        HARMONY_AVAILABLE = True
    except ImportError:
        HARMONY_AVAILABLE = False

    if not HARMONY_AVAILABLE:
        print("Warning: harmony-pytorch non trouvé - la correction d'effet de lot est ignorée.")
        return features
    
    print("Application de la correction d'effet de lot Harmony...")
    
    try:
        # 1. Préparer les données (aucune conversion en tenseur nécessaire)
        # La fonction attend un array NumPy (cells, features)
        if 'slide_name' not in metadata.columns:
            raise ValueError("La colonne 'slide_name' est requise dans les métadonnées pour Harmony.")
        
        print(f"Correction de {features.shape[0]} tuiles sur {metadata['slide_name'].nunique()} lames...")

        # 2. Lancer la correction
        # On passe directement l'array NumPy. La librairie gère le GPU.
        features_corrected = harmonize(
            features,               # L'array NumPy (cells, features)
            metadata,               # Le DataFrame des métadonnées
            batch_key='slide_name',
            theta = 5,              # <-- Augmenter la force de l'intégration
            max_iter_harmony = 20
        )
        
        print("Correction Harmony terminée.")
        return features_corrected

    except Exception as e:
        import traceback
        print(f"La correction Harmony a échoué avec une exception :")
        print(f"Type d'erreur : {type(e).__name__}")
        print(f"Message d'erreur : {e}")
        print("Traceback complet ci-dessous :")
        traceback.print_exc()
        print("\nReprise de l'analyse avec les données originales non corrigées.")
        return features

def get_slide_diagnostic_from_data(phase1_path, slide_name):
    """Extract diagnostic info from a single slide's data"""
    slide_dir = phase1_path / slide_name
    if not slide_dir.exists():
        return 'unknown'
    
    # Look for cluster data files
    cluster_dirs = [d for d in slide_dir.iterdir() if d.is_dir() and d.name.startswith('cluster_')]
    
    for cluster_dir in cluster_dirs[:1]:  # Just check first cluster for diagnostic info
        cluster_npz = cluster_dir / 'cluster_data.npz'
        if cluster_npz.exists():
            try:
                cluster_data = np.load(cluster_npz, allow_pickle=True)
                cluster_info_raw = cluster_data['sample_info']
                
                if isinstance(cluster_info_raw, np.ndarray):
                    cluster_info = pd.DataFrame(cluster_info_raw.tolist() if cluster_info_raw.ndim > 0 else cluster_info_raw.item())
                else:
                    cluster_info = pd.DataFrame(cluster_info_raw)
                
                # Look for diagnostic information - prioritize 'diagnostic' column
                if 'diagnostic' in cluster_info.columns:
                    diagnostic_values = cluster_info['diagnostic'].dropna()
                    if len(diagnostic_values) > 0:
                        diagnostic_str = str(diagnostic_values.iloc[0]).lower()
                        print(f"Debug: Found diagnostic '{diagnostic_str}' in {slide_name}")
                        
                        # Check for cancer patterns
                        if 'cancer' in diagnostic_str:
                            if any(pattern in diagnostic_str for pattern in ['nocancer', 'no_cancer', 'no-cancer']):
                                return 'no_cancer'
                            else:
                                return 'cancer'
                
                # Fallback: check diagnostic_category column
                if 'diagnostic_category' in cluster_info.columns:
                    diagnostic_values = cluster_info['diagnostic_category'].dropna()
                    if len(diagnostic_values) > 0:
                        diagnostic_str = str(diagnostic_values.iloc[0]).lower()
                        print(f"Debug: Found diagnostic_category '{diagnostic_str}' in {slide_name}")
                        
                        if 'cancer' in diagnostic_str:
                            if any(pattern in diagnostic_str for pattern in ['nocancer', 'no_cancer', 'no-cancer']):
                                return 'no_cancer'
                            else:
                                return 'cancer'
                
                # Additional fallback: check other columns that might contain diagnostic info
                for col in cluster_info.columns:
                    col_lower = col.lower()
                    if any(keyword in col_lower for keyword in ['diag', 'label', 'class', 'category']):
                        values = cluster_info[col].dropna()
                        if len(values) > 0:
                            val_str = str(values.iloc[0]).lower()
                            if 'cancer' in val_str:
                                if any(pattern in val_str for pattern in ['nocancer', 'no_cancer', 'no-cancer']):
                                    return 'no_cancer'
                                else:
                                    return 'cancer'
                
            except Exception as e:
                print(f"Warning: Could not read diagnostic info from {slide_name}: {e}")
                continue
    
    return 'unknown'

def select_test_slides(phase1_dir, target_cancer=5, target_no_cancer=5):
    """Select balanced subset of slides for test mode"""
    print(f"Test mode: selecting {target_cancer} cancer + {target_no_cancer} no-cancer slides")
    
    phase1_path = Path(phase1_dir)
    
    # Check for global index
    global_index_file = phase1_path / 'sampled_tiles_index.csv'
    if global_index_file.exists():
        global_tiles_df = pd.read_csv(global_index_file)
        available_slides = global_tiles_df['slide_name'].unique()
        
        # Try to get diagnostic info from global index first
        print("Checking diagnostic info from global index...")
        slide_diagnostics = {}
        
        # Extract diagnostic categories from global index
        diagnostic_categories = extract_diagnostic_from_metadata(global_tiles_df)
        slide_diag_summary = global_tiles_df.groupby('slide_name').apply(
            lambda x: diagnostic_categories[x.index].mode().iloc[0] if len(diagnostic_categories[x.index].mode()) > 0 else 'unknown'
        )
        
        for slide_name in available_slides:
            if slide_name in slide_diag_summary:
                slide_diagnostics[slide_name] = slide_diag_summary[slide_name]
            else:
                slide_diagnostics[slide_name] = 'unknown'
    else:
        # Scan directory structure and read diagnostic info
        available_slides = [d.name for d in phase1_path.iterdir() if d.is_dir()]
        print("Scanning slides for diagnostic information...")
        slide_diagnostics = {}
        
        for slide_name in available_slides[:20]:  # Sample first 20 to avoid long scan
            slide_diagnostics[slide_name] = get_slide_diagnostic_from_data(phase1_path, slide_name)
    
    print(f"Found {len(available_slides)} available slides")
    
    # Categorize slides by diagnostic
    cancer_slides = []
    no_cancer_slides = []
    unknown_slides = []
    
    for slide_name in available_slides:
        diagnostic = slide_diagnostics.get(slide_name, 'unknown')
        if diagnostic == 'cancer':
            cancer_slides.append(slide_name)
        elif diagnostic == 'no_cancer':
            no_cancer_slides.append(slide_name)
        else:
            unknown_slides.append(slide_name)
    
    print(f"Slide categories: {len(cancer_slides)} cancer, {len(no_cancer_slides)} no-cancer, {len(unknown_slides)} unknown")
    
    # If we still don't have enough cancer/no-cancer slides, scan more unknown slides
    if len(cancer_slides) < target_cancer or len(no_cancer_slides) < target_no_cancer:
        print("Insufficient categorized slides, scanning more unknown slides...")
        
        additional_slides_to_scan = unknown_slides[:min(50, len(unknown_slides))]
        for slide_name in additional_slides_to_scan:
            if slide_name not in slide_diagnostics:
                diagnostic = get_slide_diagnostic_from_data(phase1_path, slide_name)
                slide_diagnostics[slide_name] = diagnostic
                
                if diagnostic == 'cancer' and len(cancer_slides) < target_cancer:
                    cancer_slides.append(slide_name)
                    unknown_slides.remove(slide_name)
                elif diagnostic == 'no_cancer' and len(no_cancer_slides) < target_no_cancer:
                    no_cancer_slides.append(slide_name)
                    unknown_slides.remove(slide_name)
                
                # Stop if we have enough
                if len(cancer_slides) >= target_cancer and len(no_cancer_slides) >= target_no_cancer:
                    break
    
    print(f"Final slide categories: {len(cancer_slides)} cancer, {len(no_cancer_slides)} no-cancer, {len(unknown_slides)} unknown")
    
    # Select slides
    selected_cancer = cancer_slides[:target_cancer] if len(cancer_slides) >= target_cancer else cancer_slides
    selected_no_cancer = no_cancer_slides[:target_no_cancer] if len(no_cancer_slides) >= target_no_cancer else no_cancer_slides
    
    # Fill from unknown if needed
    needed_total = target_cancer + target_no_cancer
    selected_total = len(selected_cancer) + len(selected_no_cancer)
    if selected_total < needed_total and unknown_slides:
        additional_needed = min(needed_total - selected_total, len(unknown_slides))
        selected_unknown = unknown_slides[:additional_needed]
    else:
        selected_unknown = []
    
    selected_slides = selected_cancer + selected_no_cancer + selected_unknown
    
    print(f"Selected slides ({len(selected_slides)} total):")
    print(f"  Cancer: {selected_cancer}")
    print(f"  No-cancer: {selected_no_cancer}")
    if selected_unknown:
        print(f"  Unknown: {selected_unknown}")
    
    return selected_slides

def load_phase1_results(phase1_dir, test_mode=False):
    """Load and aggregate all Phase 1 results"""
    if test_mode:
        selected_slides = select_test_slides(phase1_dir)
        print(f"Test mode: Loading Phase 1 results for {len(selected_slides)} selected slides")
    else:
        selected_slides = None
        print(f"Loading all Phase 1 results from {phase1_dir}")
    
    phase1_path = Path(phase1_dir)
    if not phase1_path.exists():
        print(f"Error: Phase 1 directory not found: {phase1_dir}")
        sys.exit(1)
    
    start_time = time.time()
    
    # Try loading global index first
    global_index_file = phase1_path / 'sampled_tiles_index.csv'
    if global_index_file.exists():
        global_tiles_df = pd.read_csv(global_index_file)
        if test_mode:
            # Filter to selected slides
            global_tiles_df = global_tiles_df[global_tiles_df['slide_name'].isin(selected_slides)]
        print(f"Global index found: {len(global_tiles_df):,} tiles")
        return load_tiles_from_index(phase1_path, global_tiles_df)
    else:
        # Fallback: scan directory structure
        return load_tiles_from_directory(phase1_path, selected_slides)

def load_tiles_from_index(phase1_path, global_tiles_df):
    """Load tile features using the global index"""
    
    all_features = []
    all_metadata = []
    
    # Group by slide for efficient loading
    slides_data = global_tiles_df.groupby(['slide_name', 'cluster_id'])
    
    print(f"Processing {len(slides_data)} slide-cluster groups...")
    
    for group_idx, ((slide_name, cluster_id), group_df) in enumerate(slides_data, 1):
        if group_idx % 100 == 0:
            print(f"Progress: {group_idx}/{len(slides_data)} groups")
        
        # Load cluster data
        cluster_dir = phase1_path / slide_name / f"cluster_{cluster_id:03d}"
        cluster_npz = cluster_dir / 'cluster_data.npz'
        
        if cluster_npz.exists():
            try:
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
                
                all_features.append(cluster_features)
                all_metadata.append(cluster_info)
                
            except Exception as e:
                print(f"Warning: Failed to load {cluster_npz}: {e}")
                continue
    
    if all_features:
        combined_features = np.vstack(all_features)
        combined_metadata = pd.concat(all_metadata, ignore_index=True)
        
        print(f"Loaded: {combined_features.shape[0]:,} tiles, {combined_features.shape[1]} features")
        print(f"Unique slides: {combined_metadata['slide_name'].nunique()}")
        
        return combined_features, combined_metadata
    else:
        print(f"Error: No valid features loaded")
        sys.exit(1)

def load_tiles_from_directory(phase1_path, selected_slides=None):
    """Fallback: scan directory structure for tiles"""
    
    all_features = []
    all_metadata = []
    
    # Find all slide directories
    slide_dirs = [d for d in phase1_path.iterdir() if d.is_dir()]
    
    # Filter to selected slides if test mode
    if selected_slides is not None:
        slide_dirs = [d for d in slide_dirs if d.name in selected_slides]
        print(f"Test mode: Processing {len(slide_dirs)} selected slide directories")
    else:
        print(f"Found {len(slide_dirs)} slide directories")
    
    for slide_idx, slide_dir in enumerate(slide_dirs, 1):
        slide_name = slide_dir.name
        print(f"[{slide_idx}/{len(slide_dirs)}] Processing {slide_name}")
        
        # Find cluster directories
        cluster_dirs = [d for d in slide_dir.iterdir() if d.is_dir() and d.name.startswith('cluster_')]
        
        for cluster_dir in cluster_dirs:
            cluster_id = int(cluster_dir.name.split('_')[1])
            cluster_npz = cluster_dir / 'cluster_data.npz'
            
            if cluster_npz.exists():
                try:
                    cluster_data = np.load(cluster_npz, allow_pickle=True)
                    cluster_features = cluster_data['features']
                    cluster_info_raw = cluster_data['sample_info']
                    
                    if isinstance(cluster_info_raw, np.ndarray):
                        cluster_info = pd.DataFrame(cluster_info_raw.tolist() if cluster_info_raw.ndim > 0 else cluster_info_raw.item())
                    else:
                        cluster_info = pd.DataFrame(cluster_info_raw)
                    
                    cluster_info['slide_name'] = slide_name
                    cluster_info['phase1_cluster_id'] = cluster_id
                    
                    all_features.append(cluster_features)
                    all_metadata.append(cluster_info)
                    
                except Exception as e:
                    print(f"Warning: Failed to load {cluster_npz}: {e}")
    
    if all_features:
        combined_features = np.vstack(all_features)
        combined_metadata = pd.concat(all_metadata, ignore_index=True)
        
        print(f"Loaded: {combined_features.shape[0]:,} tiles, {combined_features.shape[1]} features")
        
        return combined_features, combined_metadata
    else:
        print(f"Error: No valid features found")
        sys.exit(1)

def create_global_scanpy_object(features, metadata, k_neighbors, use_gpu=True):
    """Create scanpy AnnData object for global clustering"""
    
    print(f"Creating global clustering object: {len(features):,} tiles")
    
    adata = sc.AnnData(X=features.astype('float32'))
    
    for col in metadata.columns:
        adata.obs[col] = metadata[col].values
    
    # Compute neighbors
    start_time = time.time()
    
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:
            rsc.pp.neighbors(adata, n_neighbors=k_neighbors, metric='euclidean')
            method = "GPU"
        else:
            sc.pp.neighbors(adata, n_neighbors=k_neighbors, method='umap', metric='euclidean', copy=False)
            method = "CPU"
    except Exception:
        sc.pp.neighbors(adata, n_neighbors=k_neighbors, method='umap', metric='euclidean', copy=False)
        method = "CPU"
    
    neighbors_time = time.time() - start_time
    print(f"Neighbors computed in {neighbors_time:.1f}s ({method})")
    
    return adata

def perform_global_leiden_clustering(adata, resolution, use_gpu=True):
    """Perform global Leiden clustering"""
    
    print(f"Global Leiden clustering (resolution={resolution})")
    start_time = time.time()
    
    try:
        if use_gpu and GPU_LEIDEN_AVAILABLE:
            rsc.tl.leiden(adata, resolution=resolution, key_added='global_leiden')
            method = "GPU"
        else:
            sc.tl.leiden(adata, resolution=resolution, key_added='global_leiden', n_iterations=10)
            method = "CPU"
        
        leiden_labels = adata.obs['global_leiden'].astype(int).values
        clustering_time = time.time() - start_time
        
        unique_clusters, counts = np.unique(leiden_labels, return_counts=True)
        n_clusters = len(unique_clusters)
        
        print(f"Clustering completed in {clustering_time:.1f}s ({method})")
        print(f"Clusters found: {n_clusters}")
        print(f"Largest cluster: {max(counts):,} tiles")
        print(f"Smallest cluster: {min(counts):,} tiles")
        
        return leiden_labels, {
            'n_clusters': n_clusters,
            'clustering_time': clustering_time,
            'cluster_sizes': counts.tolist(),
            'method': method,
            'resolution': resolution
        }
        
    except Exception as e:
        print(f"Clustering failed: {e}")
        raise

def create_umap_visualization(adata, global_labels, output_dir):
    """Create UMAP visualization using scanpy method"""
    
    print("Computing UMAP embedding...")
    start_time = time.time()
    
    try:
        # Check if connectivities exist and are properly formatted for UMAP
        if 'connectivities' not in adata.obsp or adata.obsp['connectivities'] is None:
            # Recompute neighbors with standard scanpy method for UMAP compatibility
            print(f"Recomputing neighbors for UMAP visualization...")
            sc.pp.neighbors(adata, n_neighbors=15, method='umap', metric='euclidean', copy=False)
        
        # Use scanpy's UMAP implementation which leverages the neighbor graph
        sc.tl.umap(adata)
        
        umap_time = time.time() - start_time
        print(f"UMAP completed in {umap_time:.1f}s (scanpy)")
        
        # Extract UMAP coordinates
        umap_coords = adata.obsm['X_umap']
        
        # Debug: Check if global_leiden column exists and is properly formatted
        print("Debug UMAP visualization:")
        if 'global_leiden' in adata.obs.columns:
            print(f"global_leiden column exists with {adata.obs['global_leiden'].nunique()} unique values")
            print(f"global_leiden dtype: {adata.obs['global_leiden'].dtype}")
            print(f"Sample values: {adata.obs['global_leiden'].head()}")
        else:
            print("global_leiden column missing! Adding it from global_labels...")
            adata.obs['global_leiden'] = global_labels.astype(str)
        
        # Ensure the cluster labels are categorical for proper coloring
        if 'global_leiden' not in adata.obs.columns or adata.obs['global_leiden'].isna().all():
            print("Adding global_leiden column from provided labels...")
            adata.obs['global_leiden'] = global_labels.astype(str)
        
        # Convert to categorical for scanpy
        adata.obs['global_leiden'] = adata.obs['global_leiden'].astype('category')
        
        # Create plot using scanpy's plotting function
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        sc.pl.umap(adata, color='global_leiden', ax=ax, show=False, frameon=False, size=2)
        ax.set_title(f'Global Clustering UMAP\n{len(np.unique(global_labels))} clusters, {len(global_labels):,} tiles')
        
        plt.tight_layout()
        plot_path = Path(output_dir) / 'global_clustering_umap.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Save coordinates
        coords_df = pd.DataFrame({
            'umap_x': umap_coords[:, 0],
            'umap_y': umap_coords[:, 1],
            'global_cluster_id': global_labels
        })
        coords_df.to_csv(Path(output_dir) / 'umap_coordinates.csv', index=False)
        
        print(f"UMAP visualization saved: {plot_path.name}")
        return umap_coords
        
    except Exception as e:
        print(f"UMAP visualization failed: {e}")
        print("Note: Make sure UMAP is installed: pip install umap-learn")
        return None

def extract_diagnostic_from_metadata(metadata):
    """Extract diagnostic category from metadata"""
    
    # First try 'diagnostic' column as it's the primary source
    if 'diagnostic' in metadata.columns:
        def extract_category(diagnostic):
            if pd.isna(diagnostic):
                return 'unknown'
            diag_str = str(diagnostic).lower()
            if 'cancer' in diag_str:
                if any(pattern in diag_str for pattern in ['nocancer', 'no_cancer', 'no-cancer']):
                    return 'no_cancer'
                else:
                    return 'cancer'
            else:
                return 'unknown'
        return metadata['diagnostic'].apply(extract_category)
    
    # Fallback to diagnostic_category
    elif 'diagnostic_category' in metadata.columns:
        def extract_category(diagnostic):
            if pd.isna(diagnostic):
                return 'unknown'
            diag_str = str(diagnostic).lower()
            if 'cancer' in diag_str:
                if any(pattern in diag_str for pattern in ['nocancer', 'no_cancer', 'no-cancer']):
                    return 'no_cancer'
                else:
                    return 'cancer'
            else:
                return 'unknown'
        return metadata['diagnostic_category'].apply(extract_category)
    
    else:
        return pd.Series(['unknown'] * len(metadata), index=metadata.index)

def perform_diagnostic_analysis(metadata_with_global, global_labels):
    """Perform statistical analysis of cluster-diagnostic associations"""
    
    if not SCIPY_AVAILABLE:
        print("Scipy not available - skipping statistical analysis")
        return None
    
    print("Performing diagnostic analysis...")
    
    # Extract diagnostic categories
    diagnostic_categories = extract_diagnostic_from_metadata(metadata_with_global)
    
    # Filter out unknown
    valid_mask = diagnostic_categories != 'unknown'
    if not valid_mask.any():
        print("No valid diagnostic data found")
        return None
    
    analysis_df = pd.DataFrame({
        'global_cluster_id': global_labels[valid_mask],
        'diagnostic_category': diagnostic_categories[valid_mask]
    })
    
    print(f"Analyzing {len(analysis_df)} tiles across {analysis_df['global_cluster_id'].nunique()} clusters")
    
    # Fisher's exact test for each cluster
    test_results = []
    unique_clusters = sorted(analysis_df['global_cluster_id'].unique())
    
    for cluster_id in unique_clusters:
        cluster_mask = analysis_df['global_cluster_id'] == cluster_id
        
        # 2x2 contingency table
        cluster_cancer = sum((cluster_mask) & (analysis_df['diagnostic_category'] == 'cancer'))
        cluster_no_cancer = sum((cluster_mask) & (analysis_df['diagnostic_category'] == 'no_cancer'))
        other_cancer = sum((~cluster_mask) & (analysis_df['diagnostic_category'] == 'cancer'))
        other_no_cancer = sum((~cluster_mask) & (analysis_df['diagnostic_category'] == 'no_cancer'))
        
        if cluster_cancer + cluster_no_cancer > 0 and other_cancer + other_no_cancer > 0:
            try:
                odds_ratio, p_fisher = fisher_exact([[cluster_cancer, cluster_no_cancer],
                                                   [other_cancer, other_no_cancer]])
                
                cluster_cancer_prop = cluster_cancer / (cluster_cancer + cluster_no_cancer)
                overall_cancer_prop = (cluster_cancer + other_cancer) / len(analysis_df)
                
                enriched_in = 'cancer' if cluster_cancer_prop > overall_cancer_prop else 'no_cancer'
                
                test_result = {
                    'global_cluster_id': cluster_id,
                    'cluster_cancer': cluster_cancer,
                    'cluster_no_cancer': cluster_no_cancer,
                    'cluster_total': cluster_cancer + cluster_no_cancer,
                    'cluster_cancer_prop': cluster_cancer_prop,
                    'odds_ratio': odds_ratio,
                    'p_fisher': p_fisher,
                    'enriched_in': enriched_in,
                    'significant': p_fisher < 0.05
                }
                
                test_results.append(test_result)
                
            except Exception as e:
                print(f"Failed to test cluster {cluster_id}: {e}")
    
    if test_results:
        test_df = pd.DataFrame(test_results)
        
        # Bonferroni correction
        bonferroni_alpha = 0.05 / len(test_df)
        test_df['significant_bonferroni'] = test_df['p_fisher'] < bonferroni_alpha
        
        n_significant = test_df['significant'].sum()
        n_significant_bonferroni = test_df['significant_bonferroni'].sum()
        
        print(f"Significant clusters (p < 0.05): {n_significant}/{len(test_df)}")
        print(f"Significant after Bonferroni: {n_significant_bonferroni}/{len(test_df)}")
        
        return test_df
    else:
        print("No valid statistical tests performed")
        return None

def create_diagnostic_visualization(adata, global_labels, metadata_with_global, test_results, output_dir):
    """Create diagnostic distribution visualization using scanpy method"""
    
    if 'X_umap' not in adata.obsm:
        print("No UMAP coordinates in adata - skipping diagnostic visualization")
        return
    
    print("Creating diagnostic visualization...")
    
    # Extract diagnostic categories
    diagnostic_categories = extract_diagnostic_from_metadata(metadata_with_global)
    
    # Debug: Print diagnostic distribution
    print("Diagnostic distribution:")
    print(diagnostic_categories.value_counts())
    print(f"Unique values: {diagnostic_categories.unique()}")
    
    # Add diagnostic information to adata
    adata.obs['diagnostic_category'] = diagnostic_categories.values
    
    # Create a numeric representation for heatmap visualization
    # 0 = unknown, 1 = no_cancer, 2 = cancer
    diagnostic_numeric = diagnostic_categories.map({
        'unknown': 0,
        'no_cancer': 1, 
        'cancer': 2
    }).fillna(0)
    adata.obs['diagnostic_numeric'] = diagnostic_numeric.values
    
    # Debug: Print numeric distribution
    print("Numeric diagnostic distribution:")
    print(pd.Series(diagnostic_numeric).value_counts().sort_index())
    
    # Create custom color palette for categories (cancer=red, no_cancer=blue, unknown=gray)
    # Note: scanpy orders categories alphabetically, so we need to match that order
    unique_categories = sorted(diagnostic_categories.unique())
    print(f"Category order (alphabetical): {unique_categories}")
    
    category_colors = {}
    palette_colors = []
    for cat in unique_categories:
        if cat == 'cancer':
            category_colors[cat] = '#d62728'  # Red
            palette_colors.append('#d62728')
        elif cat == 'no_cancer':
            category_colors[cat] = '#1f77b4'  # Blue  
            palette_colors.append('#1f77b4')
        else:  # unknown
            category_colors[cat] = '#808080'  # Gray
            palette_colors.append('#808080')
    
    # Create the main diagnostic visualization using scanpy
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Left plot: Categorical coloring (cancer=red, no_cancer=blue)
    sc.pl.umap(adata, color='diagnostic_category', ax=ax1, show=False, frameon=False, 
               size=1, alpha=0.7, palette=palette_colors)
    ax1.set_title('Global Clustering: Diagnostic Categories', fontsize=14)
    
    # Right plot: Heatmap intensity (blue to red gradient)
    # Use a custom colormap that clearly shows the gradient
    sc.pl.umap(adata, color='diagnostic_numeric', ax=ax2, show=False, frameon=False,
               size=1, alpha=0.8, cmap='RdYlBu_r', vmin=0, vmax=2)
    ax2.set_title('Global Clustering: Diagnostic Intensity\n(Blue = No Cancer, Red = Cancer)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'diagnostic_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also create a high-resolution version with even smaller points
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    sc.pl.umap(adata, color='diagnostic_numeric', ax=ax, show=False, frameon=False,
               size=0.5, alpha=0.9, cmap='RdYlBu_r', vmin=0, vmax=2)
    ax.set_title('Global Clustering: High-Resolution Diagnostic Heatmap\n(Blue = No Cancer, Yellow = Unknown, Red = Cancer)', fontsize=16)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'diagnostic_heatmap_highres.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Volcano plot if statistical results available
    if test_results is not None and len(test_results) > 0:
        plt.figure(figsize=(10, 8))
        
        valid_data = test_results[
            (test_results['odds_ratio'].notna()) & 
            (test_results['odds_ratio'] > 0) & 
            (test_results['odds_ratio'] != np.inf)
        ].copy()
        
        if len(valid_data) > 0:
            x_values = np.log2(valid_data['odds_ratio'])
            y_values = -np.log10(valid_data['p_fisher'].clip(lower=1e-300))
            
            # Color by significance and enrichment
            colors = []
            for _, row in valid_data.iterrows():
                if row['significant']:
                    if row['enriched_in'] == 'cancer':
                        colors.append('#d62728')  # Red for cancer enriched
                    else:
                        colors.append('#1f77b4')  # Blue for no cancer enriched
                else:
                    colors.append('#808080')  # Gray for non-significant
            
            plt.scatter(x_values, y_values, c=colors, s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
            
            # Significance threshold
            plt.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            
            plt.xlabel('log2(Odds Ratio)\n← No Cancer enriched | Cancer enriched →')
            plt.ylabel('-log10(p-value)')
            plt.title('Volcano Plot: Cluster-Diagnostic Associations')
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            plt.tight_layout()
            plt.savefig(Path(output_dir) / 'volcano_plot.png', dpi=150, bbox_inches='tight')
            plt.close()
            
            print("Diagnostic visualization saved")

def analyze_slide_diversity(metadata_with_global, global_labels):
    """Simple slide diversity analysis to detect batch effects"""
    
    print("Analyzing slide diversity within clusters...")
    
    unique_clusters = np.unique(global_labels)
    diversity_results = []
    
    for cluster_id in unique_clusters:
        cluster_mask = global_labels == cluster_id
        cluster_slides = metadata_with_global[cluster_mask]['slide_name']
        
        total_tiles = len(cluster_slides)
        unique_slides = cluster_slides.nunique()
        slide_counts = cluster_slides.value_counts()
        
        # Simple metrics
        dominant_slide_prop = slide_counts.iloc[0] / total_tiles if len(slide_counts) > 0 else 0
        is_mono_slide = unique_slides == 1
        is_dominated = dominant_slide_prop > 0.8
        
        diversity_results.append({
            'cluster_id': int(cluster_id),
            'total_tiles': int(total_tiles),
            'unique_slides': int(unique_slides),
            'dominant_slide_prop': float(dominant_slide_prop),
            'mono_slide': bool(is_mono_slide),
            'dominated': bool(is_dominated),
            'batch_effect_risk': bool(is_mono_slide or is_dominated)
        })
    
    diversity_df = pd.DataFrame(diversity_results)
    
    # Summary
    mono_clusters = diversity_df['mono_slide'].sum()
    dominated_clusters = diversity_df['dominated'].sum()
    batch_risk_clusters = diversity_df['batch_effect_risk'].sum()
    
    print(f"Slide diversity results:")
    print(f"  • Mono-slide clusters: {mono_clusters}/{len(diversity_df)} ({mono_clusters/len(diversity_df)*100:.1f}%)")
    print(f"  • Dominated clusters (>80%): {dominated_clusters}/{len(diversity_df)} ({dominated_clusters/len(diversity_df)*100:.1f}%)")
    print(f"  • Batch effect risk: {batch_risk_clusters}/{len(diversity_df)} ({batch_risk_clusters/len(diversity_df)*100:.1f}%)")
    
    return diversity_df

def create_cluster_mapping(metadata_with_global):
    """Create local → global cluster mapping"""
    
    print("Creating cluster mapping...")
    
    mapping_records = []
    
    # Group by slide and phase1 cluster
    groups = metadata_with_global.groupby(['slide_name', 'phase1_cluster_id'])
    
    for (slide_name, phase1_cluster_id), group in groups:
        global_assignments = group['global_cluster_id'].values
        unique_global, counts = np.unique(global_assignments, return_counts=True)
        
        # Primary global cluster (most common assignment)
        primary_global_cluster = unique_global[np.argmax(counts)]
        primary_count = max(counts)
        total_tiles = len(group)
        
        confidence = primary_count / total_tiles
        
        mapping_record = {
            'slide_name': slide_name,
            'phase1_cluster_id': phase1_cluster_id,
            'primary_global_cluster_id': primary_global_cluster,
            'assignment_confidence': confidence,
            'total_tiles_in_phase1_cluster': total_tiles,
            'tiles_in_primary_global_cluster': primary_count
        }
        
        mapping_records.append(mapping_record)
    
    mapping_df = pd.DataFrame(mapping_records)
    
    print(f"Cluster mapping created: {len(mapping_df)} local clusters mapped")
    print(f"Average assignment confidence: {mapping_df['assignment_confidence'].mean():.3f}")
    
    return mapping_df

def save_global_results(features, metadata_with_global, global_labels, clustering_metrics, 
                       mapping_df, test_results, diversity_df, args, total_time, output_dir):
    """Save global clustering results"""
    
    print("Saving global results...")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Main results CSV
    results_df = metadata_with_global.copy()
    results_df['global_cluster_id'] = global_labels
    results_df.to_csv(output_path / 'final_clusters.csv', index=False)
    
    # Cluster mapping
    mapping_df.to_csv(output_path / 'cluster_mapping.csv', index=False)
    
    # Cluster centers and statistics
    cluster_stats = []
    for cluster_id in np.unique(global_labels):
        cluster_mask = global_labels == cluster_id
        cluster_size = np.sum(cluster_mask)
        
        cluster_stats.append({
            'global_cluster_id': int(cluster_id),
            'cluster_size': int(cluster_size),
            'percentage': float(cluster_size / len(global_labels) * 100)
        })
    
    cluster_stats_df = pd.DataFrame(cluster_stats)
    cluster_stats_df.to_csv(output_path / 'cluster_statistics.csv', index=False)
    
    # Statistical results
    if test_results is not None:
        test_results.to_csv(output_path / 'diagnostic_associations.csv', index=False)
    
    # Slide diversity results
    if diversity_df is not None:
        diversity_df.to_csv(output_path / 'slide_diversity.csv', index=False)
    
    # Comprehensive metadata
    metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'total_processing_time': total_time,
        'parameters': {
            'k_neighbors': args.k_neighbors,
            'resolution': args.resolution,
            'gpu_mode': args.gpu_mode,
            'phase1_dir': args.phase1_dir
        },
        'data_summary': {
            'total_tiles_processed': len(features),
            'feature_dimensions': features.shape[1],
            'unique_slides': metadata_with_global['slide_name'].nunique(),
            'global_clusters_found': len(np.unique(global_labels))
        },
        'clustering_metrics': clustering_metrics
    }
    
    with open(output_path / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("Global results saved successfully!")
    print(f"Main files:")
    print(f"  • final_clusters.csv - Complete results")
    print(f"  • cluster_mapping.csv - Local → global mapping")
    print(f"  • cluster_statistics.csv - Cluster sizes and stats")
    print(f"  • umap_coordinates.csv - UMAP coordinates")
    print(f"  • diagnostic_associations.csv - Statistical analysis")
    print(f"  • slide_diversity.csv - Batch effect analysis")

def main():
    parser = argparse.ArgumentParser(description="Simple Global KNN-Leiden Clustering")
    
    parser.add_argument('--phase1-dir', required=True, help='Phase 1 results directory')
    parser.add_argument('--k-neighbors', type=int, default=40, help='KNN neighbors (default: 40)')
    parser.add_argument('--resolution', type=float, default=0.3, help='Leiden resolution (default: 0.3)')
    parser.add_argument('--output-dir', default='global_clustering_results', help='Output directory')
    parser.add_argument('--gpu-mode', action='store_true', help='Enable GPU acceleration')
    parser.add_argument('--test-mode', action='store_true', help='Test mode: process only 10 slides (5 cancer + 5 no-cancer)')
    parser.add_argument('--harmony', action='store_true', help='Apply Harmony batch correction')
    
    args = parser.parse_args()
    
    print("Simple Global KNN-Leiden Clustering")
    print(f"Phase 1 directory: {args.phase1_dir}")
    print(f"K neighbors: {args.k_neighbors}")
    print(f"Resolution: {args.resolution}")
    print(f"Output directory: {args.output_dir}")
    print(f"GPU mode: {args.gpu_mode}")
    print(f"Test mode: {args.test_mode}")
    print(f"Harmony correction: {args.harmony}")
    
    total_start_time = time.time()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load Phase 1 results
    features, metadata = load_phase1_results(args.phase1_dir, test_mode=args.test_mode)
    
    # Step 2: Apply Harmony batch correction (optional)
    if args.harmony:
        features = apply_harmony_correction(features, metadata)
    
    # Step 3: Create global scanpy object and perform clustering
    adata = create_global_scanpy_object(features, metadata, args.k_neighbors, use_gpu=args.gpu_mode)
    global_labels, clustering_metrics = perform_global_leiden_clustering(adata, args.resolution, use_gpu=args.gpu_mode)
    
    # Add global labels to metadata
    metadata_with_global = metadata.copy()
    metadata_with_global['global_cluster_id'] = global_labels
    
    # Step 4: Create UMAP visualization
    umap_coords = create_umap_visualization(adata, global_labels, output_dir)
    
    # Step 5: Perform diagnostic analysis
    test_results = perform_diagnostic_analysis(metadata_with_global, global_labels)
    
    # Step 6: Create diagnostic visualization
    create_diagnostic_visualization(adata, global_labels, metadata_with_global, test_results, output_dir)
    
    # Step 7: Analyze slide diversity (batch effects)
    diversity_df = analyze_slide_diversity(metadata_with_global, global_labels)
    
    # Step 8: Create cluster mapping
    mapping_df = create_cluster_mapping(metadata_with_global)
    
    # Step 9: Save results
    total_time = time.time() - total_start_time
    save_global_results(
        features, metadata_with_global, global_labels, clustering_metrics,
        mapping_df, test_results, diversity_df, args, total_time, output_dir
    )
    
    print("\nGlobal clustering completed!")
    print(f"Total tiles processed: {len(features):,}")
    print(f"Global clusters found: {len(np.unique(global_labels)):,}")
    print(f"Processing time: {total_time/60:.1f} minutes")
    print(f"Results saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
