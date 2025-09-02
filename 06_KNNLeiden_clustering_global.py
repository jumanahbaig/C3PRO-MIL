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
import shutil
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

# Plotly for interactive visualization (optional)
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.offline import plot
    import plotly.io as pio
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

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
        # Always recompute neighbors with standard scanpy method for UMAP compatibility
        # This ensures proper connectivities format for UMAP
        print(f"Computing neighbors for UMAP visualization...")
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

def calculate_optimization_metrics(test_results):
    """Calculate optimization metrics for parameter tuning"""
    
    if test_results is None or len(test_results) == 0:
        return {'composite_significance_score': 0.0, 'max_odds_ratio_score': 1.0}
    
    # Metric A: Composite Significance Score
    # Sum of -log10(p_bonferroni) for significant clusters
    significant_clusters = test_results[test_results['significant_bonferroni'] == True]
    if len(significant_clusters) > 0:
        # Clip p-values to avoid log(0) and extreme values
        p_values_clipped = np.clip(significant_clusters['p_fisher'], 1e-300, 1.0)
        composite_score = np.sum(-np.log10(p_values_clipped))
    else:
        composite_score = 0.0
    
    # Metric B: Maximum Odds Ratio Score  
    # Find the strongest association (highest OR for cancer-enriched or 1/OR for no_cancer-enriched)
    max_or_score = 1.0  # Default neutral score
    
    if len(test_results) > 0:
        valid_or = test_results[(test_results['odds_ratio'].notna()) & 
                               (test_results['odds_ratio'] > 0) & 
                               (test_results['odds_ratio'] != np.inf)]
        
        if len(valid_or) > 0:
            cancer_enriched = valid_or[valid_or['enriched_in'] == 'cancer']
            no_cancer_enriched = valid_or[valid_or['enriched_in'] == 'no_cancer']
            
            max_cancer_or = cancer_enriched['odds_ratio'].max() if len(cancer_enriched) > 0 else 1.0
            max_no_cancer_or = (1.0 / no_cancer_enriched['odds_ratio'].min()) if len(no_cancer_enriched) > 0 else 1.0
            
            max_or_score = max(max_cancer_or, max_no_cancer_or)
    
    return {
        'composite_significance_score': float(composite_score),
        'max_odds_ratio_score': float(max_or_score)
    }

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

def create_diagnostic_visualization(adata, global_labels, metadata_with_global, test_results, output_dir, diversity_df=None):
    """Create diagnostic distribution visualization using scanpy method"""
    
    if 'X_umap' not in adata.obsm:
        print("No UMAP coordinates in adata - skipping diagnostic visualization")
        return
    
    print("Creating diagnostic visualization...")
    
    # Filter out mono-slide and dominated clusters if diversity data is available
    valid_cluster_mask = np.ones(len(global_labels), dtype=bool)
    if diversity_df is not None:
        problematic_clusters = diversity_df[
            (diversity_df['mono_slide'] == True) | 
            (diversity_df['dominated'] == True)
        ]['cluster_id'].values
        
        if len(problematic_clusters) > 0:
            print(f"Filtering out {len(problematic_clusters)} mono-slide/dominated clusters from visualization")
            valid_cluster_mask = ~np.isin(global_labels, problematic_clusters)
    
    # Apply filter to data
    filtered_labels = global_labels[valid_cluster_mask]
    filtered_metadata = metadata_with_global[valid_cluster_mask]
    
    # Create filtered adata for visualization
    filtered_adata = adata[valid_cluster_mask].copy()
    
    # Extract diagnostic categories
    diagnostic_categories = extract_diagnostic_from_metadata(filtered_metadata)
    
    # Debug: Print diagnostic distribution
    print("Diagnostic distribution (after filtering):")
    print(diagnostic_categories.value_counts())
    print(f"Unique values: {diagnostic_categories.unique()}")
    print(f"Total tiles after filtering: {len(filtered_labels)}")
    
    # Add diagnostic information to filtered adata
    filtered_adata.obs['diagnostic_category'] = diagnostic_categories.values
    
    # Create a numeric representation for heatmap visualization
    # 0 = unknown, 1 = no_cancer, 2 = cancer
    diagnostic_numeric = diagnostic_categories.map({
        'unknown': 0,
        'no_cancer': 1, 
        'cancer': 2
    }).fillna(0)
    filtered_adata.obs['diagnostic_numeric'] = diagnostic_numeric.values
    
    # Debug: Print numeric distribution
    print("Numeric diagnostic distribution:")
    print(pd.Series(diagnostic_numeric).value_counts().sort_index())
    
    # Create custom color palette for categories with softer, less intense colors
    # Note: scanpy orders categories alphabetically, so we need to match that order
    unique_categories = sorted(diagnostic_categories.unique())
    print(f"Category order (alphabetical): {unique_categories}")
    
    category_colors = {}
    palette_colors = []
    for cat in unique_categories:
        if cat == 'cancer':
            category_colors[cat] = '#c85450'  # Softer red
            palette_colors.append('#c85450')
        elif cat == 'no_cancer':
            category_colors[cat] = '#5a8fc4'  # Softer blue  
            palette_colors.append('#5a8fc4')
        else:  # unknown
            category_colors[cat] = '#999999'  # Softer gray
            palette_colors.append('#999999')
    
    # Create the main diagnostic visualization using scanpy
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Left plot: Categorical coloring (cancer=red, no_cancer=blue)
    sc.pl.umap(filtered_adata, color='diagnostic_category', ax=ax1, show=False, frameon=False, 
               size=1, alpha=0.7, palette=palette_colors)
    ax1.set_title('Global Clustering: Diagnostic Categories\n(Mono-slide and dominated clusters filtered)', fontsize=14)
    
    # Right plot: Heatmap intensity (blue to red gradient)
    # Use a custom colormap that clearly shows the gradient
    sc.pl.umap(filtered_adata, color='diagnostic_numeric', ax=ax2, show=False, frameon=False,
               size=1, alpha=0.8, cmap='RdYlBu_r', vmin=0, vmax=2)
    ax2.set_title('Global Clustering: Diagnostic Intensity\n(Blue = No Cancer, Red = Cancer, filtered)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(Path(output_dir) / 'diagnostic_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also create a high-resolution version with even smaller points
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    sc.pl.umap(filtered_adata, color='diagnostic_numeric', ax=ax, show=False, frameon=False,
               size=0.5, alpha=0.9, cmap='RdYlBu_r', vmin=0, vmax=2)
    ax.set_title('Global Clustering: High-Resolution Diagnostic Heatmap\n(Blue = No Cancer, Yellow = Unknown, Red = Cancer, filtered)', fontsize=16)
    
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
            
            # Color by significance and enrichment (softer colors)
            colors = []
            for _, row in valid_data.iterrows():
                if row['significant']:
                    if row['enriched_in'] == 'cancer':
                        colors.append('#c85450')  # Softer red for cancer enriched
                    else:
                        colors.append('#5a8fc4')  # Softer blue for no cancer enriched
                else:
                    colors.append('#999999')  # Softer gray for non-significant
            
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

def sample_cluster_tiles(phase1_dir, metadata_with_global, global_labels, output_dir, n_samples=20):
    """Sample representative tiles from each cluster for visualization and copy to local directory"""
    
    print(f"Sampling {n_samples} tiles per cluster for visualization...")
    
    # Debug: Print current working directory and paths
    print(f"Debug: Current working directory: {os.getcwd()}")
    print(f"Debug: Phase1 dir: {phase1_dir}")
    print(f"Debug: Output dir: {output_dir}")
    
    phase1_path = Path(phase1_dir)
    output_path = Path(output_dir)
    cluster_samples = {}
    
    # Create tiles directory in output
    tiles_dir = output_path / 'sample_tiles'
    tiles_dir.mkdir(exist_ok=True)
    
    unique_clusters = np.unique(global_labels)
    total_copied = 0
    
    for cluster_id in unique_clusters:
        cluster_mask = global_labels == cluster_id
        cluster_metadata = metadata_with_global[cluster_mask]
        
        # Sample tiles from this cluster
        if len(cluster_metadata) <= n_samples:
            sampled_metadata = cluster_metadata
        else:
            sampled_metadata = cluster_metadata.sample(n=n_samples, random_state=42)
        
        # Create cluster directory
        cluster_dir = tiles_dir / f'cluster_{cluster_id:03d}'
        cluster_dir.mkdir(exist_ok=True)
        
        tile_paths = []
        local_tile_paths = []
        
        for tile_idx, (_, row) in enumerate(sampled_metadata.iterrows()):
            slide_name = row['slide_name']
            
            # Look for tiles in the Cancer/NoCancer directories
            source_tile_path = None
            
            # Check in tiles_Cancer* and tiles_NoCancer* directories
            tiles_dirs = [
                'output/tiles_Cancer100',
                'output/tiles_Cancer200', 
                'output/tiles_Cancer300',
                'output/tiles_NoCancer100',
                'output/tiles_NoCancer200'
            ]
            
            for tiles_base_dir in tiles_dirs:
                slide_tile_dir = Path(tiles_base_dir) / slide_name
                
                # Debug for first tile of first cluster only
                if tile_idx == 0 and cluster_id == unique_clusters[0]:
                    print(f"Debug: Checking {slide_tile_dir} - exists: {slide_tile_dir.exists()}")
                    if slide_tile_dir.exists():
                        possible_files = list(slide_tile_dir.glob('*.jpg')) + list(slide_tile_dir.glob('*.png'))
                        print(f"Debug: Found {len(possible_files)} image files in {slide_tile_dir}")
                
                if slide_tile_dir.exists():
                    # Look for any image file that might correspond to this tile
                    possible_files = list(slide_tile_dir.glob('*.jpg')) + list(slide_tile_dir.glob('*.png'))
                    if possible_files:
                        # Take a tile from this slide for this sample
                        if tile_idx < len(possible_files):
                            source_tile_path = possible_files[tile_idx]
                        else:
                            source_tile_path = possible_files[tile_idx % len(possible_files)]
                        break  # Found tiles, stop searching
            
            # Fallback: check if there's tile info in the metadata
            if source_tile_path is None and 'tile_path' in row:
                potential_path = row['tile_path']
                if isinstance(potential_path, str) and Path(potential_path).exists():
                    source_tile_path = Path(potential_path)
            
            # Copy tile to local directory if found
            local_tile_path = None
            if source_tile_path and source_tile_path.exists():
                try:
                    # Create local filename
                    extension = source_tile_path.suffix
                    local_filename = f'tile_{tile_idx:03d}_{slide_name[:20]}{extension}'
                    local_tile_path = cluster_dir / local_filename
                    
                    # Copy the file
                    shutil.copy2(source_tile_path, local_tile_path)
                    
                    # Store relative path for HTML
                    relative_path = f'sample_tiles/cluster_{cluster_id:03d}/{local_filename}'
                    local_tile_paths.append(relative_path)
                    total_copied += 1
                    
                    # Debug for first successful copy
                    if total_copied == 1:
                        print(f"Debug: First successful copy from {source_tile_path} to {local_tile_path}")
                    
                except Exception as e:
                    print(f"Warning: Could not copy tile {source_tile_path}: {e}")
                    local_tile_paths.append(None)
            else:
                if tile_idx == 0 and cluster_id == unique_clusters[0]:
                    print(f"Debug: No source tile found for {slide_name}")
                local_tile_paths.append(None)
            
            tile_paths.append(str(source_tile_path) if source_tile_path else None)
        
        cluster_samples[int(cluster_id)] = {
            'metadata': sampled_metadata.to_dict('records'),
            'tile_paths': tile_paths,  # Original paths (for reference)
            'local_tile_paths': local_tile_paths,  # Local copied paths (for HTML)
            'sample_count': len(sampled_metadata)
        }
    
    print(f"Sampled tiles for {len(cluster_samples)} clusters")
    print(f"Successfully copied {total_copied} tiles to local directory: {tiles_dir}")
    return cluster_samples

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

def create_interactive_html_visualization(adata, global_labels, metadata_with_global, 
                                        test_results, diversity_df, cluster_samples, output_dir):
    """Create interactive HTML visualization with Plotly UMAP and tile gallery"""
    
    if not PLOTLY_AVAILABLE:
        print("Warning: Plotly not available - skipping interactive HTML generation")
        return
    
    if 'X_umap' not in adata.obsm:
        print("Warning: No UMAP coordinates available - skipping interactive HTML generation")
        return
    
    print("Creating interactive HTML visualization...")
    
    # Filter out mono-slide and dominated clusters if diversity data is available
    valid_cluster_mask = np.ones(len(global_labels), dtype=bool)
    if diversity_df is not None:
        problematic_clusters = diversity_df[
            (diversity_df['mono_slide'] == True) | 
            (diversity_df['dominated'] == True)
        ]['cluster_id'].values
        
        if len(problematic_clusters) > 0:
            print(f"Filtering out {len(problematic_clusters)} mono-slide/dominated clusters from interactive visualization")
            valid_cluster_mask = ~np.isin(global_labels, problematic_clusters)
    
    # Apply filter to data
    filtered_labels = global_labels[valid_cluster_mask]
    filtered_metadata = metadata_with_global[valid_cluster_mask]
    
    # Extract UMAP coordinates (filtered)
    umap_coords = adata.obsm['X_umap'][valid_cluster_mask]
    
    # Intelligent subsampling for performance
    max_points = 100000  # Limit for responsive visualization
    if len(umap_coords) > max_points:
        print(f"Subsampling from {len(umap_coords)} to {max_points} points for performance")
        # Stratified sampling to keep cluster representation
        subsample_indices = []
        unique_clusters = np.unique(filtered_labels)
        points_per_cluster = max(1, max_points // len(unique_clusters))
        
        for cluster_id in unique_clusters:
            cluster_mask = filtered_labels == cluster_id
            cluster_indices = np.where(cluster_mask)[0]
            
            if len(cluster_indices) <= points_per_cluster:
                subsample_indices.extend(cluster_indices)
            else:
                sampled = np.random.choice(cluster_indices, points_per_cluster, replace=False)
                subsample_indices.extend(sampled)
        
        subsample_indices = np.array(subsample_indices)
        umap_coords = umap_coords[subsample_indices]
        filtered_labels = filtered_labels[subsample_indices]
        filtered_metadata = filtered_metadata.iloc[subsample_indices].reset_index(drop=True)
    
    # Extract diagnostic categories
    diagnostic_categories = extract_diagnostic_from_metadata(filtered_metadata)
    
    # Prepare data for Plotly
    plot_data = pd.DataFrame({
        'umap_x': umap_coords[:, 0],
        'umap_y': umap_coords[:, 1],
        'cluster_id': filtered_labels,
        'diagnostic': diagnostic_categories.values,
        'slide_name': filtered_metadata['slide_name'].values
    })
    
    # Add statistical information to each point
    if test_results is not None:
        test_dict = test_results.set_index('global_cluster_id').to_dict('index')
        plot_data['p_fisher'] = plot_data['cluster_id'].map(lambda x: test_dict.get(x, {}).get('p_fisher', 'N/A'))
        plot_data['odds_ratio'] = plot_data['cluster_id'].map(lambda x: test_dict.get(x, {}).get('odds_ratio', 'N/A'))
        plot_data['enriched_in'] = plot_data['cluster_id'].map(lambda x: test_dict.get(x, {}).get('enriched_in', 'N/A'))
        plot_data['significant_bonferroni'] = plot_data['cluster_id'].map(lambda x: test_dict.get(x, {}).get('significant_bonferroni', False))
    else:
        plot_data['p_fisher'] = 'N/A'
        plot_data['odds_ratio'] = 'N/A'
        plot_data['enriched_in'] = 'N/A'
        plot_data['significant_bonferroni'] = False
    
    # Create color mapping based on diagnostic categories (softer colors)
    color_map = {'cancer': '#c85450', 'no_cancer': '#5a8fc4', 'unknown': '#999999'}
    plot_data['color'] = plot_data['diagnostic'].map(color_map)
    
    # Prepare data for Canvas visualization (much lighter than Plotly)
    canvas_data = {
        'points': [],
        'bounds': {
            'min_x': float(plot_data['umap_x'].min()),
            'max_x': float(plot_data['umap_x'].max()),
            'min_y': float(plot_data['umap_y'].min()),
            'max_y': float(plot_data['umap_y'].max())
        },
        'colors': color_map
    }
    
    # Convert data to simple format for Canvas
    for _, row in plot_data.iterrows():
        point = {
            'x': float(row['umap_x']),
            'y': float(row['umap_y']),
            'cluster_id': int(row['cluster_id']),
            'diagnostic': str(row['diagnostic']),
            'color': str(row['color']),
            'slide_name': str(row['slide_name']),
            'p_fisher': str(row['p_fisher']),
            'odds_ratio': str(row['odds_ratio']),
            'enriched_in': str(row['enriched_in']),
            'significant_bonferroni': bool(row['significant_bonferroni'])
        }
        canvas_data['points'].append(point)
    
    # Generate HTML with embedded data and JavaScript
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Interactive Clustering Analysis</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            padding: 20px;
        }}
        .plot-container {{
            position: relative;
            width: 100%;
            height: 700px;
            margin-bottom: 30px;
            border: 1px solid #ddd;
            border-radius: 8px;
            overflow: hidden;
        }}
        #umap-canvas {{
            cursor: crosshair;
            display: block;
        }}
        .legend {{
            position: absolute;
            top: 10px;
            right: 10px;
            background: rgba(255,255,255,0.9);
            border: 1px solid #ddd;
            border-radius: 5px;
            padding: 10px;
            font-size: 12px;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            margin-bottom: 5px;
        }}
        .legend-color {{
            width: 12px;
            height: 12px;
            border-radius: 50%;
            margin-right: 8px;
        }}
        .tooltip {{
            position: absolute;
            background: rgba(0,0,0,0.8);
            color: white;
            padding: 8px;
            border-radius: 4px;
            font-size: 12px;
            pointer-events: none;
            z-index: 1000;
            display: none;
        }}
        .info-panel {{
            display: none;
            border: 2px solid #ddd;
            border-radius: 10px;
            padding: 20px;
            margin-top: 20px;
            background-color: #fafafa;
        }}
        .cluster-info {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }}
        .stat-box {{
            background-color: white;
            padding: 15px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .stat-title {{
            font-weight: bold;
            color: #333;
            margin-bottom: 5px;
        }}
        .stat-value {{
            font-size: 1.2em;
            color: #666;
        }}
        .tiles-gallery {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(120px, 1fr));
            gap: 10px;
            margin-top: 20px;
        }}
        .tile-container {{
            text-align: center;
            background-color: white;
            border-radius: 8px;
            padding: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .tile-image {{
            width: 100px;
            height: 100px;
            object-fit: cover;
            border-radius: 4px;
            background-color: #eee;
            border: 1px solid #ddd;
        }}
        .tile-info {{
            font-size: 0.8em;
            color: #666;
            margin-top: 5px;
        }}
        .no-image {{
            width: 100px;
            height: 100px;
            background-color: #eee;
            border: 1px solid #ddd;
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #999;
            font-size: 0.8em;
        }}
        .controls {{
            margin-bottom: 10px;
            display: flex;
            gap: 10px;
            align-items: center;
        }}
        .control-button {{
            padding: 5px 10px;
            background: #f0f0f0;
            border: 1px solid #ddd;
            border-radius: 4px;
            cursor: pointer;
            font-size: 12px;
        }}
        .control-button:hover {{
            background: #e0e0e0;
        }}
        .control-button.active {{
            background: #5a8fc4;
            color: white;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Interactive Clustering Analysis</h1>
        <p>Click on any cluster in the UMAP below to view sample tiles and statistics.</p>
        <p><em>Note: Sample tiles are included in the 'sample_tiles' directory for offline viewing.</em></p>
        
        <div class="controls">
            <span>View:</span>
            <div class="control-button active" onclick="setColorMode('diagnostic')">By Diagnostic</div>
            <div class="control-button" onclick="setColorMode('cluster')">By Cluster</div>
        </div>
        
        <div class="plot-container">
            <canvas id="umap-canvas" width="1000" height="700"></canvas>
            <div class="legend" id="legend"></div>
            <div class="tooltip" id="tooltip"></div>
        </div>
        
        <div class="info-panel" id="cluster-info">
            <h2 id="cluster-title">Cluster Information</h2>
            <div class="cluster-info">
                <div class="stat-box">
                    <div class="stat-title">Cluster Size</div>
                    <div class="stat-value" id="cluster-size">-</div>
                </div>
                <div class="stat-box">
                    <div class="stat-title">Fisher p-value</div>
                    <div class="stat-value" id="fisher-p">-</div>
                </div>
                <div class="stat-box">
                    <div class="stat-title">Odds Ratio</div>
                    <div class="stat-value" id="odds-ratio">-</div>
                </div>
                <div class="stat-box">
                    <div class="stat-title">Enriched in</div>
                    <div class="stat-value" id="enriched-in">-</div>
                </div>
            </div>
            
            <h3>Sample Tiles</h3>
            <div class="tiles-gallery" id="tiles-gallery">
                <!-- Tiles will be populated by JavaScript -->
            </div>
        </div>
    </div>
    
    <script>
        // Embedded data
        const clusterSamples = {json.dumps(cluster_samples, default=str)};
        const testResults = {json.dumps(test_results.to_dict('records') if test_results is not None else [], default=str)};
        const canvasData = {json.dumps(canvas_data, default=str)};
        
        // Canvas variables
        let canvas, ctx;
        let currentColorMode = 'diagnostic';
        let hoveredPoint = null;
        let selectedCluster = null;
        
        // Initialize canvas
        function initCanvas() {{
            canvas = document.getElementById('umap-canvas');
            ctx = canvas.getContext('2d');
            
            // Set up event listeners
            canvas.addEventListener('mousemove', handleMouseMove);
            canvas.addEventListener('click', handleClick);
            canvas.addEventListener('mouseleave', handleMouseLeave);
            
            // Initial render
            renderPlot();
            updateLegend();
        }}
        
        // Transform coordinates from data space to canvas space
        function transformCoords(x, y) {{
            const bounds = canvasData.bounds;
            const margin = 50;
            const plotWidth = canvas.width - 2 * margin;
            const plotHeight = canvas.height - 2 * margin;
            
            const canvasX = margin + ((x - bounds.min_x) / (bounds.max_x - bounds.min_x)) * plotWidth;
            const canvasY = margin + ((bounds.max_y - y) / (bounds.max_y - bounds.min_y)) * plotHeight;
            
            return {{x: canvasX, y: canvasY}};
        }}
        
        // Render the UMAP plot
        function renderPlot() {{
            // Clear canvas
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            
            // Draw axes
            drawAxes();
            
            // Draw points
            canvasData.points.forEach(point => {{
                const coords = transformCoords(point.x, point.y);
                let color = point.color;
                let size = 1.5;  // Reduced from 3 to 1.5
                
                // Highlight hovered point
                if (hoveredPoint === point) {{
                    size = 4;  // Reduced from 6 to 4
                    ctx.strokeStyle = '#000';
                    ctx.lineWidth = 1.5;  // Reduced from 2 to 1.5
                }} else {{
                    ctx.lineWidth = 0.3;  // Reduced from 0.5 to 0.3
                    ctx.strokeStyle = '#333';
                }}
                
                // Highlight selected cluster
                if (selectedCluster === point.cluster_id) {{
                    ctx.strokeStyle = '#000';
                    ctx.lineWidth = 1.5;  // Reduced from 2 to 1.5
                    size = 2.5;  // Reduced from 4 to 2.5
                }}
                
                ctx.fillStyle = color;
                ctx.beginPath();
                ctx.arc(coords.x, coords.y, size, 0, 2 * Math.PI);
                ctx.fill();
                if (ctx.lineWidth > 0) ctx.stroke();
            }});
        }}
        
        // Draw axes and labels
        function drawAxes() {{
            ctx.strokeStyle = '#ddd';
            ctx.lineWidth = 1;
            ctx.font = '12px Arial';
            ctx.fillStyle = '#666';
            
            const margin = 50;
            
            // X axis
            ctx.beginPath();
            ctx.moveTo(margin, canvas.height - margin);
            ctx.lineTo(canvas.width - margin, canvas.height - margin);
            ctx.stroke();
            
            // Y axis
            ctx.beginPath();
            ctx.moveTo(margin, margin);
            ctx.lineTo(margin, canvas.height - margin);
            ctx.stroke();
            
            // Labels
            ctx.fillText('UMAP 1', canvas.width / 2 - 20, canvas.height - 10);
            ctx.save();
            ctx.translate(15, canvas.height / 2);
            ctx.rotate(-Math.PI / 2);
            ctx.fillText('UMAP 2', -20, 0);
            ctx.restore();
        }}
        
        // Find point at mouse position
        function findPointAtPosition(mouseX, mouseY) {{
            const threshold = 8; // pixels
            
            for (let point of canvasData.points) {{
                const coords = transformCoords(point.x, point.y);
                const distance = Math.sqrt(Math.pow(mouseX - coords.x, 2) + Math.pow(mouseY - coords.y, 2));
                
                if (distance <= threshold) {{
                    return point;
                }}
            }}
            return null;
        }}
        
        // Handle mouse move
        function handleMouseMove(event) {{
            const rect = canvas.getBoundingClientRect();
            const mouseX = event.clientX - rect.left;
            const mouseY = event.clientY - rect.top;
            
            const point = findPointAtPosition(mouseX, mouseY);
            
            if (point !== hoveredPoint) {{
                hoveredPoint = point;
                renderPlot();
                
                if (point) {{
                    showTooltip(event.clientX, event.clientY, point);
                }} else {{
                    hideTooltip();
                }}
            }}
        }}
        
        // Handle click
        function handleClick(event) {{
            const rect = canvas.getBoundingClientRect();
            const mouseX = event.clientX - rect.left;
            const mouseY = event.clientY - rect.top;
            
            const point = findPointAtPosition(mouseX, mouseY);
            
            if (point) {{
                selectedCluster = point.cluster_id;
                renderPlot();
                showClusterInfo(point.cluster_id);
            }}
        }}
        
        // Handle mouse leave
        function handleMouseLeave() {{
            hoveredPoint = null;
            renderPlot();
            hideTooltip();
        }}
        
        // Show tooltip
        function showTooltip(x, y, point) {{
            const tooltip = document.getElementById('tooltip');
            tooltip.innerHTML = `
                <strong>Cluster ${{point.cluster_id}}</strong><br>
                Slide: ${{point.slide_name}}<br>
                Diagnostic: ${{point.diagnostic}}<br>
                Fisher p-value: ${{point.p_fisher}}<br>
                Odds Ratio: ${{point.odds_ratio}}<br>
                Enriched in: ${{point.enriched_in}}<br>
                Bonferroni significant: ${{point.significant_bonferroni}}
            `;
            tooltip.style.display = 'block';
            tooltip.style.left = (x + 10) + 'px';
            tooltip.style.top = (y - 10) + 'px';
        }}
        
        // Hide tooltip
        function hideTooltip() {{
            document.getElementById('tooltip').style.display = 'none';
        }}
        
        // Update legend
        function updateLegend() {{
            const legend = document.getElementById('legend');
            const colors = canvasData.colors;
            
            legend.innerHTML = '';
            for (const [category, color] of Object.entries(colors)) {{
                const item = document.createElement('div');
                item.className = 'legend-item';
                item.innerHTML = `
                    <div class="legend-color" style="background-color: ${{color}}"></div>
                    <span>${{category}}</span>
                `;
                legend.appendChild(item);
            }}
        }}
        
        // Set color mode
        function setColorMode(mode) {{
            currentColorMode = mode;
            
            // Update button states
            document.querySelectorAll('.control-button').forEach(btn => {{
                btn.classList.remove('active');
            }});
            event.target.classList.add('active');
            
            // Update colors (for now just diagnostic mode is implemented)
            renderPlot();
        }}
        
        // Initialize on page load
        window.addEventListener('load', initCanvas);
        
        function showClusterInfo(clusterId) {{
            const infoPanel = document.getElementById('cluster-info');
            const clusterTitle = document.getElementById('cluster-title');
            const clusterSize = document.getElementById('cluster-size');
            const fisherP = document.getElementById('fisher-p');
            const oddsRatio = document.getElementById('odds-ratio');
            const enrichedIn = document.getElementById('enriched-in');
            const tilesGallery = document.getElementById('tiles-gallery');
            
            // Update title
            clusterTitle.textContent = `Cluster ${{clusterId}} Information`;
            
            // Find statistical information
            const stats = testResults.find(r => r.global_cluster_id === clusterId);
            if (stats) {{
                clusterSize.textContent = stats.cluster_total || 'N/A';
                fisherP.textContent = stats.p_fisher ? stats.p_fisher.toExponential(3) : 'N/A';
                oddsRatio.textContent = stats.odds_ratio ? stats.odds_ratio.toFixed(3) : 'N/A';
                enrichedIn.textContent = stats.enriched_in || 'N/A';
                
                // Color code the enriched_in field
                if (stats.enriched_in === 'cancer') {{
                    enrichedIn.style.color = '#c85450';
                    enrichedIn.style.fontWeight = 'bold';
                }} else if (stats.enriched_in === 'no_cancer') {{
                    enrichedIn.style.color = '#5a8fc4';
                    enrichedIn.style.fontWeight = 'bold';
                }} else {{
                    enrichedIn.style.color = '#666';
                    enrichedIn.style.fontWeight = 'normal';
                }}
                
                // Highlight significant results
                if (stats.significant_bonferroni) {{
                    fisherP.style.color = '#c85450';
                    fisherP.style.fontWeight = 'bold';
                }} else {{
                    fisherP.style.color = '#666';
                    fisherP.style.fontWeight = 'normal';
                }}
            }} else {{
                clusterSize.textContent = 'N/A';
                fisherP.textContent = 'N/A';
                oddsRatio.textContent = 'N/A';
                enrichedIn.textContent = 'N/A';
            }}
            
            // Clear and populate tiles gallery
            tilesGallery.innerHTML = '';
            
            const samples = clusterSamples[clusterId];
            if (samples && samples.local_tile_paths) {{
                samples.local_tile_paths.forEach((tilePath, index) => {{
                    const tileContainer = document.createElement('div');
                    tileContainer.className = 'tile-container';
                    
                    if (tilePath && tilePath !== 'None' && tilePath !== null) {{
                        const img = document.createElement('img');
                        img.className = 'tile-image';
                        img.src = tilePath;
                        img.alt = `Tile ${{index + 1}}`;
                        img.onerror = function() {{
                            this.style.display = 'none';
                            const noImage = document.createElement('div');
                            noImage.className = 'no-image';
                            noImage.textContent = 'No image';
                            tileContainer.appendChild(noImage);
                        }};
                        tileContainer.appendChild(img);
                    }} else {{
                        const noImage = document.createElement('div');
                        noImage.className = 'no-image';
                        noImage.textContent = 'No image';
                        tileContainer.appendChild(noImage);
                    }}
                    
                    const tileInfo = document.createElement('div');
                    tileInfo.className = 'tile-info';
                    tileInfo.textContent = `Tile ${{index + 1}}`;
                    tileContainer.appendChild(tileInfo);
                    
                    tilesGallery.appendChild(tileContainer);
                }});
            }} else {{
                const noTiles = document.createElement('div');
                noTiles.textContent = 'No tiles available for this cluster';
                noTiles.style.textAlign = 'center';
                noTiles.style.color = '#666';
                noTiles.style.gridColumn = '1 / -1';
                tilesGallery.appendChild(noTiles);
            }}
            
            // Show the info panel
            infoPanel.style.display = 'block';
            infoPanel.scrollIntoView({{ behavior: 'smooth' }});
        }}
    </script>
</body>
</html>
"""
    
    # Save HTML file
    html_path = Path(output_dir) / 'interactive_clustering.html'
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"Interactive HTML visualization saved: {html_path}")
    return str(html_path)

def save_global_results(features, metadata_with_global, global_labels, clustering_metrics, 
                       mapping_df, test_results, diversity_df, args, total_time, output_dir,
                       optimization_metrics=None):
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
            'harmony_correction': args.harmony,
            'test_mode': args.test_mode,
            'phase1_dir': args.phase1_dir
        },
        'data_summary': {
            'total_tiles_processed': len(features),
            'feature_dimensions': features.shape[1],
            'unique_slides': metadata_with_global['slide_name'].nunique(),
            'global_clusters_found': len(np.unique(global_labels))
        },
        'clustering_metrics': clustering_metrics,
        'optimization_metrics': optimization_metrics or {}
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
    print(f"  • interactive_clustering.html - Interactive visualization")
    print(f"  • sample_tiles/ - Directory with sample tiles for offline viewing")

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
    
    # Step 5b: Calculate optimization metrics
    optimization_metrics = calculate_optimization_metrics(test_results)
    
    # Step 6: Analyze slide diversity (batch effects) - moved before visualization
    diversity_df = analyze_slide_diversity(metadata_with_global, global_labels)
    
    # Step 7: Create diagnostic visualization (with filtering)
    create_diagnostic_visualization(adata, global_labels, metadata_with_global, test_results, output_dir, diversity_df)
    
    # Step 8: Create cluster mapping
    mapping_df = create_cluster_mapping(metadata_with_global)
    
    # Step 9: Sample tiles for interactive visualization
    cluster_samples = sample_cluster_tiles(args.phase1_dir, metadata_with_global, global_labels, output_dir)
    
    # Step 10: Create interactive HTML visualization
    create_interactive_html_visualization(
        adata, global_labels, metadata_with_global, test_results, 
        diversity_df, cluster_samples, output_dir
    )
    
    # Step 11: Save results
    total_time = time.time() - total_start_time
    save_global_results(
        features, metadata_with_global, global_labels, clustering_metrics,
        mapping_df, test_results, diversity_df, args, total_time, output_dir,
        optimization_metrics
    )
    
    print("\nGlobal clustering completed!")
    print(f"Total tiles processed: {len(features):,}")
    print(f"Global clusters found: {len(np.unique(global_labels)):,}")
    print(f"Processing time: {total_time/60:.1f} minutes")
    print(f"Optimization metrics: CSS={optimization_metrics['composite_significance_score']:.2f}, MOR={optimization_metrics['max_odds_ratio_score']:.2f}")
    print(f"Results saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
