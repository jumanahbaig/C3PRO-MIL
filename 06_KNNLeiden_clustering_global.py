#!/usr/bin/env python3
"""
Simple Global KNN-Leiden Clustering

Aggregates Phase 1 results and performs simple global clustering:
- Load all Phase 1 sampled tiles (or subset in test mode)
- KNN + Leiden clustering (configurable parameters)
- UMAP visualization and batch effect analysis
- GPU accelerated processing

Note: Diagnostic analysis has been moved to separate script 08_diagnosis_stats.py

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
    
    # For diagnostic analysis, run after clustering:
    python 08_diagnosis_stats.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --univariate --multivariate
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

# Matplotlib for 3D visualization
try:
    from mpl_toolkits.mplot3d import Axes3D
    MATPLOTLIB_3D_AVAILABLE = True
except ImportError:
    MATPLOTLIB_3D_AVAILABLE = False

# Glasbey for optimal color palettes (optional)
try:
    import glasbey
    GLASBEY_AVAILABLE = True
except ImportError:
    GLASBEY_AVAILABLE = False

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

def create_optimal_cluster_palette(n_clusters):
    """Create optimal color palette for cluster visualization"""
    
    if GLASBEY_AVAILABLE and n_clusters > 10:
        print(f"Generating optimized Glasbey palette for {n_clusters} clusters...")
        try:
            # Generate optimal palette with glasbey
            custom_palette = glasbey.create_palette(palette_size=n_clusters)
            
            # Debug: Print palette format
            print(f"Glasbey palette type: {type(custom_palette)}")
            if len(custom_palette) > 0:
                print(f"First color type: {type(custom_palette[0])}, value: {custom_palette[0]}")
            
            # Convert to hex format for scanpy
            hex_palette = []
            for color in custom_palette:
                if isinstance(color, str) and color.startswith('#'):
                    # Color is already in hex format
                    hex_palette.append(color)
                elif isinstance(color, (list, tuple)) and len(color) >= 3:
                    # Color is [r, g, b] or (r, g, b) - assume values are 0-1 range
                    r, g, b = color[0], color[1], color[2]
                    # Handle both 0-1 and 0-255 ranges
                    if max(r, g, b) <= 1.0:
                        hex_color = '#%02x%02x%02x' % (int(r*255), int(g*255), int(b*255))
                    else:
                        hex_color = '#%02x%02x%02x' % (int(r), int(g), int(b))
                    hex_palette.append(hex_color)
                elif hasattr(color, '__iter__') and len(color) >= 3:
                    # Handle numpy arrays or other iterable formats
                    color_list = list(color)
                    r, g, b = color_list[0], color_list[1], color_list[2]
                    # Handle both 0-1 and 0-255 ranges
                    if max(r, g, b) <= 1.0:
                        hex_color = '#%02x%02x%02x' % (int(r*255), int(g*255), int(b*255))
                    else:
                        hex_color = '#%02x%02x%02x' % (int(r), int(g), int(b))
                    hex_palette.append(hex_color)
                else:
                    print(f"Unexpected color format: {color}, type: {type(color)}")
                    # Fallback to a default color
                    hex_palette.append('#808080')
            
            print(f"Generated {len(hex_palette)} colors")
            return hex_palette
            
        except Exception as e:
            print(f"Glasbey palette generation failed: {e}")
            print(f"Falling back to default scanpy colors")
            return None
    else:
        return None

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
        if 'diagnostic_category' in global_tiles_df.columns:
            slide_diag_summary = global_tiles_df.groupby('slide_name')['diagnostic_category'].first()
        elif 'diagnostic' in global_tiles_df.columns:
            slide_diag_summary = global_tiles_df.groupby('slide_name')['diagnostic'].first()
        else:
            slide_diag_summary = pd.Series(index=available_slides, data='unknown')
        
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

def create_umap_visualization(adata, global_labels, output_dir, diversity_df=None, metadata_with_global=None, args=None):
    """Create UMAP visualization using scanpy method with filtering"""
    
    print("Computing UMAP embedding...")
    start_time = time.time()
    
    try:
        # Always recompute neighbors with standard scanpy method for UMAP compatibility
        # This ensures proper connectivities format for UMAP
        print(f"Computing neighbors for UMAP visualization...")
        sc.pp.neighbors(adata, n_neighbors=15, method='umap', metric='euclidean', copy=False)
        
        # Use scanpy's UMAP implementation which leverages the neighbor graph
        sc.tl.umap(adata)
        
        # Also create a standalone UMAP model for projection of new tiles
        try:
            from umap import UMAP
            n_components = 3 if hasattr(args, 'umap_3d') and args.umap_3d else 2
            print(f"Creating standalone {n_components}D UMAP model for tile projection...")
            
            # Create UMAP model with same parameters as scanpy
            umap_model = UMAP(
                n_neighbors=15,
                n_components=n_components,
                metric='euclidean',
                min_dist=0.5,  # scanpy default
                spread=1.0,    # scanpy default
                random_state=42
            )
            
            # Fit the model on the same data
            umap_embedding = umap_model.fit_transform(adata.X)
            
            # Save the fitted UMAP model
            import pickle
            umap_model_path = Path(output_dir) / f'umap_model_{n_components}d.pkl'
            with open(umap_model_path, 'wb') as f:
                pickle.dump(umap_model, f)
            print(f"{n_components}D UMAP model saved: {umap_model_path.name}")
            
            # Also save the 3D embedding coordinates if 3D
            if n_components == 3:
                umap_3d_coords = pd.DataFrame({
                    'umap_x': umap_embedding[:, 0],
                    'umap_y': umap_embedding[:, 1], 
                    'umap_z': umap_embedding[:, 2],
                    'global_cluster_id': global_labels
                })
                umap_3d_path = Path(output_dir) / 'umap_3d_coordinates.csv'
                umap_3d_coords.to_csv(umap_3d_path, index=False)
                print(f"3D UMAP coordinates saved: {umap_3d_path.name}")
            
        except ImportError:
            print("Warning: UMAP not available, cannot save model for projection")
        except Exception as e:
            print(f"Warning: Could not save UMAP model: {e}")
        
        umap_time = time.time() - start_time
        print(f"UMAP completed in {umap_time:.1f}s (scanpy)")
        
        # Extract UMAP coordinates
        umap_coords = adata.obsm['X_umap']
        
        # Apply filtering to remove problematic and small clusters
        valid_mask = np.ones(len(global_labels), dtype=bool)
        filtered_clusters = []
        
        if diversity_df is not None or metadata_with_global is not None:
            unique_clusters = np.unique(global_labels)
            
            for cluster_id in unique_clusters:
                cluster_mask = global_labels == cluster_id
                cluster_size = np.sum(cluster_mask)
                
                # Filter 1: Remove clusters with <100 tiles
                if cluster_size < 100:
                    filtered_clusters.append(f"Cluster {cluster_id} (size: {cluster_size})")
                    valid_mask &= ~cluster_mask
                    continue
                
                # Filter 2: Remove mono-slide and dominated clusters
                if diversity_df is not None:
                    cluster_diversity = diversity_df[diversity_df['cluster_id'] == cluster_id]
                    if len(cluster_diversity) > 0:
                        div_row = cluster_diversity.iloc[0]
                        if div_row['mono_slide'] or div_row['dominated']:
                            filtered_clusters.append(f"Cluster {cluster_id} (mono-slide/dominated)")
                            valid_mask &= ~cluster_mask
                            continue
                
                # Filter 3: Remove clusters with <5 unique slides
                if metadata_with_global is not None:
                    cluster_metadata = metadata_with_global[cluster_mask]
                    unique_slides = cluster_metadata['slide_name'].nunique()
                    if unique_slides < 5:
                        filtered_clusters.append(f"Cluster {cluster_id} (slides: {unique_slides})")
                        valid_mask &= ~cluster_mask
                        continue
            
            if len(filtered_clusters) > 0:
                print(f"Filtered out {len(filtered_clusters)} clusters from UMAP visualization:")
                for cluster_info in filtered_clusters[:10]:  # Show first 10
                    print(f"  • {cluster_info}")
                if len(filtered_clusters) > 10:
                    print(f"  • ... and {len(filtered_clusters) - 10} more")
                print(f"Remaining tiles for UMAP: {np.sum(valid_mask):,}/{len(global_labels):,}")
        
        # Apply filter to adata
        if not valid_mask.all():
            adata_filtered = adata[valid_mask].copy()
            global_labels_filtered = global_labels[valid_mask]
        else:
            adata_filtered = adata
            global_labels_filtered = global_labels
        
        # Add cluster labels to filtered adata
        if 'global_leiden' not in adata_filtered.obs.columns:
            adata_filtered.obs['global_leiden'] = global_labels_filtered.astype(str)
        
        # Convert to categorical for scanpy
        adata_filtered.obs['global_leiden'] = adata_filtered.obs['global_leiden'].astype('category')
        
        n_clusters_shown = len(np.unique(global_labels_filtered))
        n_tiles_shown = len(global_labels_filtered)
        n_clusters_total = len(np.unique(global_labels))
        n_tiles_total = len(global_labels)
        
        # Generate optimal color palette
        custom_palette = create_optimal_cluster_palette(n_clusters_shown)
        
        # Create plot using scanpy's plotting function with filtered data
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        if custom_palette is not None:
            # Use optimal Glasbey palette with appropriate legend settings
            if n_clusters_shown > 30:
                # For many clusters, use legend on data
                sc.pl.umap(adata_filtered, color='global_leiden', 
                          palette=custom_palette, ax=ax, show=False, 
                          size=1.0, alpha=1.0, frameon=False,
                          legend_loc='on data', legend_fontsize=6)
            else:
                # For fewer clusters, use regular legend
                sc.pl.umap(adata_filtered, color='global_leiden', 
                          palette=custom_palette, ax=ax, show=False, 
                          size=1.0, alpha=1.0, frameon=False)
        else:
            # Fallback to default scanpy colors
            sc.pl.umap(adata_filtered, color='global_leiden', ax=ax, show=False, 
                      size=1.0, alpha=1.0, frameon=False)
        
        ax.set_title(f'Global Clustering UMAP (Filtered)\n{n_clusters_shown}/{n_clusters_total} clusters, {n_tiles_shown:,}/{n_tiles_total:,} tiles\nFiltered: <100 tiles, <5 slides, mono-slide/dominated clusters')
        
        plt.tight_layout()
        plot_path = Path(output_dir) / 'global_clustering_umap.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Save coordinates (filtered)
        coords_df = pd.DataFrame({
            'umap_x': adata_filtered.obsm['X_umap'][:, 0],
            'umap_y': adata_filtered.obsm['X_umap'][:, 1],
            'global_cluster_id': global_labels_filtered
        })
        coords_df.to_csv(Path(output_dir) / 'umap_coordinates.csv', index=False)
        
        print(f"UMAP visualization saved: {plot_path.name}")
        
        # Create 3D visualization if requested and model is available
        if args and hasattr(args, 'umap_3d') and args.umap_3d:
            create_3d_umap_visualization(output_dir, global_labels)
        
        return umap_coords
        
    except Exception as e:
        print(f"UMAP visualization failed: {e}")
        print("Note: Make sure UMAP is installed: pip install umap-learn")
        return None

def create_3d_umap_visualization(output_dir, global_labels):
    """Create 3D UMAP visualization using saved 3D coordinates"""
    
    output_path = Path(output_dir)
    umap_3d_file = output_path / 'umap_3d_coordinates.csv'
    
    if not umap_3d_file.exists():
        print("Warning: 3D UMAP coordinates not found, skipping 3D visualization")
        return
    
    try:
        # Load 3D coordinates
        umap_3d_df = pd.read_csv(umap_3d_file)
        
        unique_clusters = np.unique(global_labels)
        n_clusters = len(unique_clusters)
        
        print(f"Creating 3D UMAP visualization for {n_clusters} clusters...")
        
        # Generate optimal color palette
        custom_palette = create_optimal_cluster_palette(n_clusters)
        
        if PLOTLY_AVAILABLE:
            # Create interactive 3D plot with Plotly
            fig = go.Figure()
            
            if custom_palette and len(custom_palette) >= n_clusters:
                # Use custom colors
                for i, cluster_id in enumerate(unique_clusters):
                    cluster_data = umap_3d_df[umap_3d_df['global_cluster_id'] == cluster_id]
                    color = custom_palette[i % len(custom_palette)]
                    
                    fig.add_trace(go.Scatter3d(
                        x=cluster_data['umap_x'],
                        y=cluster_data['umap_y'], 
                        z=cluster_data['umap_z'],
                        mode='markers',
                        marker=dict(
                            size=2,
                            color=color,
                            opacity=0.8
                        ),
                        name=f'Cluster {cluster_id}',
                        showlegend=(n_clusters <= 30)  # Only show legend for reasonable number of clusters
                    ))
            else:
                # Use default plotly colors
                fig.add_trace(go.Scatter3d(
                    x=umap_3d_df['umap_x'],
                    y=umap_3d_df['umap_y'],
                    z=umap_3d_df['umap_z'],
                    mode='markers',
                    marker=dict(
                        size=2,
                        color=umap_3d_df['global_cluster_id'],
                        colorscale='tab20',
                        opacity=0.8,
                        colorbar=dict(title="Cluster ID")
                    ),
                    showlegend=False
                ))
            
            fig.update_layout(
                title=f'Global Clustering 3D UMAP Visualization<br>{n_clusters} clusters, {len(umap_3d_df):,} tiles',
                scene=dict(
                    xaxis_title='UMAP 1',
                    yaxis_title='UMAP 2',
                    zaxis_title='UMAP 3'
                ),
                width=1000,
                height=800
            )
            
            # Save interactive HTML
            html_path = output_path / 'global_clustering_umap_3d_interactive.html'
            fig.write_html(str(html_path))
            print(f"3D interactive UMAP saved: {html_path.name}")
            
        elif MATPLOTLIB_3D_AVAILABLE:
            # Fallback to matplotlib 3D
            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111, projection='3d')
            
            if custom_palette and len(custom_palette) >= n_clusters:
                for i, cluster_id in enumerate(unique_clusters):
                    cluster_data = umap_3d_df[umap_3d_df['global_cluster_id'] == cluster_id]
                    color = custom_palette[i % len(custom_palette)]
                    ax.scatter(cluster_data['umap_x'], cluster_data['umap_y'], cluster_data['umap_z'],
                             c=color, s=1.0, alpha=0.8, label=f'Cluster {cluster_id}')
            else:
                scatter = ax.scatter(umap_3d_df['umap_x'], umap_3d_df['umap_y'], umap_3d_df['umap_z'],
                                   c=umap_3d_df['global_cluster_id'], s=1.0, alpha=0.8, cmap='tab20')
                plt.colorbar(scatter, ax=ax, label='Cluster ID')
            
            ax.set_xlabel('UMAP 1')
            ax.set_ylabel('UMAP 2') 
            ax.set_zlabel('UMAP 3')
            ax.set_title(f'Global Clustering 3D UMAP Visualization\n{n_clusters} clusters, {len(umap_3d_df):,} tiles')
            
            if custom_palette and n_clusters <= 30:
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=6)
            
            plt.tight_layout()
            static_path = output_path / 'global_clustering_umap_3d.png'
            plt.savefig(static_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"3D static UMAP saved: {static_path.name}")
        
        else:
            print("Warning: No 3D visualization libraries available")
            
    except Exception as e:
        print(f"3D UMAP visualization failed: {e}")





def sample_cluster_tiles(phase1_dir, metadata_with_global, global_labels, output_dir, n_samples=20):
    """Sample representative tiles from each cluster for visualization and copy to local directory"""
    
    print(f"Sampling {n_samples} tiles per cluster for visualization...")
    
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
            
            # Use tile_filename directly as it contains the full path
            source_tile_path = None
            
            if 'tile_filename' in row and pd.notna(row['tile_filename']):
                tile_path = Path(row['tile_filename'])
                if tile_path.exists():
                    source_tile_path = tile_path
            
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
                    
                except Exception as e:
                    print(f"Warning: Could not copy tile {source_tile_path}: {e}")
                    local_tile_paths.append(None)
            else:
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

def create_global_umap_with_galleries(adata, global_labels, metadata_with_global, 
                                    test_results, diversity_df, cluster_samples, output_dir):
    """Create HTML page with global UMAP image and tile galleries"""
    
    print("Creating global UMAP visualization with tile galleries...")
    
    output_path = Path(output_dir)
    
    # Create cluster statistics
    unique_clusters = np.unique(global_labels)
    cluster_stats = []
    
    for cluster_id in unique_clusters:
        cluster_mask = global_labels == cluster_id
        cluster_size = np.sum(cluster_mask)
        
        # Get statistical info if available
        stats_info = {}
        if test_results is not None:
            cluster_test = test_results[test_results['global_cluster_id'] == cluster_id]
            if len(cluster_test) > 0:
                row = cluster_test.iloc[0]
                stats_info = {
                    'p_fisher': f"{row['p_fisher']:.2e}" if pd.notna(row['p_fisher']) else 'N/A',
                    'odds_ratio': f"{row['odds_ratio']:.2f}" if pd.notna(row['odds_ratio']) else 'N/A',
                    'enriched_in': row['enriched_in'] if pd.notna(row['enriched_in']) else 'N/A',
                    'significant_bonferroni': row['significant_bonferroni'] if 'significant_bonferroni' in row else False
                }
        
        # Get diversity info if available
        diversity_info = {}
        if diversity_df is not None:
            cluster_diversity = diversity_df[diversity_df['cluster_id'] == cluster_id]
            if len(cluster_diversity) > 0:
                div_row = cluster_diversity.iloc[0]
                diversity_info = {
                    'mono_slide': div_row['mono_slide'],
                    'dominated': div_row['dominated'],
                    'unique_slides': div_row['unique_slides'],
                    'dominant_slide_prop': f"{div_row['dominant_slide_prop']:.1%}"
                }
        
        cluster_stats.append({
            'cluster_id': int(cluster_id),
            'size': int(cluster_size),
            'percentage': float(cluster_size / len(global_labels) * 100),
            **stats_info,
            **diversity_info
        })
    
    # Sort by cluster size
    cluster_stats.sort(key=lambda x: x['size'], reverse=True)
    
    # Generate simple HTML with UMAP image and tile galleries
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Global Clustering Analysis</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            padding: 30px;
        }}
        .umap-section {{
            text-align: center;
            margin-bottom: 40px;
        }}
        .umap-image {{
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .cluster-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-top: 30px;
        }}
        .cluster-card {{
            border: 1px solid #ddd;
            border-radius: 8px;
            padding: 20px;
            background-color: #fafafa;
        }}
        .cluster-header {{
            display: flex;
            justify-content: between;
            align-items: center;
            margin-bottom: 15px;
            border-bottom: 2px solid #eee;
            padding-bottom: 10px;
        }}
        .cluster-title {{
            font-size: 1.2em;
            font-weight: bold;
            color: #333;
        }}
        .cluster-size {{
            background-color: #5a8fc4;
            color: white;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 0.9em;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-bottom: 15px;
        }}
        .stat-item {{
            background-color: white;
            padding: 8px;
            border-radius: 4px;
            border-left: 3px solid #5a8fc4;
        }}
        .stat-label {{
            font-size: 0.8em;
            color: #666;
            margin-bottom: 2px;
        }}
        .stat-value {{
            font-weight: bold;
            color: #333;
        }}
        .tiles-gallery {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(80px, 1fr));
            gap: 8px;
            margin-top: 15px;
        }}
        .tile-image {{
            width: 80px;
            height: 80px;
            object-fit: cover;
            border-radius: 4px;
            border: 1px solid #ddd;
        }}
        .no-image {{
            width: 80px;
            height: 80px;
            background-color: #eee;
            border: 1px solid #ddd;
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #999;
            font-size: 0.7em;
            text-align: center;
        }}
        .significant {{
            border-left-color: #c85450 !important;
        }}
        .enriched-cancer {{
            color: #c85450;
            font-weight: bold;
        }}
        .enriched-no-cancer {{
            color: #5a8fc4;
            font-weight: bold;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Global Clustering Analysis Results</h1>
        
        <div class="umap-section">
            <h2>Global UMAP Visualization (Filtered)</h2>
            <img src="global_clustering_umap.png" alt="Global UMAP" class="umap-image">
            <p><em>Filtered clusters: &lt;100 tiles, &lt;5 slides, mono-slide/dominated (&gt;80% from single slide)</em></p>
        </div>
        
        <h2>Cluster Details ({len(cluster_stats)} clusters)</h2>
        <div class="cluster-grid">
"""
    
    # Add cluster cards
    for stats in cluster_stats:
        cluster_id = stats['cluster_id']
        
        # Get tile samples for this cluster
        tile_images = ""
        if cluster_id in cluster_samples and cluster_samples[cluster_id]['local_tile_paths']:
            for tile_path in cluster_samples[cluster_id]['local_tile_paths'][:30]:  # Show max 30 tiles
                if tile_path and tile_path != 'None' and tile_path is not None:
                    tile_images += f'<img src="{tile_path}" class="tile-image" alt="Tile sample">'
                else:
                    tile_images += '<div class="no-image">No image</div>'
        else:
            tile_images = '<div class="no-image">No tiles available</div>'
        
        # Determine if significant
        significant_class = "significant" if stats.get('significant_bonferroni', False) else ""
        
        # Color enrichment
        enriched_class = ""
        if stats.get('enriched_in') == 'cancer':
            enriched_class = "enriched-cancer"
        elif stats.get('enriched_in') == 'no_cancer':
            enriched_class = "enriched-no-cancer"
        
        html_content += f"""
            <div class="cluster-card">
                <div class="cluster-header">
                    <div class="cluster-title">Cluster {cluster_id}</div>
                    <div class="cluster-size">{stats['size']} tiles ({stats['percentage']:.1f}%)</div>
                </div>
                
                <div class="stats-grid">
                    <div class="stat-item {significant_class}">
                        <div class="stat-label">Fisher p-value</div>
                        <div class="stat-value">{stats.get('p_fisher', 'N/A')}</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">Odds Ratio</div>
                        <div class="stat-value">{stats.get('odds_ratio', 'N/A')}</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">Enriched in</div>
                        <div class="stat-value {enriched_class}">{stats.get('enriched_in', 'N/A')}</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-label">Unique slides</div>
                        <div class="stat-value">{stats.get('unique_slides', 'N/A')}</div>
                    </div>
                </div>
                
                <div class="tiles-gallery">
                    {tile_images}
                </div>
            </div>
"""
    
    html_content += """
        </div>
    </div>
</body>
</html>
"""
    
    # Save HTML file
    html_path = output_path / 'global_clustering_analysis.html'
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"Global UMAP analysis with tile galleries saved: {html_path}")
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
    print(f"  • global_clustering_analysis.html - UMAP visualization with tile galleries")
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
    parser.add_argument('--umap-3d', action='store_true', help='Generate 3D UMAP instead of 2D (default: 2D)')
    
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
    
    # Step 4: Analyze slide diversity (batch effects) - moved before UMAP for filtering
    diversity_df = analyze_slide_diversity(metadata_with_global, global_labels)
    
    # Step 5: Create UMAP visualization (with filtering)
    umap_coords = create_umap_visualization(adata, global_labels, output_dir, diversity_df, metadata_with_global, args)
    
    # Step 6: Skip diagnostic analysis (moved to separate script 08_diagnosis_stats.py)
    
    # Step 7: Create cluster mapping
    mapping_df = create_cluster_mapping(metadata_with_global)
    
    # Step 8: Sample tiles for interactive visualization
    cluster_samples = sample_cluster_tiles(args.phase1_dir, metadata_with_global, global_labels, output_dir)
    
    # Step 9: Create global UMAP with tile galleries
    create_global_umap_with_galleries(
        adata, global_labels, metadata_with_global, None,  # test_results = None
        diversity_df, cluster_samples, output_dir
    )
    
    # Step 10: Save results
    total_time = time.time() - total_start_time
    save_global_results(
        features, metadata_with_global, global_labels, clustering_metrics,
        mapping_df, None, diversity_df, args, total_time, output_dir,  # test_results = None
        None  # optimization_metrics = None
    )
    
    print("\nGlobal clustering completed!")
    print(f"Total tiles processed: {len(features):,}")
    print(f"Global clusters found: {len(np.unique(global_labels)):,}")
    print(f"Processing time: {total_time/60:.1f} minutes")
    print(f"Results saved to: {args.output_dir}")
    print(f"For diagnostic analysis, run: python 08_diagnosis_stats.py --clustering-results {args.output_dir}/final_clusters.csv")

if __name__ == "__main__":
    main()
