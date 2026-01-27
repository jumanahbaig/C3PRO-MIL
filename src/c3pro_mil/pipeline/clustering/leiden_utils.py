"""
Utility functions for Leiden clustering

Helper functions for loading features, extracting metadata, and saving results.
"""

import numpy as np
import pandas as pd
import re
import time
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import warnings


def extract_diagnostic_category(diagnostic_name: str) -> str:
    """Extract category from diagnostic name (Cancer/NoCancer)"""
    if diagnostic_name.startswith('Cancer'):
        return 'Cancer'
    elif diagnostic_name.startswith('NoCancer'):
        return 'NoCancer'
    else:
        return 'Unknown'


def extract_diagnostic_subtype(diagnostic_name: str) -> str:
    """Extract subtype number from diagnostic name"""
    match = re.search(r'(\d+)$', diagnostic_name)
    return match.group(1) if match else 'Unknown'


def load_features_hierarchical(
    features_dir: Path,
    diagnostics_filter: Optional[List[str]] = None,
    slides_filter: Optional[List[str]] = None,
    verbose: bool = True
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Load features from hierarchical CSV structure
    
    Expected structure:
        features_dir/
            DiagnosticName1/
                slide1.csv
                slide2.csv
            DiagnosticName2/
                slide3.csv
    
    Args:
        features_dir: Root features directory
        diagnostics_filter: Only load these diagnostics
        slides_filter: Only load these slides
        verbose: Print progress
    
    Returns:
        Tuple of (features_array, sample_info_dataframe)
    """
    features_path = Path(features_dir)
    if not features_path.exists():
        raise FileNotFoundError(f"Features directory not found: {features_dir}")
    
    start_time = time.time()
    
    # Discover CSV files
    csv_files = []
    
    for diagnostic_dir in features_path.iterdir():
        if not diagnostic_dir.is_dir():
            continue
        
        diagnostic_name = diagnostic_dir.name
        
        if diagnostics_filter and diagnostic_name not in diagnostics_filter:
            continue
        
        for csv_file in diagnostic_dir.glob("*.csv"):
            slide_name = csv_file.stem
            
            if slides_filter and slide_name not in slides_filter:
                continue
            
            csv_files.append({
                'path': csv_file,
                'slide_name': slide_name,
                'diagnostic': diagnostic_name,
                'diagnostic_category': extract_diagnostic_category(diagnostic_name),
                'diagnostic_subtype': extract_diagnostic_subtype(diagnostic_name)
            })
    
    if not csv_files:
        raise ValueError(f"No CSV files found in {features_dir}")
    
    if verbose:
        print(f"Loading {len(csv_files)} slides from {features_dir}...")
    
    # Load features
    all_features = []
    all_sample_info = []
    total_cells = 0
    
    for csv_info in csv_files:
        try:
            df = pd.read_csv(csv_info['path'])
            
            # Find feature columns
            feature_cols = [col for col in df.columns if col.startswith('dim_')]
            if not feature_cols:
                warnings.warn(f"No feature columns in {csv_info['path']}")
                continue
            
            features = df[feature_cols].values.astype('float32')
            
            # Get or generate filenames
            if 'filename' in df.columns:
                filenames = df['filename'].values
            elif 'path' in df.columns:
                filenames = df['path'].values
            else:
                filenames = [f"{csv_info['slide_name']}_tile_{i:06d}" for i in range(len(df))]
            
            # Create sample info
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
            
        except Exception as e:
            warnings.warn(f"Failed to load {csv_info['path']}: {e}")
            continue
    
    if not all_features:
        raise ValueError("No valid features loaded")
    
    # Combine
    combined_features = np.vstack(all_features)
    combined_sample_info = pd.concat(all_sample_info, ignore_index=True)
    
    load_time = time.time() - start_time
    
    if verbose:
        print(f"Loaded {len(combined_features):,} cells in {load_time:.1f}s")
        print(f"  Slides: {combined_sample_info['slide_name'].nunique()}")
        print(f"  Diagnostics: {combined_sample_info['diagnostic'].nunique()}")
        print(f"  Feature dimensions: {combined_features.shape[1]}")
    
    return combined_features, combined_sample_info


def load_npz_features(
    npz_path: Path,
    verbose: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Load features from NPZ file
    
    Args:
        npz_path: Path to NPZ file
        verbose: Print progress
    
    Returns:
        Tuple of (features, paths) - paths may be None
    """
    if verbose:
        print(f"Loading features from {npz_path}...")
    
    data = np.load(npz_path, allow_pickle=True)
    
    features = data['features']
    paths = data.get('paths', None)
    
    if verbose:
        print(f"  Loaded {len(features):,} features ({features.shape[1]} dims)")
    
    return features, paths


def save_clustering_results(
    sample_info: pd.DataFrame,
    output_path: Path,
    metadata: Optional[Dict] = None
):
    """
    Save clustering results to CSV
    
    Args:
        sample_info: DataFrame with clustering results
        output_path: Where to save CSV
        metadata: Optional metadata dict to save as JSON
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save CSV
    sample_info.to_csv(output_path, index=False)
    
    # Save metadata if provided
    if metadata:
        import json
        metadata_path = output_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)


def compute_cluster_statistics(
    sample_info: pd.DataFrame,
    cluster_col: str = 'cluster'
) -> pd.DataFrame:
    """
    Compute per-cluster statistics
    
    Args:
        sample_info: DataFrame with cluster assignments
        cluster_col: Name of cluster column
    
    Returns:
        DataFrame with cluster statistics
    """
    stats = []
    
    for cluster_id in sorted(sample_info[cluster_col].unique()):
        cluster_mask = sample_info[cluster_col] == cluster_id
        cluster_data = sample_info[cluster_mask]
        
        stat = {
            'cluster': cluster_id,
            'n_cells': len(cluster_data),
            'n_slides': cluster_data['slide_name'].nunique(),
            'pct_cells': 100 * len(cluster_data) / len(sample_info)
        }
        
        # Add diagnostic breakdown if available
        if 'diagnostic_category' in sample_info.columns:
            for category in sample_info['diagnostic_category'].unique():
                count = (cluster_data['diagnostic_category'] == category).sum()
                stat[f'n_{category}'] = count
                stat[f'pct_{category}'] = 100 * count / len(cluster_data) if len(cluster_data) > 0 else 0
        
        stats.append(stat)
    
    return pd.DataFrame(stats)
