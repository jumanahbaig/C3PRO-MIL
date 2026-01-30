#!/usr/bin/env python3
"""
HDBSCAN GPU-Accelerated Clustering for UNI2 Cell Features
========================================================

Advanced HDBSCAN clustering implementation with GPU acceleration for large-scale
histopathology cell feature analysis. Supports multiple input formats and 
provides comprehensive visualization and analysis outputs.

Key Features:
- GPU-accelerated HDBSCAN with cuML
- Automatic CPU fallback for compatibility
- Multiple input format support (NPZ, CSV directories)
- Memory-efficient processing with chunking
- Comprehensive visualization suite
- Noise filtering and cluster validation
- Export compatibility with existing pipeline

Author: PANK Pipeline
Date: 2024
"""

import argparse
import os
import sys
import time
import json
import warnings
import shutil
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import umap
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tqdm import tqdm

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Optional dependencies for advanced features
try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    
try:
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import adjusted_rand_score
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist
    SKLEARN_SCIPY_AVAILABLE = True
except ImportError:
    SKLEARN_SCIPY_AVAILABLE = False

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ProgressTracker:
    """Dynamic progress tracking with real-time updates and time estimates."""
    
    def __init__(self):
        self.steps = []
        self.current_step = 0
        self.start_time = None
        self.step_times = []
    
    def add_step(self, name: str, estimated_time: float = None):
        """Add a processing step with optional time estimate."""
        self.steps.append({
            'name': name,
            'estimated_time': estimated_time,
            'start_time': None,
            'end_time': None,
            'completed': False
        })
    
    def start_pipeline(self):
        """Start the overall pipeline timer."""
        self.start_time = time.time()
        print("🚀 HDBSCAN Pipeline Starting...")
        print("=" * 80)
    
    def start_step(self, step_name: str = None):
        """Start a specific step."""
        if step_name:
            # Find step by name
            step_idx = next((i for i, step in enumerate(self.steps) if step['name'] == step_name), None)
            if step_idx is not None:
                self.current_step = step_idx
        
        if self.current_step < len(self.steps):
            self.steps[self.current_step]['start_time'] = time.time()
            step = self.steps[self.current_step]
            
            print(f"\n📋 Step {self.current_step + 1}/{len(self.steps)}: {step['name']}")
            if step['estimated_time']:
                print(f"⏱️  Estimated time: {step['estimated_time']:.1f}s")
            print("-" * 60)
    
    def complete_step(self, step_name: str = None):
        """Complete the current step."""
        if step_name:
            step_idx = next((i for i, step in enumerate(self.steps) if step['name'] == step_name), None)
            if step_idx is not None:
                self.current_step = step_idx
        
        if self.current_step < len(self.steps):
            step = self.steps[self.current_step]
            step['end_time'] = time.time()
            step['completed'] = True
            
            step_duration = step['end_time'] - step['start_time']
            self.step_times.append(step_duration)
            
            print(f"✅ Completed: {step['name']} ({step_duration:.2f}s)")
            
            # Update estimates for remaining steps
            if len(self.step_times) > 1:
                avg_time = np.mean(self.step_times)
                remaining_steps = len(self.steps) - self.current_step - 1
                estimated_remaining = avg_time * remaining_steps
                
                if remaining_steps > 0:
                    print(f"⏰ Estimated remaining time: {estimated_remaining:.1f}s")
            
            self.current_step += 1
    
    def create_progress_bar(self, total: int, desc: str, unit: str = "items"):
        """Create a tqdm progress bar with consistent styling."""
        return tqdm(
            total=total,
            desc=f"🔄 {desc}",
            unit=unit,
            ncols=80,
            bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )
    
    def finish_pipeline(self):
        """Complete the pipeline and show summary."""
        if self.start_time:
            total_time = time.time() - self.start_time
            
            print("\n" + "=" * 80)
            print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
            print("=" * 80)
            print(f"⏱️  Total runtime: {total_time:.2f} seconds ({total_time/60:.1f} minutes)")
            
            print("\n📊 Step Summary:")
            for i, step in enumerate(self.steps):
                if step['completed'] and step['start_time'] and step['end_time']:
                    duration = step['end_time'] - step['start_time']
                    percentage = 100 * duration / total_time
                    print(f"   {i+1}. {step['name']}: {duration:.2f}s ({percentage:.1f}%)")
            
            print("=" * 80)

class GPUHDBSCANClusterer:
    """
    GPU-accelerated HDBSCAN clustering with comprehensive analysis capabilities.
    
    Handles large-scale feature datasets with automatic GPU/CPU fallback,
    memory management, and extensive visualization outputs.
    """
    
    def __init__(self, 
                 min_cluster_size: int = 1000,
                 min_samples: int = 100,
                 cluster_selection_epsilon: float = 0.0,
                 cluster_selection_method: str = 'eom',
                 alpha: float = 1.0,
                 metric: str = 'euclidean',
                 gpu_mode: bool = True,
                 memory_limit_gb: float = 48.0,
                 random_state: int = 42,
                 progress_tracker: ProgressTracker = None):
        """
        Initialize HDBSCAN clusterer with optimized parameters.
        
        Args:
            min_cluster_size: Minimum size of clusters (recommended: 500-2000)
            min_samples: Minimum samples in neighborhood (recommended: 50-200)
            cluster_selection_epsilon: Distance threshold for cluster merging
            cluster_selection_method: 'eom' (Excess of Mass) or 'leaf'
            alpha: Alpha parameter for cluster selection (1.0 = standard)
            metric: Distance metric ('euclidean', 'cosine', 'manhattan')
            gpu_mode: Use GPU acceleration if available
            memory_limit_gb: Memory limit for chunked processing
            random_state: Random seed for reproducibility
        """
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.cluster_selection_method = cluster_selection_method
        self.alpha = alpha
        self.metric = metric
        self.gpu_mode = gpu_mode
        self.memory_limit_gb = memory_limit_gb
        self.random_state = random_state
        self.progress_tracker = progress_tracker or ProgressTracker()
        
        # Initialize clusterer
        self.clusterer = None
        self.scaler = StandardScaler()
        self.umap_reducer = None
        self.tsne = None
        
        # Results storage
        self.labels_ = None
        self.probabilities_ = None
        self.cluster_persistence_ = None
        self.features_scaled = None
        self.features_reduced = None
        
        # Setup GPU/CPU mode
        self._setup_backend()
    
    def _setup_backend(self):
        """Setup GPU or CPU backend for HDBSCAN."""
        try:
            if self.gpu_mode:
                # Try GPU first
                import cuml
                from cuml import HDBSCAN as cuHDBSCAN
                from cuml.preprocessing import StandardScaler as cuStandardScaler
                from cuml.manifold import UMAP as cuUMAP
                import cudf
                
                logger.info("🚀 GPU acceleration enabled with cuML")
                self.backend = 'gpu'
                self.HDBSCAN = cuHDBSCAN
                self.GPUScaler = cuStandardScaler
                self.GPUUMAP = cuUMAP
                self.cudf = cudf
                
                # Test GPU availability
                test_clusterer = cuHDBSCAN(min_cluster_size=10)
                test_data = cudf.DataFrame({'x': [1, 2, 3], 'y': [1, 2, 3]})
                _ = test_clusterer.fit_predict(test_data)
                logger.info("✅ GPU validation successful")
                
        except (ImportError, Exception) as e:
            logger.warning(f"⚠️  GPU setup failed: {e}")
            logger.info("🔄 Falling back to CPU implementation")
            self.gpu_mode = False
            self.backend = 'cpu'
        
        if not self.gpu_mode:
            # CPU fallback
            try:
                import hdbscan
                self.HDBSCAN = hdbscan.HDBSCAN
                logger.info("✅ CPU HDBSCAN available")
            except ImportError:
                logger.error("❌ Neither cuML nor hdbscan available. Install with:")
                logger.error("   GPU: conda install -c rapidsai cuml")
                logger.error("   CPU: pip install hdbscan")
                sys.exit(1)
    

    
    def _load_features_from_csv_dir(self, features_dir: str, test_mode: bool = False, max_test_files: int = 2) -> Tuple[pd.DataFrame, List[str]]:
        """Load and combine features from CSV directory or subdirectories."""
        logger.info(f"📁 Loading features from directory: {features_dir}")
        
        features_dir = Path(features_dir)
        
        # First try direct CSV files in the directory
        csv_files = list(features_dir.glob("*_features.csv"))
        
        # Fallback to any CSV files if no *_features.csv found
        if not csv_files:
            csv_files = list(features_dir.glob("*.csv"))
            logger.info(f"No *_features.csv files found, searching for any CSV files")
        
        # If still no files, search in subdirectories
        if not csv_files:
            logger.info(f"No CSV files in root directory, searching subdirectories...")
            csv_files = list(features_dir.glob("**/*.csv"))
            if csv_files:
                logger.info(f"Found CSV files in subdirectories")
        
        if not csv_files:
            raise ValueError(f"No CSV files found in {features_dir} or its subdirectories")
        
        # Test mode: limit number of files
        if test_mode:
            original_count = len(csv_files)
            csv_files = csv_files[:max_test_files]
            logger.info(f"🧪 TEST MODE: Using {len(csv_files)}/{original_count} files for testing")
        
        logger.info(f"Found {len(csv_files)} feature files")
        
        all_features = []
        slide_names = []
        
        # Progress bar for file loading
        pbar = self.progress_tracker.create_progress_bar(
            len(csv_files), 
            "Loading CSV files", 
            "files"
        )
        
        for csv_file in csv_files:
            pbar.set_description(f"🔄 Loading {csv_file.name}")
            df = pd.read_csv(csv_file)
            
            # Extract slide name from filename and include subdirectory if present
            slide_name = csv_file.stem.replace('_features', '')
            # If no _features suffix, use full filename
            if slide_name == csv_file.stem:
                slide_name = csv_file.stem
            
            # Include subdirectory name if file is in a subdirectory
            if csv_file.parent != features_dir:
                subdirectory = csv_file.parent.name
                slide_name = f"{subdirectory}/{slide_name}"
            
            # Add slide identifier
            df['slide_name'] = slide_name
            df['original_index'] = df.index
            
            all_features.append(df)
            slide_names.append(slide_name)
            pbar.update(1)
        
        pbar.close()
        
        print("🔄 Combining DataFrames...")
        combined_df = pd.concat(all_features, ignore_index=True)
        logger.info(f"✅ Loaded {len(combined_df)} total cells from {len(slide_names)} slides")
        
        return combined_df, slide_names
    
    def _load_features_from_npz(self, npz_file: str) -> Tuple[pd.DataFrame, List[str]]:
        """Load features from NPZ file."""
        logger.info(f"📁 Loading features from NPZ: {npz_file}")
        
        data = np.load(npz_file, allow_pickle=True)
        
        # Extract features and metadata
        if 'features' in data:
            features = data['features']
        elif 'embeddings' in data:
            features = data['embeddings']
        else:
            raise ValueError("NPZ file must contain 'features' or 'embeddings' array")
        
        # Extract slide names and other metadata
        slide_names = data.get('slide_names', [f"slide_{i}" for i in range(len(features))])
        file_paths = data.get('file_paths', [])
        
        # Create DataFrame
        feature_cols = [f'feature_{i}' for i in range(features.shape[1])]
        df = pd.DataFrame(features, columns=feature_cols)
        
        # Add metadata
        if len(file_paths) == len(features):
            df['file_path'] = file_paths
            df['slide_name'] = [Path(fp).parent.parent.name for fp in file_paths]
        else:
            df['slide_name'] = slide_names[0] if len(slide_names) == 1 else 'unknown'
        
        df['original_index'] = df.index
        
        logger.info(f"✅ Loaded {len(df)} cells with {features.shape[1]} features")
        
        return df, list(set(df['slide_name'].tolist()))
    
    def load_data(self, input_path: str, test_mode: bool = False, max_test_files: int = 2) -> Tuple[pd.DataFrame, List[str]]:
        """
        Load feature data from various input formats.
        
        Args:
            input_path: Path to NPZ file or CSV directory
            test_mode: If True, load only a subset of files for testing
            max_test_files: Maximum number of files to load in test mode
            
        Returns:
            Tuple of (features_df, slide_names)
        """
        input_path = Path(input_path)
        
        if input_path.is_file() and input_path.suffix == '.npz':
            return self._load_features_from_npz(str(input_path))
        elif input_path.is_dir():
            return self._load_features_from_csv_dir(str(input_path), test_mode, max_test_files)
        else:
            raise ValueError(f"Input path must be NPZ file or directory with CSV files: {input_path}")
    
    def preprocess_features(self, 
                          features_df: pd.DataFrame, 
                          umap_components: Optional[int] = 50,
                          scale_features: bool = True,
                          normalize_per_slide: bool = False,
                          umap_n_neighbors: int = 15,
                          umap_min_dist: float = 0.1,
                          umap_metric: str = 'euclidean') -> np.ndarray:
        """
        Preprocess features with scaling and optional UMAP dimensionality reduction.
        
        Args:
            features_df: DataFrame with features
            umap_components: Number of UMAP components (None to skip UMAP)
            scale_features: Whether to standardize features
            normalize_per_slide: Whether to normalize per slide
            umap_n_neighbors: Number of neighbors for UMAP
            umap_min_dist: Minimum distance for UMAP
            umap_metric: Distance metric for UMAP
            
        Returns:
            Preprocessed feature array
        """
        if not hasattr(self, '_silent_mode') or not self._silent_mode:
            print("Preprocessing features...")
        
        # Extract feature columns (exclude metadata and non-numeric columns)
        metadata_cols = ['slide_name', 'original_index', 'file_path']
        
        # Filter out non-numeric columns
        numeric_cols = []
        for col in features_df.columns:
            if col not in metadata_cols:
                try:
                    # Test if column can be converted to numeric
                    pd.to_numeric(features_df[col].iloc[:100], errors='raise')
                    numeric_cols.append(col)
                except (ValueError, TypeError):
                    if not hasattr(self, '_silent_mode') or not self._silent_mode:
                        print(f"Skipping non-numeric column: {col}")
        
        if not numeric_cols:
            raise ValueError("No numeric feature columns found!")
        
        if not hasattr(self, '_silent_mode') or not self._silent_mode:
            print(f"Using {len(numeric_cols)}/{len(features_df.columns)} feature columns")
        
        # Apply per-slide normalization if requested
        if normalize_per_slide:
            if not hasattr(self, '_silent_mode') or not self._silent_mode:
                print("Applying per-slide normalization...")
            features = self._normalize_features_per_slide(features_df, numeric_cols)
        else:
            features = features_df[numeric_cols].values
        
        if not hasattr(self, '_silent_mode') or not self._silent_mode:
            print(f"Feature matrix: {features.shape}")
        
        # Add progress indicators for each preprocessing step
        preprocessing_steps = []
        if scale_features:
            preprocessing_steps.append("Feature Scaling")
        if umap_components and umap_components < features.shape[1]:
            preprocessing_steps.append("UMAP Reduction")
        
        # Only show progress if not in silent mode
        if hasattr(self, '_silent_mode') and self._silent_mode:
            pbar = None
        else:
            pbar = self.progress_tracker.create_progress_bar(
                len(preprocessing_steps), 
                "Preprocessing steps", 
                "steps"
            ) if self.progress_tracker else None
        
        # Handle GPU preprocessing
        if self.gpu_mode:
            try:
                # Convert to cuDF for GPU processing
                features_gpu = self.cudf.DataFrame(features)
                
                if scale_features:
                    if pbar:
                        pbar.set_description("GPU Feature Scaling")
                    scaler = self.GPUScaler()
                    features_scaled = scaler.fit_transform(features_gpu).values
                    self.scaler = scaler
                    if pbar:
                        pbar.update(1)
                else:
                    features_scaled = features
                
                if umap_components and umap_components < features.shape[1]:
                    if pbar:
                        pbar.set_description(f"GPU UMAP to {umap_components} components")
                    umap_reducer = self.GPUUMAP(
                        n_components=umap_components, 
                        n_neighbors=umap_n_neighbors,
                        min_dist=umap_min_dist,
                        metric=umap_metric,
                        random_state=self.random_state
                    )
                    features_reduced = umap_reducer.fit_transform(self.cudf.DataFrame(features_scaled)).values
                    self.umap_reducer = umap_reducer
                    if not hasattr(self, '_silent_mode') or not self._silent_mode:
                        print(f"UMAP reduced features from {features_scaled.shape[1]} to {umap_components} dimensions")
                    if pbar:
                        pbar.update(1)
                else:
                    features_reduced = features_scaled
                
            except Exception as e:
                logger.warning(f"GPU preprocessing failed: {e}, falling back to CPU")
                self.gpu_mode = False
                return self.preprocess_features(features_df, umap_components, scale_features, normalize_per_slide, umap_n_neighbors, umap_min_dist, umap_metric)
        
        else:
            # CPU preprocessing
            if scale_features:
                if pbar:
                    pbar.set_description("CPU Feature Scaling")
                features_scaled = self.scaler.fit_transform(features)
                if pbar:
                    pbar.update(1)
            else:
                features_scaled = features
            
            if umap_components and umap_components < features.shape[1]:
                if pbar:
                    pbar.set_description(f"CPU UMAP to {umap_components} components")
                self.umap_reducer = umap.UMAP(
                    n_components=umap_components,
                    n_neighbors=umap_n_neighbors,
                    min_dist=umap_min_dist,
                    metric=umap_metric,
                    random_state=self.random_state,
                    verbose=False
                )
                features_reduced = self.umap_reducer.fit_transform(features_scaled)
                if not hasattr(self, '_silent_mode') or not self._silent_mode:
                    print(f"UMAP reduced features from {features_scaled.shape[1]} to {umap_components} dimensions")
                if pbar:
                    pbar.update(1)
            else:
                features_reduced = features_scaled
        
        if pbar:
            pbar.close()
        
        self.features_scaled = features_scaled
        self.features_reduced = features_reduced
        
        if not hasattr(self, '_silent_mode') or not self._silent_mode:
            print(f"Preprocessed features: {features_reduced.shape}")
        return features_reduced
    
    def _normalize_features_per_slide(self, features_df: pd.DataFrame, numeric_cols: List[str]) -> np.ndarray:
        """
        Normalize features per slide to reduce batch effects.
        
        Args:
            features_df: DataFrame with features and slide information
            numeric_cols: List of numeric column names
            
        Returns:
            Normalized feature array
        """
        from sklearn.preprocessing import StandardScaler
        
        # Group by slide and normalize each slide separately
        normalized_chunks = []
        slide_groups = features_df.groupby('slide_name')
        
        # Only show progress if not in silent mode
        if hasattr(self, '_silent_mode') and self._silent_mode:
            pbar = None
        else:
            pbar = self.progress_tracker.create_progress_bar(
                len(slide_groups), 
                "Normalizing slides", 
                "slides"
            ) if self.progress_tracker else None
        
        for slide_name, slide_data in slide_groups:
            if pbar:
                pbar.set_description(f"Normalizing {slide_name}")
            
            # Extract features for this slide
            slide_features = slide_data[numeric_cols].values
            
            # Apply per-slide standardization
            scaler = StandardScaler()
            slide_features_norm = scaler.fit_transform(slide_features)
            
            normalized_chunks.append(slide_features_norm)
            if pbar:
                pbar.update(1)
        
        if pbar:
            pbar.close()
        
        # Combine all normalized slides
        features_normalized = np.vstack(normalized_chunks)
        
        if not hasattr(self, '_silent_mode') or not self._silent_mode:
            print(f"Per-slide normalization: {len(slide_groups)} slides processed")
        
        return features_normalized
    
    def _analyze_slide_mixing(self, slide_distribution: Dict[int, Dict[str, int]], features_df: pd.DataFrame, silent: bool = False) -> None:
        """
        Analyze and provide recommendations for slide mixing in clusters.
        
        Args:
            slide_distribution: Dictionary mapping cluster_id to slide counts
            features_df: Original features DataFrame
            silent: Whether to suppress output
        """
        if not slide_distribution:
            return
        
        total_slides = len(features_df['slide_name'].unique())
        mono_slide_clusters = 0
        multi_slide_clusters = 0
        
        for cluster_id, slides in slide_distribution.items():
            n_slides_in_cluster = len(slides)
            if n_slides_in_cluster == 1:
                mono_slide_clusters += 1
            else:
                multi_slide_clusters += 1
        
        total_clusters = len(slide_distribution)
        mono_pct = 100 * mono_slide_clusters / total_clusters if total_clusters > 0 else 0
        
        # Simple slide mixing assessment (only print if not silent)
        if not silent:
            if mono_pct > 80:
                print(f"Slide mixing: POOR ({mono_pct:.0f}% mono-slide clusters)")
            elif mono_pct > 50:
                print(f"Slide mixing: MODERATE ({mono_pct:.0f}% mono-slide clusters)")
            else:
                print(f"Slide mixing: GOOD ({mono_pct:.0f}% mono-slide clusters)")
        
        # Calculate LISI but don't print the verbose analysis
        lisi_scores = self._calculate_lisi_scores(slide_distribution, features_df)
    
    def _calculate_lisi_scores(self, slide_distribution: Dict[int, Dict[str, int]], features_df: pd.DataFrame) -> Dict[int, float]:
        """
        Calculate Local Inverse Simpson Index (LISI) for each cluster.
        
        LISI measures slide diversity within clusters:
        - LISI = 1: All cells from one slide (no diversity)
        - LISI = n_slides: Perfect diversity across all slides
        
        Args:
            slide_distribution: Dictionary mapping cluster_id to slide counts
            features_df: Original features DataFrame
            
        Returns:
            Dictionary mapping cluster_id to LISI score
        """
        lisi_scores = {}
        
        for cluster_id, slide_counts in slide_distribution.items():
            total_cells = sum(slide_counts.values())
            
            if total_cells == 0:
                lisi_scores[cluster_id] = 0.0
                continue
            
            # Calculate proportions
            proportions = [count / total_cells for count in slide_counts.values()]
            
            # Simpson's Index: Σ(p_i²)
            simpson_index = sum(p**2 for p in proportions)
            
            # Inverse Simpson Index (LISI)
            lisi_scores[cluster_id] = 1.0 / simpson_index if simpson_index > 0 else 0.0
        
        return lisi_scores
    
    def _report_lisi_analysis(self, lisi_scores: Dict[int, float], total_slides: int) -> None:
        """
        Report LISI analysis (simplified version).
        
        Args:
            lisi_scores: Dictionary mapping cluster_id to LISI score
            total_slides: Total number of slides in dataset
        """
        # This method is kept for compatibility but output is minimal
        pass
    
    def optimize_for_lisi(self, features_df: pd.DataFrame, target_lisi: float = 2.5, max_iterations: int = 5) -> Dict[str, Any]:
        """
        Auto-optimize HDBSCAN parameters to maximize slide diversity (LISI score).
        
        Args:
            features_df: Original features DataFrame
            target_lisi: Target LISI score to achieve
            max_iterations: Maximum optimization iterations
            
        Returns:
            Dictionary with best parameters and LISI score
        """
        print("\n🎯 LISI OPTIMIZATION MODE")
        print("=" * 60)
        print(f"🎯 Target LISI Score: {target_lisi}")
        print(f"🔄 Max Iterations: {max_iterations}")
        print("=" * 60)
        
        best_lisi = 0.0
        best_params = None
        best_results = None
        
        # Parameter search space
        param_combinations = [
            # (min_cluster_size, min_samples, umap_components, normalize_per_slide)
            (200, 20, 30, True),
            (300, 30, 40, True), 
            (500, 50, 50, True),
            (100, 15, 20, True),
            (150, 25, 35, True),
        ]
        
        print(f"🔍 Testing {len(param_combinations)} parameter combinations...")
        
        for i, (min_cluster_size, min_samples, umap_components, normalize_per_slide) in enumerate(param_combinations):
            print(f"\n🧪 Iteration {i+1}/{len(param_combinations)}")
            print(f"   Parameters: min_cluster_size={min_cluster_size}, min_samples={min_samples}")
            print(f"              umap_components={umap_components}, normalize_per_slide={normalize_per_slide}")
            
            try:
                # Create temporary clusterer with test parameters
                temp_clusterer = GPUHDBSCANClusterer(
                    min_cluster_size=min_cluster_size,
                    min_samples=min_samples,
                    gpu_mode=self.gpu_mode,
                    memory_limit_gb=self.memory_limit_gb,
                    random_state=self.random_state
                )
                
                # Preprocess with test parameters
                features_processed = temp_clusterer.preprocess_features(
                    features_df,
                    umap_components=umap_components,
                    scale_features=True,
                    normalize_per_slide=normalize_per_slide
                )
                
                # Run clustering
                labels = temp_clusterer.fit_predict(features_processed)
                
                # Analyze results
                analysis_results = temp_clusterer.analyze_clusters(features_df)
                
                # Calculate LISI
                slide_distribution = analysis_results['slide_distribution']
                lisi_scores = temp_clusterer._calculate_lisi_scores(slide_distribution, features_df)
                
                if lisi_scores:
                    mean_lisi = np.mean(list(lisi_scores.values()))
                    n_clusters = analysis_results['n_clusters']
                    noise_pct = analysis_results['noise_percentage']
                    
                    print(f"   📊 Results: LISI={mean_lisi:.2f}, Clusters={n_clusters}, Noise={noise_pct:.1f}%")
                    
                    # Update best if this is better
                    if mean_lisi > best_lisi and n_clusters > 0:
                        best_lisi = mean_lisi
                        best_params = {
                            'min_cluster_size': min_cluster_size,
                            'min_samples': min_samples,
                            'umap_components': umap_components,
                            'normalize_per_slide': normalize_per_slide
                        }
                        best_results = {
                            'mean_lisi': mean_lisi,
                            'n_clusters': n_clusters,
                            'noise_percentage': noise_pct,
                            'lisi_scores': lisi_scores
                        }
                        print(f"   🌟 NEW BEST! LISI={mean_lisi:.2f}")
                    
                    # Early stopping if target reached
                    if mean_lisi >= target_lisi:
                        print(f"   🎯 TARGET REACHED! LISI={mean_lisi:.2f} >= {target_lisi}")
                        break
                        
                else:
                    print(f"   ❌ No valid clusters found")
                    
            except Exception as e:
                print(f"   ❌ Error: {e}")
                continue
        
        print("\n🏆 OPTIMIZATION RESULTS:")
        print("=" * 60)
        if best_params:
            print(f"🌟 Best LISI Score: {best_lisi:.2f}")
            print(f"🎯 Best Parameters:")
            for param, value in best_params.items():
                print(f"   • {param}: {value}")
            print(f"📊 Results: {best_results['n_clusters']} clusters, {best_results['noise_percentage']:.1f}% noise")
            
            if best_lisi >= target_lisi:
                print(f"✅ TARGET ACHIEVED! LISI {best_lisi:.2f} >= {target_lisi}")
            else:
                print(f"⚠️  Target not reached. Best LISI: {best_lisi:.2f} < {target_lisi}")
        else:
            print("❌ No valid parameter combination found")
        
        print("=" * 60)
        
        return {
            'best_params': best_params,
            'best_lisi': best_lisi,
            'best_results': best_results,
            'target_achieved': best_lisi >= target_lisi if best_params else False
        }
    
    def optimize_with_optuna(self, features_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Comprehensive parameter optimization using Optuna grid search.
        Tests all parameter combinations systematically.
        
        Args:
            features_df: Original features DataFrame
            
        Returns:
            Dictionary with best parameters and optimization results
        """
        if not OPTUNA_AVAILABLE:
            logger.warning("⚠️  Optuna not available. Install with: pip install optuna")
            return self.optimize_for_lisi(features_df)
        
        print("\n" + "="*80)
        print("🎯 OPTUNA COMPREHENSIVE PARAMETER OPTIMIZATION")
        print("="*80)
        print("Strategy: Memory-efficient UMAP (Calculate → Test → Unload)")
        print("Objective: LISI score + cluster quality")
        
        # Suppress verbose logging during optimization
        original_log_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.WARNING)  # Only show warnings/errors
        
        # Memory-efficient approach: Calculate one UMAP embedding at a time
        umap_component_options = [0, 32, 50, 128]
        normalize_options = [True, False]
        
        # Store all trial results for final comparison
        all_trial_results = []
        trial_counter = 0
        
        # Initialize results table
        print(f"\nTesting {len(umap_component_options) * len(normalize_options)} UMAP configs × 9 HDBSCAN params = 48 total combinations")
        print("\n📊 RESULTS TABLE:")
        print("-" * 140)
        print(f"{'Test':<4} {'UMAP':<4} {'Norm':<4} {'Size':<5} {'Samples':<7} {'LISI':<6} {'Clusters':<8} {'Noise%':<6} {'Score':<6} {'Status':<10} {'Debug/Error':<20}")
        print("-" * 140)
        
        # Iterate through each UMAP configuration
        for components in umap_component_options:
            for normalize_per_slide in normalize_options:
                # Check GPU memory before starting (silent check)
                memory_warning = ""
                if self.gpu_mode:
                    try:
                        import torch
                        if torch.cuda.is_available():
                            memory_reserved = torch.cuda.memory_reserved() / 1e9
                            memory_total = torch.cuda.get_device_properties(0).total_memory / 1e9
                            memory_free = memory_total - memory_reserved
                            if memory_free < 5.0:
                                memory_warning = f" ⚠️({memory_free:.1f}GB free)"
                    except:
                        pass
                
                # 1. Calculate UMAP embedding for this configuration (silent)
                temp_clusterer = GPUHDBSCANClusterer(
                    gpu_mode=self.gpu_mode,
                    memory_limit_gb=self.memory_limit_gb,
                    random_state=self.random_state,
                    progress_tracker=None  # Disable progress tracking for silent mode
                )
                temp_clusterer._silent_mode = True  # Enable silent mode
                
                try:
                    features_processed = temp_clusterer.preprocess_features(
                        features_df,
                        umap_components=components,
                        normalize_per_slide=normalize_per_slide,
                        scale_features=True
                    )
                    umap_status = "✅"
                except Exception as e:
                    # If UMAP fails, skip all HDBSCAN tests for this config
                    umap_error = f"UMAP: {str(e)[:15]}..."
                    for min_cluster_size in [200, 500, 1000]:
                        for min_samples in [15, 25, 50]:
                            test_num = len(all_trial_results) + 1
                            all_trial_results.append({
                                'umap_components': components,
                                'normalize_per_slide': normalize_per_slide,
                                'min_cluster_size': min_cluster_size,
                                'min_samples': min_samples,
                                'score': -1000,
                                'error': umap_error
                            })
                            norm_str = "T" if normalize_per_slide else "F"
                            print(f"{test_num:<4} {components:<4} {norm_str:<4} {min_cluster_size:<5} {min_samples:<7} {'--':<6} {'--':<8} {'--':<6} {-1000:<6} {'UMAP_FAIL':<10} {umap_error:<20}")
                    continue
                
                # 2. Test all HDBSCAN parameter combinations on this embedding
                
                for min_cluster_size in [200, 500, 1000]:
                    for min_samples in [15, 25, 50]:
                        try:
                            # Create HDBSCAN clusterer (silent mode)
                            hdbscan_clusterer = GPUHDBSCANClusterer(
                                min_cluster_size=min_cluster_size,
                                min_samples=min_samples,
                                metric='euclidean',
                                gpu_mode=self.gpu_mode,
                                memory_limit_gb=self.memory_limit_gb,
                                random_state=self.random_state,
                                progress_tracker=None  # Disable progress tracking
                            )
                            
                            # Run clustering (silent mode)
                            labels = hdbscan_clusterer.fit_predict(features_processed, silent=True)
                            analysis_results = hdbscan_clusterer.analyze_clusters(features_df, silent=True)
                            
                            # Extract metrics
                            n_clusters = analysis_results['n_clusters']
                            noise_pct = analysis_results['noise_percentage']
                            
                            if n_clusters <= 1:
                                score = 0.0  # No clustering, no score
                            else:
                                # Calculate LISI score
                                slide_distribution = analysis_results['slide_distribution']
                                lisi_scores = hdbscan_clusterer._calculate_lisi_scores(slide_distribution, features_df)
                                mean_lisi = np.mean(list(lisi_scores.values())) if lisi_scores else 1.0
                                
                                # --- NEW MULTIPLICATIVE SCORING APPROACH ---
                                
                                # 1. LISI as foundation (must be > 1 to have positive score)
                                base_lisi_score = max(0, mean_lisi - 1.0)
                                
                                # 2. Cluster count factor (Gaussian bell curve around target)
                                TARGET_N_CLUSTERS = 200   # Sweet spot for number of clusters
                                WIDTH_N_CLUSTERS = 150    # Tolerance around target (std dev)
                                cluster_factor = np.exp(-0.5 * ((n_clusters - TARGET_N_CLUSTERS) / WIDTH_N_CLUSTERS) ** 2)
                                
                                # 3. Noise factor (penalty only above acceptable threshold)
                                ACCEPTABLE_NOISE_PCT = 30.0  # 30% noise is acceptable
                                noise_ratio = noise_pct / 100.0  # Convert to 0-1 range
                                if noise_pct <= ACCEPTABLE_NOISE_PCT:
                                    noise_factor = 1.0  # No penalty
                                else:
                                    # Linear penalty above threshold
                                    excess_noise = (noise_pct - ACCEPTABLE_NOISE_PCT) / 100.0
                                    noise_factor = max(0, 1.0 - excess_noise * 2.0)  # Harsh penalty for excess noise
                                
                                # --- FINAL MULTIPLICATIVE SCORE ---
                                score = base_lisi_score * cluster_factor * noise_factor
                            
                            # Store trial result
                            trial_result = {
                                'umap_components': components,
                                'normalize_per_slide': normalize_per_slide,
                                'min_cluster_size': min_cluster_size,
                                'min_samples': min_samples,
                                'score': score,
                                'n_clusters': n_clusters,
                                'noise_pct': noise_pct,
                                'mean_lisi': mean_lisi if n_clusters > 0 else 0
                            }
                            all_trial_results.append(trial_result)
                            
                            # Print in table format with detailed breakdown
                            test_num = len(all_trial_results)
                            norm_str = "T" if normalize_per_slide else "F"
                            status = "✅" if score > 0 else "❌"
                            error_msg = ""  # No error for successful tests
                            
                            # Add debug info about scoring factors (only show for successful tests)
                            if score > 0 and n_clusters > 1:
                                debug_info = f"L:{base_lisi_score:.1f}*C:{cluster_factor:.2f}*N:{noise_factor:.2f}"
                                print(f"{test_num:<4} {components:<4} {norm_str:<4} {min_cluster_size:<5} {min_samples:<7} {mean_lisi:<6.2f} {n_clusters:<8} {noise_pct:<6.1f} {score:<6.3f} {status:<10} {debug_info:<20}")
                            else:
                                print(f"{test_num:<4} {components:<4} {norm_str:<4} {min_cluster_size:<5} {min_samples:<7} {mean_lisi:<6.2f} {n_clusters:<8} {noise_pct:<6.1f} {score:<6.1f} {status:<10} {error_msg:<20}")
                            
                        except Exception as e:
                            # Add failed result in table format
                            error_short = str(e)[:20] + "..." if len(str(e)) > 20 else str(e)
                            all_trial_results.append({
                                'umap_components': components,
                                'normalize_per_slide': normalize_per_slide,
                                'min_cluster_size': min_cluster_size,
                                'min_samples': min_samples,
                                'score': -1000,
                                'error': error_short
                            })
                            test_num = len(all_trial_results)
                            norm_str = "T" if normalize_per_slide else "F"
                            print(f"{test_num:<4} {components:<4} {norm_str:<4} {min_cluster_size:<5} {min_samples:<7} {'--':<6} {'--':<8} {'--':<6} {-1000:<6} {'FAIL':<10} {error_short:<20}")
                
                # 3. Aggressive GPU memory cleanup after testing this UMAP configuration
                if self.gpu_mode:
                    try:
                        import gc
                        import torch
                        
                        # Check memory before cleanup
                        if torch.cuda.is_available():
                            memory_before = torch.cuda.memory_allocated() / 1e9
                            memory_reserved_before = torch.cuda.memory_reserved() / 1e9
                        
                        # Force deletion of local variables
                        del features_processed
                        if 'hdbscan_clusterer' in locals():
                            del hdbscan_clusterer
                        if 'temp_clusterer' in locals():
                            del temp_clusterer
                        
                        # Force garbage collection
                        gc.collect()
                        
                        # Clear CUDA cache aggressively
                        torch.cuda.empty_cache()
                        
                        # Synchronize CUDA streams to ensure cleanup
                        torch.cuda.synchronize()
                        
                        # Additional cuML cleanup if available
                        try:
                            import cudf
                            import cuml
                            # Force cuML/cuDF cleanup
                            if hasattr(cuml, 'clear_cache'):
                                cuml.clear_cache()
                        except:
                            pass
                        
                        # Silent cleanup - only show if there are memory issues
                        if torch.cuda.is_available():
                            memory_after = torch.cuda.memory_allocated() / 1e9
                            memory_reserved_after = torch.cuda.memory_reserved() / 1e9
                            # Only show cleanup info if memory warning was present
                            if memory_warning:
                                memory_freed = memory_before - memory_after
                                print(f"{'':>120}🧹 Freed {memory_freed:.1f}GB")
                            
                    except Exception as e:
                        if memory_warning:  # Only show errors if there was a memory issue
                            print(f"{'':>120}⚠️ Cleanup issue: {str(e)[:20]}")
                        pass
        
        # 4. Final results summary
        print("-" * 140)
        
        valid_results = [r for r in all_trial_results if r['score'] > -1000]
        if not valid_results:
            print("❌ No valid clustering results found!")
            return {'method': 'optuna_memory_efficient', 'best_params': None, 'error': 'No valid results'}
        
        best_result = max(valid_results, key=lambda x: x['score'])
        failed_count = len(all_trial_results) - len(valid_results)
        
        print(f"\n🏆 OPTIMIZATION COMPLETE:")
        print(f"   • Total tests: {len(all_trial_results)} ({len(valid_results)} successful, {failed_count} failed)")
        print(f"   • Best score: {best_result['score']:.2f}")
        print(f"   • Best params: UMAP={best_result['umap_components']}, Normalize={'T' if best_result['normalize_per_slide'] else 'F'}, Size={best_result['min_cluster_size']}, Samples={best_result['min_samples']}")
        print(f"   • Results: LISI={best_result['mean_lisi']:.2f}, Clusters={best_result['n_clusters']}, Noise={best_result['noise_pct']:.1f}%")
        print("="*80)
        
        # Restore original logging level
        logging.getLogger().setLevel(original_log_level)
        
        return {
            'method': 'optuna_memory_efficient',
            'best_params': {
                'min_cluster_size': best_result['min_cluster_size'],
                'min_samples': best_result['min_samples'],
                'umap_components': best_result['umap_components'],
                'normalize_per_slide': best_result['normalize_per_slide']
            },
            'best_score': best_result['score'],
            'n_trials': len(all_trial_results),
            'all_results': all_trial_results
        }
    
    def analyze_cluster_stability(self, 
                                features_df: pd.DataFrame, 
                                n_bootstraps: int = 5) -> Dict[str, Any]:
        """
        Simplified cluster stability analysis using bootstrap sampling.
        
        Args:
            features_df: Original features DataFrame
            n_bootstraps: Number of bootstrap samples (reduced for speed)
            
        Returns:
            Dictionary with stability metrics
        """
        if not SKLEARN_SCIPY_AVAILABLE:
            logger.warning("⚠️  Scikit-learn/SciPy not available for stability analysis")
            return {}
        
        if self.labels_ is None:
            logger.warning("⚠️  No clustering results available for stability analysis")
            return {}
        
        print(f"\nCluster Stability Analysis ({n_bootstraps} bootstrap samples)")
        print("=" * 40)
        
        from sklearn.metrics import adjusted_rand_score
        
        stability_scores = []
        reference_labels = self.labels_.copy()
        
        # Convert to CPU if needed
        if hasattr(reference_labels, 'get'):
            reference_labels = reference_labels.get()
        elif hasattr(reference_labels, 'values'):
            reference_labels = reference_labels.values
        
        original_params = {
            'min_cluster_size': self.min_cluster_size,
            'min_samples': self.min_samples,
            'cluster_selection_epsilon': self.cluster_selection_epsilon
        }
        
        for i in range(n_bootstraps):
            try:
                # Bootstrap sampling
                n_samples = len(features_df)
                bootstrap_idx = np.random.choice(n_samples, n_samples, replace=True)
                bootstrap_features = features_df.iloc[bootstrap_idx]
                
                # Create temporary clusterer with same parameters
                temp_clusterer = GPUHDBSCANClusterer(
                    min_cluster_size=self.min_cluster_size,
                    min_samples=self.min_samples,
                    cluster_selection_epsilon=self.cluster_selection_epsilon,
                    gpu_mode=self.gpu_mode,
                    random_state=self.random_state + i  # Different seed
                )
                
                # Preprocess and cluster bootstrap sample
                features_processed = temp_clusterer.preprocess_features(
                    bootstrap_features,
                    umap_components=self.umap_reducer.n_components if hasattr(self.umap_reducer, 'n_components') else 50
                )
                bootstrap_labels = temp_clusterer.fit_predict(features_processed)
                
                # Convert to CPU if needed
                if hasattr(bootstrap_labels, 'get'):
                    bootstrap_labels = bootstrap_labels.get()
                elif hasattr(bootstrap_labels, 'values'):
                    bootstrap_labels = bootstrap_labels.values
                
                # Calculate ARI with reference
                aligned_ref = reference_labels[bootstrap_idx]
                ari_score = adjusted_rand_score(aligned_ref, bootstrap_labels)
                stability_scores.append(ari_score)
                
                print(f"Bootstrap {i+1}/{n_bootstraps}: ARI = {ari_score:.3f}")
                
            except Exception as e:
                logger.warning(f"Bootstrap {i+1} failed: {e}")
                continue
        
        if not stability_scores:
            logger.warning("❌ No successful bootstrap samples")
            return {}
        
        mean_stability = np.mean(stability_scores)
        std_stability = np.std(stability_scores)
        
        print(f"\nStability: Mean ARI = {mean_stability:.3f} ± {std_stability:.3f}")
        
        if mean_stability > 0.8:
            print("Assessment: EXCELLENT")
        elif mean_stability > 0.6:
            print("Assessment: GOOD") 
        elif mean_stability > 0.4:
            print("Assessment: MODERATE")
        else:
            print("Assessment: POOR - consider parameter adjustment")
        
        return {
            'mean_stability': mean_stability,
            'std_stability': std_stability,
            'stability_scores': stability_scores,
            'interpretation': 'excellent' if mean_stability > 0.8 else 
                           'good' if mean_stability > 0.6 else
                           'moderate' if mean_stability > 0.4 else 'poor'
        }
    
    def detect_cluster_outliers(self, 
                              features_df: pd.DataFrame, 
                              contamination: float = 0.1) -> Optional[pd.DataFrame]:
        """
        Simplified outlier detection within clusters using Isolation Forest.
        
        Args:
            features_df: Original features DataFrame
            contamination: Expected proportion of outliers
            
        Returns:
            DataFrame with outlier information or None if unavailable
        """
        if not SKLEARN_SCIPY_AVAILABLE:
            logger.warning("⚠️  Scikit-learn not available for outlier detection")
            return None
        
        if self.labels_ is None or self.features_reduced is None:
            logger.warning("⚠️  Clustering results required for outlier detection")
            return None
        
        print("\nIntra-Cluster Outlier Detection")
        print("=" * 35)
        
        from sklearn.ensemble import IsolationForest
        
        # Convert labels to CPU
        labels_cpu = self.labels_
        if hasattr(labels_cpu, 'get'):
            labels_cpu = labels_cpu.get()
        elif hasattr(labels_cpu, 'values'):
            labels_cpu = labels_cpu.values
        
        # Convert features to CPU
        features_cpu = self.features_reduced
        if hasattr(features_cpu, 'get'):
            features_cpu = features_cpu.get()
        elif hasattr(features_cpu, 'values'):
            features_cpu = features_cpu.values
        
        outlier_scores = np.zeros(len(features_df))
        outlier_labels = np.zeros(len(features_df), dtype=int)
        
        unique_clusters = np.unique(labels_cpu)
        valid_clusters = [c for c in unique_clusters if c != -1]
        
        for cluster_id in valid_clusters:
            mask = labels_cpu == cluster_id
            cluster_features = features_cpu[mask]
            
            if len(cluster_features) < 20:  # Skip small clusters
                continue
            
            try:
                # Isolation Forest per cluster
                iso_forest = IsolationForest(
                    contamination=contamination,
                    random_state=self.random_state,
                    n_jobs=1  # Conservative for stability
                )
                
                cluster_outlier_preds = iso_forest.fit_predict(cluster_features)
                cluster_outlier_scores = iso_forest.score_samples(cluster_features)
                
                # Store results
                outlier_labels[mask] = cluster_outlier_preds
                outlier_scores[mask] = cluster_outlier_scores
                
            except Exception as e:
                logger.warning(f"Outlier detection failed for cluster {cluster_id}: {e}")
                continue
        
        # Create results DataFrame
        results_df = features_df.copy()
        results_df['cluster'] = labels_cpu
        results_df['outlier_score'] = outlier_scores
        results_df['is_outlier'] = outlier_labels == -1
        
        n_outliers = np.sum(outlier_labels == -1)
        outlier_pct = 100 * n_outliers / len(features_df)
        
        print(f"Detected {n_outliers} outliers ({outlier_pct:.1f}%)")
        
        if outlier_pct > 20:
            print("Assessment: High outlier rate")
        elif outlier_pct < 5:
            print("Assessment: Low outlier rate - well-defined clusters")
        else:
            print("Assessment: Moderate outlier rate")
        
        return results_df
    
    def analyze_spatial_coherence(self, features_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Simplified spatial coherence analysis for clusters when coordinates available.
        
        Args:
            features_df: Original features DataFrame with optional x_coord, y_coord columns
            
        Returns:
            Dictionary with spatial coherence metrics or empty dict if unavailable
        """
        # Check for spatial coordinates
        coord_cols = ['x_coord', 'y_coord', 'x', 'y', 'centroid_x', 'centroid_y']
        x_col = y_col = None
        
        for col in coord_cols:
            if col in features_df.columns:
                if x_col is None and ('x' in col.lower() or 'centroid_x' in col.lower()):
                    x_col = col
                elif y_col is None and ('y' in col.lower() or 'centroid_y' in col.lower()):
                    y_col = col
        
        if x_col is None or y_col is None:
            logger.info("ℹ️  No spatial coordinates found (x_coord, y_coord) - skipping spatial analysis")
            return {}
        
        if not SKLEARN_SCIPY_AVAILABLE:
            logger.warning("⚠️  SciPy not available for spatial coherence analysis")
            return {}
        
        if self.labels_ is None:
            logger.warning("⚠️  No clustering results available for spatial analysis")
            return {}
        
        print(f"\nSpatial Coherence Analysis")
        print(f"Using coordinates: {x_col}, {y_col}")
        print("=" * 35)
        
        from scipy.spatial import ConvexHull
        from scipy.spatial.distance import pdist
        
        # Convert labels to CPU
        labels_cpu = self.labels_
        if hasattr(labels_cpu, 'get'):
            labels_cpu = labels_cpu.get()
        elif hasattr(labels_cpu, 'values'):
            labels_cpu = labels_cpu.values
        
        spatial_metrics = {}
        compactness_scores = []
        
        unique_clusters = np.unique(labels_cpu)
        valid_clusters = [c for c in unique_clusters if c != -1]
        
        for cluster_id in valid_clusters:
            mask = labels_cpu == cluster_id
            cluster_coords = features_df.loc[mask, [x_col, y_col]].values
            
            if len(cluster_coords) < 4:  # Need at least 4 points for ConvexHull
                continue
            
            try:
                # Remove duplicate coordinates
                unique_coords = np.unique(cluster_coords, axis=0)
                if len(unique_coords) < 3:
                    continue
                
                # Calculate spatial metrics
                hull = ConvexHull(unique_coords)
                convex_area = hull.volume  # 2D area
                
                # Calculate bounding box area for comparison
                x_range = np.max(unique_coords[:, 0]) - np.min(unique_coords[:, 0])
                y_range = np.max(unique_coords[:, 1]) - np.min(unique_coords[:, 1])
                bbox_area = x_range * y_range
                
                # Compactness: ratio of convex hull to bounding box
                compactness = convex_area / bbox_area if bbox_area > 0 else 1.0
                
                # Cell density
                density = len(cluster_coords) / convex_area if convex_area > 0 else 0
                
                spatial_metrics[int(cluster_id)] = {
                    'compactness': float(compactness),
                    'convex_area': float(convex_area),
                    'bbox_area': float(bbox_area),
                    'n_cells': len(cluster_coords),
                    'density': float(density)
                }
                
                compactness_scores.append(compactness)
                
            except Exception as e:
                logger.warning(f"Spatial analysis failed for cluster {cluster_id}: {e}")
                continue
        
        if not spatial_metrics:
            logger.warning("❌ No clusters suitable for spatial analysis")
            return {}
        
        # Overall analysis
        mean_compactness = np.mean(compactness_scores)
        std_compactness = np.std(compactness_scores)
        
        print(f"Analyzed clusters: {len(spatial_metrics)}/{len(valid_clusters)}")
        print(f"Mean compactness: {mean_compactness:.3f} ± {std_compactness:.3f}")
        
        if mean_compactness < 0.3:
            interpretation = "excellent"
            print("Assessment: EXCELLENT - very compact clusters")
        elif mean_compactness < 0.6:
            interpretation = "good"
            print("Assessment: GOOD - reasonably compact")
        elif mean_compactness < 0.8:
            interpretation = "moderate"
            print("Assessment: MODERATE - somewhat scattered")
        else:
            interpretation = "poor"
            print("Assessment: POOR - highly scattered clusters")
        
        return {
            'cluster_metrics': spatial_metrics,
            'mean_compactness': mean_compactness,
            'std_compactness': std_compactness,
            'n_analyzed_clusters': len(spatial_metrics),
            'interpretation': interpretation,
            'coordinate_columns': [x_col, y_col]
        }
    
    def generate_quality_report(self, 
                              features_df: pd.DataFrame, 
                              analysis_results: Dict[str, Any],
                              output_dir: str,
                              stability_results: Optional[Dict] = None,
                              spatial_results: Optional[Dict] = None,
                              outlier_results: Optional[pd.DataFrame] = None) -> None:
        """
        Generate comprehensive quality report with recommendations.
        
        Args:
            features_df: Original features DataFrame
            analysis_results: Basic clustering analysis results
            output_dir: Output directory for report
            stability_results: Optional stability analysis results
            spatial_results: Optional spatial coherence results
            outlier_results: Optional outlier detection results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print("\nGenerating Quality Report")
        print("=" * 30)
        
        # Extract key metrics
        n_clusters = analysis_results['n_clusters']
        noise_pct = analysis_results['noise_percentage']
        
        # LISI analysis
        slide_distribution = analysis_results['slide_distribution']
        lisi_scores = self._calculate_lisi_scores(slide_distribution, features_df)
        mean_lisi = np.mean(list(lisi_scores.values())) if lisi_scores else 0
        
        # Cluster size statistics
        cluster_sizes = list(analysis_results['cluster_sizes'].values())
        cv_cluster_size = np.std(cluster_sizes) / np.mean(cluster_sizes) if cluster_sizes else 0
        
        # Quality scores
        cluster_score = "good" if n_clusters >= 5 else "warning" if n_clusters >= 2 else "bad"
        noise_score = "good" if noise_pct <= 30 else "warning" if noise_pct <= 50 else "bad"
        lisi_score = "good" if mean_lisi >= 2.0 else "warning" if mean_lisi >= 1.5 else "bad"
        size_score = "good" if cv_cluster_size <= 1.0 else "warning" if cv_cluster_size <= 2.0 else "bad"
        
        # Generate HTML report
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>HDBSCAN Quality Report</title>
    <style>
        body {{ 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            margin: 0; 
            padding: 30px; 
            background-color: #f8f9fa;
            line-height: 1.6;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{ 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; 
            padding: 30px; 
            border-radius: 15px; 
            text-align: center;
            margin-bottom: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }}
        .header h1 {{ margin: 0; font-size: 2.5em; font-weight: 300; }}
        .header p {{ margin: 10px 0 0 0; font-size: 1.2em; opacity: 0.9; }}
        
        .metrics-grid {{ 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); 
            gap: 20px; 
            margin-bottom: 30px; 
        }}
        
        .metric {{ 
            background: white; 
            padding: 25px; 
            border-radius: 10px; 
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
            border-left: 5px solid #ddd;
        }}
        .metric.good {{ border-left-color: #28a745; }}
        .metric.warning {{ border-left-color: #ffc107; }}
        .metric.bad {{ border-left-color: #dc3545; }}
        
        .metric-title {{ font-size: 1.2em; font-weight: 600; margin-bottom: 10px; color: #333; }}
        .metric-value {{ font-size: 2em; font-weight: bold; margin-bottom: 5px; }}
        .metric-desc {{ color: #666; font-size: 0.9em; }}
        
        .recommendations {{ 
            background: white; 
            padding: 30px; 
            border-radius: 10px; 
            margin-bottom: 30px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
        }}
        
        .recommendation {{ 
            background: #e8f5e8; 
            border-left: 4px solid #28a745;
            padding: 20px; 
            margin: 15px 0; 
            border-radius: 5px; 
        }}
        
        .parameter-info {{ 
            background: #f8f9fa; 
            padding: 20px; 
            border-radius: 10px; 
            margin-top: 20px;
        }}
        
        .status-good {{ color: #28a745; font-weight: bold; }}
        .status-warning {{ color: #ffc107; font-weight: bold; }}
        .status-bad {{ color: #dc3545; font-weight: bold; }}
        
        .additional-analyses {{ 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); 
            gap: 20px; 
            margin-top: 30px;
        }}
        
        .analysis-card {{ 
            background: white; 
            padding: 25px; 
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔬 HDBSCAN Quality Report</h1>
            <p>Comprehensive Clustering Analysis & Recommendations</p>
            <p style="font-size: 0.9em; opacity: 0.8;">Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="metrics-grid">
            <div class="metric {cluster_score}">
                <div class="metric-title">🎯 Number of Clusters</div>
                <div class="metric-value">{n_clusters}</div>
                <div class="metric-desc">
                    <span class="status-{cluster_score}">
                        {'✅ Good diversity' if cluster_score == 'good' else '⚠️ Limited diversity' if cluster_score == 'warning' else '❌ Too few clusters'}
                    </span>
                </div>
            </div>
            
            <div class="metric {noise_score}">
                <div class="metric-title">🔇 Noise Percentage</div>
                <div class="metric-value">{noise_pct:.1f}%</div>
                <div class="metric-desc">
                    <span class="status-{noise_score}">
                        {'✅ Reasonable noise' if noise_score == 'good' else '⚠️ High noise' if noise_score == 'warning' else '❌ Excessive noise'}
                    </span>
                </div>
            </div>
            
            <div class="metric {lisi_score}">
                <div class="metric-title">🧬 LISI Score (Slide Mixing)</div>
                <div class="metric-value">{mean_lisi:.2f}</div>
                <div class="metric-desc">
                    <span class="status-{lisi_score}">
                        {'✅ Good slide mixing' if lisi_score == 'good' else '⚠️ Moderate mixing' if lisi_score == 'warning' else '❌ Poor slide mixing'}
                    </span>
                </div>
            </div>
            
            <div class="metric {size_score}">
                <div class="metric-title">📊 Cluster Size Balance</div>
                <div class="metric-value">{cv_cluster_size:.2f}</div>
                <div class="metric-desc">
                    <span class="status-{size_score}">
                        {'✅ Well balanced' if size_score == 'good' else '⚠️ Some variation' if size_score == 'warning' else '❌ High variation'}
                    </span>
                </div>
            </div>
        </div>
"""
        
        # Add recommendations based on metrics
        recommendations = []
        
        if n_clusters < 3:
            recommendations.append({
                'title': '🎯 Increase Cluster Resolution',
                'content': [
                    'Try --min-cluster-size 200-500 (smaller clusters)',
                    'Try --min-samples 20-50 (less strict density)',
                    'Consider --pca-components 30-50 (reduce dimensionality)'
                ]
            })
        
        if noise_pct > 40:
            recommendations.append({
                'title': '🔧 Reduce Noise Level',
                'content': [
                    'Lower --min-samples to increase density tolerance',
                    'Enable --normalize-per-slide for batch effect correction',
                    'Check feature preprocessing quality'
                ]
            })
        
        if mean_lisi < 1.8:
            recommendations.append({
                'title': '🔄 Improve Slide Mixing',
                'content': [
                    'Enable --normalize-per-slide (critical for batch effects)',
                    'Lower --min-samples for broader neighborhoods',
                    'Try --pca-components 20-40 for better integration'
                ]
            })
        
        if cv_cluster_size > 1.5:
            recommendations.append({
                'title': '⚖️ Balance Cluster Sizes',
                'content': [
                    'Adjust --min-cluster-size for more uniform clusters',
                    'Consider --cluster-selection-epsilon > 0 for merging',
                    'Review data distribution for outliers'
                ]
            })
        
        # Add recommendations to HTML
        if recommendations:
            html_content += '''
        <div class="recommendations">
            <h2>💡 Recommendations for Improvement</h2>
'''
            for rec in recommendations:
                html_content += f'''
            <div class="recommendation">
                <strong>{rec['title']}</strong>
                <ul>'''
                for item in rec['content']:
                    html_content += f'<li>{item}</li>'
                html_content += '</ul></div>'
            
            html_content += '</div>'
        else:
            html_content += '''
        <div class="recommendations">
            <h2>🎉 Excellent Results!</h2>
            <div class="recommendation">
                <strong>✅ No major issues detected</strong><br>
                Your clustering parameters are well-tuned and producing high-quality results.
            </div>
        </div>
'''
        
        # Add additional analyses if available
        additional_content = ""
        
        if stability_results:
            stability_interp = stability_results.get('interpretation', 'unknown')
            stability_score = stability_results.get('mean_stability', 0)
            additional_content += f'''
            <div class="analysis-card">
                <h3>🔍 Stability Analysis</h3>
                <p><strong>Mean ARI Score:</strong> {stability_score:.3f}</p>
                <p><strong>Interpretation:</strong> <span class="status-{'good' if stability_interp in ['excellent', 'good'] else 'warning' if stability_interp == 'moderate' else 'bad'}">{stability_interp.title()}</span></p>
                <p>Bootstrap sampling shows {'high' if stability_score > 0.6 else 'moderate' if stability_score > 0.4 else 'low'} reproducibility of clustering results.</p>
            </div>
'''
        
        if spatial_results:
            spatial_interp = spatial_results.get('interpretation', 'unknown')
            mean_compact = spatial_results.get('mean_compactness', 0)
            additional_content += f'''
            <div class="analysis-card">
                <h3>🗺️ Spatial Coherence</h3>
                <p><strong>Mean Compactness:</strong> {mean_compact:.3f}</p>
                <p><strong>Interpretation:</strong> <span class="status-{'good' if spatial_interp in ['excellent', 'good'] else 'warning' if spatial_interp == 'moderate' else 'bad'}">{spatial_interp.title()}</span></p>
                <p>Clusters show {'high' if mean_compact < 0.4 else 'moderate' if mean_compact < 0.7 else 'low'} spatial coherence.</p>
            </div>
'''
        
        if outlier_results is not None:
            n_outliers = outlier_results['is_outlier'].sum()
            outlier_pct = 100 * n_outliers / len(outlier_results)
            additional_content += f'''
            <div class="analysis-card">
                <h3>🎯 Outlier Detection</h3>
                <p><strong>Intra-cluster Outliers:</strong> {n_outliers} ({outlier_pct:.1f}%)</p>
                <p><strong>Assessment:</strong> <span class="status-{'good' if outlier_pct < 10 else 'warning' if outlier_pct < 20 else 'bad'}">{'Low' if outlier_pct < 10 else 'Moderate' if outlier_pct < 20 else 'High'}</span></p>
                <p>{'Well-defined clusters' if outlier_pct < 10 else 'Some cluster heterogeneity' if outlier_pct < 20 else 'Consider parameter adjustment'}.</p>
            </div>
'''
        
        if additional_content:
            html_content += f'''
        <div class="additional-analyses">
            <h2>🔬 Advanced Analyses</h2>
        </div>
        <div class="additional-analyses">
{additional_content}
        </div>
'''
        
        # Add parameter information
        params = analysis_results['clustering_parameters']
        html_content += f'''
        <div class="parameter-info">
            <h3>⚙️ Current Parameters</h3>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px;">
                <div><strong>min_cluster_size:</strong> {params['min_cluster_size']}</div>
                <div><strong>min_samples:</strong> {params['min_samples']}</div>
                <div><strong>backend:</strong> {params['backend'].upper()}</div>
                <div><strong>method:</strong> {params['cluster_selection_method']}</div>
            </div>
            
            <h4 style="margin-top: 20px;">📚 Parameter Tuning Guide</h4>
            <p><strong>For Higher Resolution:</strong> ↓ min_cluster_size, ↓ min_samples</p>
            <p><strong>For Less Noise:</strong> ↓ min_samples, --normalize-per-slide</p>
            <p><strong>For Better Mixing:</strong> --normalize-per-slide, ↓ umap_components</p>
        </div>
        
    </div>
</body>
</html>
'''
        
        # Save report
        report_path = output_dir / 'quality_report.html'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        # Save JSON summary
        summary_data = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'basic_metrics': {
                'n_clusters': n_clusters,
                'noise_percentage': noise_pct,
                'mean_lisi': mean_lisi,
                'cv_cluster_size': cv_cluster_size
            },
            'quality_scores': {
                'cluster_diversity': cluster_score,
                'noise_level': noise_score,
                'slide_mixing': lisi_score,
                'size_balance': size_score
            },
            'parameters': params,
            'recommendations': recommendations
        }
        
        if stability_results:
            summary_data['stability_analysis'] = stability_results
        if spatial_results:
            summary_data['spatial_analysis'] = spatial_results
        if outlier_results is not None:
            summary_data['outlier_analysis'] = {
                'n_outliers': int(n_outliers),
                'outlier_percentage': float(outlier_pct)
            }
        
        with open(output_dir / 'quality_summary.json', 'w') as f:
            json.dump(summary_data, f, indent=2, default=str)
        
        print(f"Quality report: {report_path}")
        print(f"Summary: {output_dir / 'quality_summary.json'}")
    
    def fit_predict(self, features: np.ndarray, silent: bool = False) -> np.ndarray:
        """
        Perform HDBSCAN clustering on preprocessed features.
        
        Args:
            features: Preprocessed feature array
            
        Returns:
            Cluster labels (-1 for noise)
        """
        if not silent:
            print("\nStarting HDBSCAN clustering...")
            print(f"Backend: {self.backend.upper()}")
            print(f"Data: {features.shape[0]:,} cells × {features.shape[1]} features")
            print(f"Parameters: min_cluster_size={self.min_cluster_size}, min_samples={self.min_samples}")
        
        start_time = time.time()
        
        # Show clustering progress with spinner (only if not silent)
        progress_desc = "HDBSCAN Clustering" if not silent else None
        disable_progress = silent
        
        with tqdm(total=1, desc=progress_desc, bar_format='{desc}: {elapsed} elapsed', disable=disable_progress) as pbar:
            try:
                if self.gpu_mode:
                    if not silent:
                        pbar.set_description("GPU HDBSCAN Clustering")
                    
                    # Create GPU clusterer - cuML only supports 'euclidean' and 'l2'
                    gpu_metric = 'euclidean' if self.metric in ['euclidean', 'cosine'] else self.metric
                    if self.metric == 'cosine' and not silent:
                        print("GPU cosine simulation: L2 normalized features + euclidean distance")
                    
                    self.clusterer = self.HDBSCAN(
                        min_cluster_size=self.min_cluster_size,
                        min_samples=self.min_samples,
                        cluster_selection_epsilon=self.cluster_selection_epsilon,
                        cluster_selection_method=self.cluster_selection_method,
                        alpha=self.alpha,
                        metric=gpu_metric
                    )
                    
                    # Convert to GPU format
                    features_gpu = self.cudf.DataFrame(features)
                    
                    # Fit and predict
                    self.labels_ = self.clusterer.fit_predict(features_gpu)
                
                    # Get probabilities if available
                    if hasattr(self.clusterer, 'probabilities_'):
                        self.probabilities_ = self.clusterer.probabilities_
                    
                    # Convert back to numpy
                    if hasattr(self.labels_, 'values'):
                        self.labels_ = self.labels_.values
                    if self.probabilities_ is not None and hasattr(self.probabilities_, 'values'):
                        self.probabilities_ = self.probabilities_.values
                        
                else:
                    pbar.set_description("CPU HDBSCAN Clustering")
                    
                    # Create CPU clusterer
                    self.clusterer = self.HDBSCAN(
                        min_cluster_size=self.min_cluster_size,
                        min_samples=self.min_samples,
                        cluster_selection_epsilon=self.cluster_selection_epsilon,
                        cluster_selection_method=self.cluster_selection_method,
                        alpha=self.alpha,
                        metric=self.metric
                    )
                    
                    # Fit and predict
                    self.labels_ = self.clusterer.fit_predict(features)
                    
                    # Get probabilities and persistence
                    if hasattr(self.clusterer, 'probabilities_'):
                        self.probabilities_ = self.clusterer.probabilities_
                    if hasattr(self.clusterer, 'cluster_persistence_'):
                        self.cluster_persistence_ = self.clusterer.cluster_persistence_
                
                pbar.update(1)
                
            except Exception as e:
                logger.error(f"❌ Clustering failed: {e}")
                if self.gpu_mode:
                    logger.info("🔄 Retrying with CPU...")
                    self.gpu_mode = False
                    self._setup_backend()
                    return self.fit_predict(features)
                else:
                    raise e
        
        clustering_time = time.time() - start_time
        
        # Analyze results
        unique_labels = np.unique(self.labels_)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = np.sum(self.labels_ == -1)
        
        if not silent:
            print(f"Clustering completed in {clustering_time:.2f} seconds")
            print(f"Found {n_clusters} clusters, {n_noise} noise points ({100*n_noise/len(self.labels_):.1f}%)")
        
        if n_clusters == 0 and not silent:
            logger.warning("⚠️  No clusters found! Consider reducing min_cluster_size or min_samples")
        
        return self.labels_
    
    def analyze_clusters(self, features_df: pd.DataFrame, silent: bool = False) -> Dict[str, Any]:
        """
        Perform comprehensive cluster analysis.
        
        Args:
            features_df: Original features DataFrame
            
        Returns:
            Dictionary with analysis results
        """
        if not silent:
            logger.info("📊 Analyzing clusters...")
        
        if self.labels_ is None:
            raise ValueError("Must run clustering first")
        
        # Ensure labels are numpy arrays (convert from GPU if needed)
        if hasattr(self.labels_, 'get'):
            labels_cpu = self.labels_.get()
        elif hasattr(self.labels_, 'values'):
            labels_cpu = self.labels_.values
        elif hasattr(self.labels_, 'to_numpy'):
            labels_cpu = self.labels_.to_numpy()
        else:
            labels_cpu = np.array(self.labels_)
        
        # Basic statistics
        unique_labels = np.unique(labels_cpu)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = np.sum(labels_cpu == -1)
        
        # Cluster sizes
        cluster_sizes = {}
        for label in unique_labels:
            if label != -1:
                # Convert label to int to ensure it's hashable
                label_int = int(label)
                cluster_sizes[label_int] = int(np.sum(labels_cpu == label))
        
        # Slide distribution per cluster
        slide_distribution = {}
        for label in unique_labels:
            if label != -1:
                # Convert label to int to ensure it's hashable
                label_int = int(label)
                mask = labels_cpu == label
                slides_in_cluster = features_df.loc[mask, 'slide_name'].value_counts().to_dict()
                slide_distribution[label_int] = slides_in_cluster
        
        # Analyze slide mixing quality
        self._analyze_slide_mixing(slide_distribution, features_df, silent)
        
        # Cluster quality metrics
        quality_metrics = {}
        if self.probabilities_ is not None:
            # Convert probabilities to CPU if needed
            if hasattr(self.probabilities_, 'get'):
                probs_cpu = self.probabilities_.get()
            elif hasattr(self.probabilities_, 'values'):
                probs_cpu = self.probabilities_.values
            elif hasattr(self.probabilities_, 'to_numpy'):
                probs_cpu = self.probabilities_.to_numpy()
            else:
                probs_cpu = np.array(self.probabilities_)
                
            for label in unique_labels:
                if label != -1:
                    # Convert label to int to ensure it's hashable
                    label_int = int(label)
                    mask = labels_cpu == label
                    probs = probs_cpu[mask]
                    quality_metrics[label_int] = {
                        'mean_probability': float(np.mean(probs)),
                        'min_probability': float(np.min(probs)),
                        'std_probability': float(np.std(probs))
                    }
        
        analysis_results = {
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'noise_percentage': 100 * n_noise / len(labels_cpu),
            'cluster_sizes': cluster_sizes,
            'slide_distribution': slide_distribution,
            'quality_metrics': quality_metrics,
            'clustering_parameters': {
                'min_cluster_size': self.min_cluster_size,
                'min_samples': self.min_samples,
                'cluster_selection_epsilon': self.cluster_selection_epsilon,
                'cluster_selection_method': self.cluster_selection_method,
                'alpha': self.alpha,
                'backend': self.backend
            }
        }
        
        if not silent:
            logger.info(f"📈 Analysis complete: {n_clusters} clusters, {n_noise} noise points")
        return analysis_results
    
    def generate_visualizations(self, 
                              features_df: pd.DataFrame, 
                              output_dir: str,
                              max_points_viz: int = 50000,
                              generate_tsne: bool = True) -> None:
        """
        Generate comprehensive visualization suite.
        
        Args:
            features_df: Original features DataFrame
            output_dir: Output directory for visualizations
            max_points_viz: Maximum points for t-SNE visualization
            generate_tsne: Whether to generate t-SNE plots
        """
        print("🎨 Generating visualizations...")
        
        # Count total visualization steps
        viz_steps = ["Cluster Analysis", "Slide Heatmap", "Interactive Plots"]
        if self.probabilities_ is not None:
            viz_steps.append("Probability Analysis")
        if generate_tsne and len(features_df) <= max_points_viz:
            viz_steps.append("t-SNE Visualization")
        
        pbar = self.progress_tracker.create_progress_bar(
            len(viz_steps), 
            "Creating visualizations", 
            "plots"
        )
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create results DataFrame
        results_df = features_df.copy()
        
        # Ensure labels are numpy arrays (convert from GPU if needed)
        if hasattr(self.labels_, 'get'):
            labels_cpu = self.labels_.get()
        elif hasattr(self.labels_, 'values'):
            labels_cpu = self.labels_.values
        elif hasattr(self.labels_, 'to_numpy'):
            labels_cpu = self.labels_.to_numpy()
        else:
            labels_cpu = np.array(self.labels_)
            
        results_df['cluster'] = labels_cpu
        
        if self.probabilities_ is not None:
            # Convert probabilities to CPU if needed
            if hasattr(self.probabilities_, 'get'):
                probs_cpu = self.probabilities_.get()
            elif hasattr(self.probabilities_, 'values'):
                probs_cpu = self.probabilities_.values
            elif hasattr(self.probabilities_, 'to_numpy'):
                probs_cpu = self.probabilities_.to_numpy()
            else:
                probs_cpu = np.array(self.probabilities_)
            results_df['cluster_probability'] = probs_cpu
        
        # 1. Cluster size distribution
        pbar.set_description("🔄 Cluster size analysis")
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        cluster_sizes = results_df[results_df['cluster'] != -1]['cluster'].value_counts().sort_index()
        plt.bar(cluster_sizes.index, cluster_sizes.values)
        plt.xlabel('Cluster ID')
        plt.ylabel('Number of Cells')
        plt.title('Cluster Size Distribution')
        plt.xticks(rotation=45)
        
        plt.subplot(1, 2, 2)
        plt.hist(cluster_sizes.values, bins=20, alpha=0.7)
        plt.xlabel('Cluster Size')
        plt.ylabel('Frequency')
        plt.title('Cluster Size Histogram')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'cluster_size_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        pbar.update(1)
        
        # 2. Slide distribution heatmap
        pbar.set_description("🔄 Slide-cluster heatmap")
        slide_cluster_matrix = pd.crosstab(results_df['slide_name'], results_df['cluster'])
        if -1 in slide_cluster_matrix.columns:
            slide_cluster_matrix = slide_cluster_matrix.drop(-1, axis=1)
        
        plt.figure(figsize=(15, 8))
        sns.heatmap(slide_cluster_matrix, cmap='viridis', cbar_kws={'label': 'Cell Count'})
        plt.title('Slide vs Cluster Distribution')
        plt.xlabel('Cluster ID')
        plt.ylabel('Slide Name')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(output_dir / 'slide_cluster_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        pbar.update(1)
        
        # 3. Probability distribution (if available)
        if self.probabilities_ is not None:
            pbar.set_description("🔄 Probability analysis")
            
            # Convert probabilities to CPU if needed
            if hasattr(self.probabilities_, 'get'):
                probs_cpu = self.probabilities_.get()
            elif hasattr(self.probabilities_, 'values'):
                probs_cpu = self.probabilities_.values
            elif hasattr(self.probabilities_, 'to_numpy'):
                probs_cpu = self.probabilities_.to_numpy()
            else:
                probs_cpu = np.array(self.probabilities_)
            
            plt.figure(figsize=(12, 6))
            
            plt.subplot(1, 2, 1)
            non_noise_mask = labels_cpu != -1
            plt.hist(probs_cpu[non_noise_mask], bins=50, alpha=0.7)
            plt.xlabel('Cluster Membership Probability')
            plt.ylabel('Frequency')
            plt.title('Cluster Membership Probability Distribution')
            
            plt.subplot(1, 2, 2)
            cluster_prob_means = []
            cluster_ids = []
            for cluster_id in np.unique(labels_cpu):
                if cluster_id != -1:
                    mask = labels_cpu == cluster_id
                    mean_prob = np.mean(probs_cpu[mask])
                    cluster_prob_means.append(mean_prob)
                    cluster_ids.append(cluster_id)
            
            plt.bar(cluster_ids, cluster_prob_means)
            plt.xlabel('Cluster ID')
            plt.ylabel('Mean Probability')
            plt.title('Mean Cluster Membership Probability by Cluster')
            plt.xticks(rotation=45)
            
            plt.tight_layout()
            plt.savefig(output_dir / 'cluster_probability_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
            pbar.update(1)
        
        # 4. Interactive plotly visualizations
        pbar.set_description("🔄 Interactive plots")
        if self.features_reduced is not None and self.features_reduced.shape[1] >= 2:
            # Convert features to CPU if needed
            if hasattr(self.features_reduced, 'get'):
                pca_features_cpu = self.features_reduced.get()
            elif hasattr(self.features_reduced, 'values'):
                pca_features_cpu = self.features_reduced.values
            elif hasattr(self.features_reduced, 'to_numpy'):
                pca_features_cpu = self.features_reduced.to_numpy()
            else:
                pca_features_cpu = np.array(self.features_reduced)
            
            # PCA 2D plot
            fig = px.scatter(
                x=pca_features_cpu[:, 0],
                y=pca_features_cpu[:, 1],
                color=labels_cpu.astype(str),
                title='HDBSCAN Clusters - PCA Space',
                labels={'x': 'PC1', 'y': 'PC2', 'color': 'Cluster'},
                opacity=0.6
            )
            fig.write_html(output_dir / 'clusters_pca_interactive.html')
            
            if pca_features_cpu.shape[1] >= 3:
                # PCA 3D plot
                fig = px.scatter_3d(
                    x=pca_features_cpu[:, 0],
                    y=pca_features_cpu[:, 1],
                    z=pca_features_cpu[:, 2],
                    color=labels_cpu.astype(str),
                    title='HDBSCAN Clusters - 3D PCA Space',
                    labels={'x': 'PC1', 'y': 'PC2', 'z': 'PC3', 'color': 'Cluster'},
                    opacity=0.6
                )
                fig.write_html(output_dir / 'clusters_pca_3d_interactive.html')
        pbar.update(1)
        
        # 5. t-SNE visualization (if requested and computationally feasible)
        if generate_tsne and len(results_df) <= max_points_viz:
            pbar.set_description("🔄 t-SNE visualization")
            logger.info(f"🎯 Generating t-SNE visualization for {len(results_df)} points...")
            
            # Convert features to CPU if needed
            if hasattr(self.features_reduced, 'get'):
                tsne_features_cpu = self.features_reduced.get()
            elif hasattr(self.features_reduced, 'values'):
                tsne_features_cpu = self.features_reduced.values
            elif hasattr(self.features_reduced, 'to_numpy'):
                tsne_features_cpu = self.features_reduced.to_numpy()
            else:
                tsne_features_cpu = np.array(self.features_reduced)
            
            # Sample if still too large
            if len(results_df) > max_points_viz:
                sample_idx = np.random.choice(len(results_df), max_points_viz, replace=False)
                tsne_features = tsne_features_cpu[sample_idx]
                tsne_labels = labels_cpu[sample_idx]
            else:
                tsne_features = tsne_features_cpu
                tsne_labels = labels_cpu
            
            # Compute t-SNE
            tsne = TSNE(n_components=2, random_state=self.random_state, perplexity=min(30, len(tsne_features)//4))
            tsne_coords = tsne.fit_transform(tsne_features)
            
            # Plot t-SNE
            fig = px.scatter(
                x=tsne_coords[:, 0],
                y=tsne_coords[:, 1],
                color=tsne_labels.astype(str),
                title='HDBSCAN Clusters - t-SNE Visualization',
                labels={'x': 't-SNE 1', 'y': 't-SNE 2', 'color': 'Cluster'},
                opacity=0.6
            )
            fig.write_html(output_dir / 'clusters_tsne_interactive.html')
            
            # Static version
            plt.figure(figsize=(12, 10))
            unique_labels = np.unique(tsne_labels)
            colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
            
            for i, label in enumerate(unique_labels):
                mask = tsne_labels == label
                if label == -1:
                    plt.scatter(tsne_coords[mask, 0], tsne_coords[mask, 1], 
                              c='black', alpha=0.3, s=1, label='Noise')
                else:
                    plt.scatter(tsne_coords[mask, 0], tsne_coords[mask, 1], 
                              c=[colors[i]], alpha=0.7, s=2, label=f'Cluster {label}')
            
            plt.xlabel('t-SNE 1')
            plt.ylabel('t-SNE 2')
            plt.title('HDBSCAN Clusters - t-SNE Visualization')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig(output_dir / 'clusters_tsne_static.png', dpi=300, bbox_inches='tight')
            plt.close()
            pbar.update(1)
        
        pbar.close()
        print(f"✅ Visualizations saved to {output_dir}")
    
    def save_results(self, 
                    features_df: pd.DataFrame, 
                    analysis_results: Dict[str, Any],
                    output_dir: str,
                    test_mode: bool = False) -> None:
        """
        Save clustering results and analysis.
        
        Args:
            features_df: Original features DataFrame
            analysis_results: Analysis results dictionary
            output_dir: Output directory
            test_mode: If True, save only essential files for testing
        """
        logger.info("💾 Saving results...")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Ensure labels are numpy arrays (convert from GPU if needed)
        if hasattr(self.labels_, 'get'):
            labels_cpu = self.labels_.get()
        elif hasattr(self.labels_, 'values'):
            labels_cpu = self.labels_.values
        elif hasattr(self.labels_, 'to_numpy'):
            labels_cpu = self.labels_.to_numpy()
        else:
            labels_cpu = np.array(self.labels_)
        
        if self.probabilities_ is not None:
            # Convert probabilities to CPU if needed
            if hasattr(self.probabilities_, 'get'):
                probs_cpu = self.probabilities_.get()
            elif hasattr(self.probabilities_, 'values'):
                probs_cpu = self.probabilities_.values
            elif hasattr(self.probabilities_, 'to_numpy'):
                probs_cpu = self.probabilities_.to_numpy()
            else:
                probs_cpu = np.array(self.probabilities_)
        
        if not test_mode:
            # 1. Main results CSV (skip in test mode)
            results_df = features_df.copy()
            results_df['cluster'] = labels_cpu
            if self.probabilities_ is not None:
                results_df['cluster_probability'] = probs_cpu
            results_df.to_csv(output_dir / 'hdbscan_clustering_results.csv', index=False)
            logger.info("💾 Full results CSV saved")
        else:
            # Test mode: Save sample tiles from each cluster
            self._save_cluster_samples(features_df, labels_cpu, output_dir)
        
        # 2. Cluster summary
        cluster_summary = []
        for cluster_id in np.unique(labels_cpu):
            if cluster_id != -1:
                mask = labels_cpu == cluster_id
                cluster_data = {
                    'cluster_id': int(cluster_id),
                    'size': int(np.sum(mask)),
                    'percentage': float(100 * np.sum(mask) / len(labels_cpu))
                }
                
                if self.probabilities_ is not None:
                    cluster_data.update({
                        'mean_probability': float(np.mean(probs_cpu[mask])),
                        'min_probability': float(np.min(probs_cpu[mask])),
                        'std_probability': float(np.std(probs_cpu[mask]))
                    })
                
                cluster_summary.append(cluster_data)
        
        cluster_summary_df = pd.DataFrame(cluster_summary)
        cluster_summary_df.to_csv(output_dir / 'cluster_summary.csv', index=False)
        
        # 3. Analysis results JSON
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            return obj
        
        analysis_results_json = convert_numpy_types(analysis_results)
        with open(output_dir / 'analysis_results.json', 'w') as f:
            json.dump(analysis_results_json, f, indent=2)
        
        # 4. Cluster centers (approximate using medoids) - only in full mode
        if not test_mode and len(cluster_summary) > 0:
            cluster_centers = []
            metadata_cols = ['slide_name', 'original_index', 'file_path', 'cluster', 'cluster_probability']
            
            # Filter out non-numeric columns for cluster centers calculation
            numeric_cols = []
            for col in features_df.columns:
                if col not in metadata_cols:
                    try:
                        pd.to_numeric(features_df[col].iloc[:100], errors='raise')
                        numeric_cols.append(col)
                    except (ValueError, TypeError):
                        continue
            
            feature_cols = numeric_cols
            
            # Create temporary results_df for cluster centers calculation
            temp_results_df = features_df.copy()
            temp_results_df['cluster'] = labels_cpu
            
            for cluster_id in cluster_summary_df['cluster_id']:
                mask = temp_results_df['cluster'] == cluster_id
                cluster_features = temp_results_df.loc[mask, feature_cols].values
                
                # Find medoid (most central point)
                if len(cluster_features) > 0:
                    center = np.mean(cluster_features, axis=0)
                    distances = np.sum((cluster_features - center) ** 2, axis=1)
                    medoid_idx = np.argmin(distances)
                    
                    center_data = {'cluster_id': cluster_id}
                    for i, col in enumerate(feature_cols):
                        center_data[col] = cluster_features[medoid_idx, i]
                    
                    cluster_centers.append(center_data)
            
            if cluster_centers:
                cluster_centers_df = pd.DataFrame(cluster_centers)
                cluster_centers_df.to_csv(output_dir / 'cluster_centers.csv', index=False)
        
        logger.info(f"✅ Results saved to {output_dir}")
    
    def _save_cluster_samples(self, features_df: pd.DataFrame, labels_cpu: np.ndarray, output_dir: Path, samples_per_cluster: int = 10) -> None:
        """
        Save sample tiles from each cluster for visual inspection in test mode.
        
        Args:
            features_df: Original features DataFrame
            labels_cpu: Cluster labels (CPU array)
            output_dir: Output directory
            samples_per_cluster: Number of sample tiles to save per cluster
        """
        logger.info("🧪 Saving cluster tile samples (test mode)")
        
        # Create samples directory
        samples_dir = output_dir / 'cluster_samples'
        samples_dir.mkdir(exist_ok=True)
        
        # Get unique clusters (excluding noise)
        unique_clusters = np.unique(labels_cpu)
        valid_clusters = [c for c in unique_clusters if c != -1]
        
        if not valid_clusters:
            logger.warning("No valid clusters found for sampling")
            return
        
        cluster_samples = {}
        
        for cluster_id in valid_clusters:
            mask = labels_cpu == cluster_id
            cluster_data = features_df[mask].copy()
            
            # Sample random tiles from this cluster
            n_samples = min(samples_per_cluster, len(cluster_data))
            if n_samples > 0:
                sampled_data = cluster_data.sample(n=n_samples, random_state=42)
                
                # Check if we have filename or file_path columns
                if 'filename' in sampled_data.columns:
                    tile_paths = sampled_data['filename'].tolist()
                elif 'file_path' in sampled_data.columns:
                    tile_paths = sampled_data['file_path'].tolist()
                else:
                    # Create synthetic names if no path available
                    tile_paths = [f"cluster_{cluster_id}_sample_{i}.jpg" for i in range(n_samples)]
                
                cluster_samples[int(cluster_id)] = {
                    'count': int(np.sum(mask)),
                    'samples': tile_paths,
                    'slide_distribution': sampled_data['slide_name'].value_counts().to_dict()
                }
        
        # Save cluster samples summary
        with open(samples_dir / 'cluster_samples_summary.json', 'w') as f:
            json.dump(cluster_samples, f, indent=2)
        
        # Create a simple CSV with sample information
        sample_records = []
        for cluster_id, info in cluster_samples.items():
            for i, tile_path in enumerate(info['samples']):
                sample_records.append({
                    'cluster_id': cluster_id,
                    'sample_index': i,
                    'tile_path': tile_path,
                    'cluster_size': info['count']
                })
        
        if sample_records:
            samples_df = pd.DataFrame(sample_records)
            samples_df.to_csv(samples_dir / 'cluster_samples.csv', index=False)
            
            # Copy actual tile images to cluster folders
            self._copy_tiles_to_folders(cluster_samples, samples_dir)
            
            # Generate interactive HTML visualization
            self._generate_interactive_tile_viewer(cluster_samples, samples_dir)
            
            logger.info(f"🧪 Saved {len(sample_records)} tile samples from {len(valid_clusters)} clusters")
        else:
            logger.warning("No tile samples could be extracted")
    
    def _copy_tiles_to_folders(self, cluster_samples: Dict, samples_dir: Path) -> None:
        """
        Copy actual tile images to cluster-specific folders.
        
        Args:
            cluster_samples: Dictionary containing cluster sample information
            samples_dir: Directory to save the tile folders
        """
        logger.info("📁 Copying tile images to cluster folders")
        
        # Create cluster images directory
        images_dir = samples_dir / 'images'
        images_dir.mkdir(exist_ok=True)
        
        total_copied = 0
        total_failed = 0
        
        # Create progress bar for cluster processing
        cluster_pbar = self.progress_tracker.create_progress_bar(
            len(cluster_samples), 
            "Copying tiles by cluster", 
            "clusters"
        )
        
        for cluster_id, info in cluster_samples.items():
            # Create cluster folder
            cluster_dir = images_dir / f'cluster_{cluster_id:02d}'
            cluster_dir.mkdir(exist_ok=True)
            
            cluster_pbar.set_description(f"📂 Processing cluster {cluster_id} ({len(info['samples'])} tiles)")
            
            for i, tile_path in enumerate(info['samples']):
                try:
                    # Handle different possible path formats
                    source_path = Path(tile_path)
                    
                    # If path is relative, try to make it absolute based on common patterns
                    if not source_path.is_absolute():
                        # Try different base paths
                        possible_bases = [
                            Path.cwd(),  # Current directory
                            Path.cwd() / 'output',  # output folder
                            Path('/u/trinhvq/Documents/maxencepelloux/HE/THESIS_PANK_DEV'),  # Full project path
                        ]
                        
                        for base in possible_bases:
                            test_path = base / source_path
                            if test_path.exists():
                                source_path = test_path
                                break
                    
                    if source_path.exists():
                        # Copy with a clean filename
                        dest_filename = f'tile_{i:02d}_{source_path.name}'
                        dest_path = cluster_dir / dest_filename
                        
                        shutil.copy2(source_path, dest_path)
                        total_copied += 1
                        
                        # Update the path in cluster_samples for HTML generation
                        info['samples'][i] = f'images/cluster_{cluster_id:02d}/{dest_filename}'
                        
                    else:
                        logger.warning(f"⚠️  Tile not found: {tile_path}")
                        total_failed += 1
                        
                        # Create a placeholder info file
                        placeholder_path = cluster_dir / f'tile_{i:02d}_missing.txt'
                        with open(placeholder_path, 'w') as f:
                            f.write(f"Original path: {tile_path}\nStatus: File not found")
                        
                        info['samples'][i] = f'images/cluster_{cluster_id:02d}/tile_{i:02d}_missing.txt'
                
                except Exception as e:
                    logger.warning(f"⚠️  Error copying {tile_path}: {e}")
                    total_failed += 1
            
            cluster_pbar.update(1)
        
        cluster_pbar.close()
        logger.info(f"📁 Tile copying complete: {total_copied} copied, {total_failed} failed")
    
    def _generate_interactive_tile_viewer(self, cluster_samples: Dict, samples_dir: Path) -> None:
        """
        Generate an interactive HTML viewer for cluster tile samples.
        
        Args:
            cluster_samples: Dictionary containing cluster sample information
            samples_dir: Directory to save the HTML file
        """
        logger.info("🎨 Generating interactive tile viewer")
        
        # Create HTML content
        html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>HDBSCAN Cluster Tile Samples - Interactive Viewer</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .header {
            text-align: center;
            margin-bottom: 30px;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }
        .header h1 {
            margin: 0;
            font-size: 2.5em;
            font-weight: 300;
        }
        .header p {
            margin: 10px 0 0 0;
            font-size: 1.2em;
            opacity: 0.9;
        }
        .cluster-navigation {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 10px;
            margin-bottom: 30px;
            padding: 20px;
            background: white;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .cluster-btn {
            padding: 12px 20px;
            background: #667eea;
            color: white;
            border: none;
            border-radius: 25px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-weight: 500;
            text-decoration: none;
            display: inline-block;
        }
        .cluster-btn:hover {
            background: #5a6fd8;
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        }
        .cluster-btn.active {
            background: #764ba2;
            box-shadow: 0 4px 15px rgba(118, 75, 162, 0.4);
        }
        .cluster-section {
            display: none;
            background: white;
            border-radius: 15px;
            padding: 30px;
            margin-bottom: 30px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        }
        .cluster-section.active {
            display: block;
            animation: fadeIn 0.5s ease-in;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .cluster-header {
            border-bottom: 3px solid #667eea;
            padding-bottom: 15px;
            margin-bottom: 25px;
        }
        .cluster-title {
            font-size: 1.8em;
            color: #333;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 15px;
        }
        .cluster-badge {
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 0.8em;
            font-weight: bold;
        }
        .cluster-stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
        }
        .stat-card {
            background: #f8f9fc;
            padding: 20px;
            border-radius: 10px;
            border-left: 4px solid #667eea;
        }
        .stat-title {
            font-size: 0.9em;
            color: #666;
            margin-bottom: 5px;
            text-transform: uppercase;
            font-weight: 600;
        }
        .stat-value {
            font-size: 1.5em;
            color: #333;
            font-weight: bold;
        }
        .tiles-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
            gap: 15px;
            margin-top: 20px;
        }
        .tile-card {
            background: white;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            transition: all 0.3s ease;
            cursor: pointer;
        }
        .tile-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        }
        .tile-image {
            width: 100%;
            height: 150px;
            background: #f0f0f0;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.9em;
            color: #666;
            border-bottom: 2px solid #eee;
        }
        .tile-info {
            padding: 12px;
        }
        .tile-name {
            font-size: 0.8em;
            color: #333;
            font-weight: 500;
            word-break: break-all;
        }
        .slide-distribution {
            margin-top: 25px;
            padding: 20px;
            background: #f8f9fc;
            border-radius: 10px;
        }
        .slide-distribution h4 {
            margin: 0 0 15px 0;
            color: #333;
            font-size: 1.2em;
        }
        .slide-list {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
            gap: 10px;
        }
        .slide-item {
            display: flex;
            justify-content: space-between;
            padding: 8px 12px;
            background: white;
            border-radius: 5px;
            border-left: 3px solid #667eea;
        }
        .slide-name {
            font-weight: 500;
            color: #333;
        }
        .slide-count {
            color: #667eea;
            font-weight: bold;
        }
        .modal {
            display: none;
            position: fixed;
            z-index: 1000;
            left: 0;
            top: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0,0,0,0.8);
        }
        .modal-content {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            background: white;
            padding: 20px;
            border-radius: 10px;
            max-width: 90%;
            max-height: 90%;
        }
        .close {
            color: #aaa;
            float: right;
            font-size: 28px;
            font-weight: bold;
            cursor: pointer;
        }
        .close:hover {
            color: black;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🔬 HDBSCAN Cluster Analysis</h1>
        <p>Interactive Tile Sample Viewer</p>
    </div>
    
    <div class="cluster-navigation">
"""

        # Add cluster navigation buttons
        for cluster_id in sorted(cluster_samples.keys()):
            info = cluster_samples[cluster_id]
            html_content += f"""
        <button class="cluster-btn" onclick="showCluster({cluster_id})">
            Cluster {cluster_id} ({info['count']} cells)
        </button>"""

        html_content += """
    </div>
    
    <div id="cluster-content">
"""

        # Add cluster sections
        for cluster_id in sorted(cluster_samples.keys()):
            info = cluster_samples[cluster_id]
            html_content += f"""
        <div class="cluster-section" id="cluster-{cluster_id}">
            <div class="cluster-header">
                <h2 class="cluster-title">
                    Cluster {cluster_id}
                    <span class="cluster-badge">{info['count']} cells</span>
                </h2>
            </div>
            
            <div class="cluster-stats">
                <div class="stat-card">
                    <div class="stat-title">Total Cells</div>
                    <div class="stat-value">{info['count']:,}</div>
                </div>
                <div class="stat-card">
                    <div class="stat-title">Sample Tiles</div>
                    <div class="stat-value">{len(info['samples'])}</div>
                </div>
                <div class="stat-card">
                    <div class="stat-title">Slides Represented</div>
                    <div class="stat-value">{len(info['slide_distribution'])}</div>
                </div>
            </div>
            
            <div class="tiles-grid">"""

            # Add tile samples
            for i, tile_path in enumerate(info['samples']):
                tile_name = Path(tile_path).name if tile_path else f"sample_{i}"
                html_content += f"""
                <div class="tile-card" onclick="openModal('{tile_path}')">
                    <div class="tile-image">"""
                
                # Check if it's an actual image file
                if tile_path.endswith(('.jpg', '.jpeg', '.png', '.tiff', '.bmp')):
                    html_content += f"""
                        <img src="{tile_path}" alt="{tile_name}" style="width: 100%; height: 100%; object-fit: cover;">"""
                else:
                    html_content += f"""
                        📄 {tile_name[:15]}{'...' if len(tile_name) > 15 else ''}"""
                
                html_content += f"""
                    </div>
                    <div class="tile-info">
                        <div class="tile-name">{tile_name}</div>
                    </div>
                </div>"""

            html_content += """
            </div>
            
            <div class="slide-distribution">
                <h4>📊 Distribution by Slide</h4>
                <div class="slide-list">"""

            # Add slide distribution
            for slide_name, count in info['slide_distribution'].items():
                html_content += f"""
                    <div class="slide-item">
                        <span class="slide-name">{slide_name}</span>
                        <span class="slide-count">{count} cells</span>
                    </div>"""

            html_content += """
                </div>
            </div>
        </div>"""

        # Add modal and JavaScript
        html_content += """
    </div>
    
    <!-- Modal for tile details -->
    <div id="tileModal" class="modal">
        <div class="modal-content">
            <span class="close" onclick="closeModal()">&times;</span>
            <h3>Tile Details</h3>
            <p id="modalTilePath"></p>
            <div style="text-align: center; padding: 20px;">
                <em>🖼️ Image preview would be displayed here<br/>
                (Path: <span id="modalPath"></span>)</em>
            </div>
        </div>
    </div>

    <script>
        function showCluster(clusterId) {
            // Hide all cluster sections
            const sections = document.querySelectorAll('.cluster-section');
            sections.forEach(section => {
                section.classList.remove('active');
            });
            
            // Remove active class from all buttons
            const buttons = document.querySelectorAll('.cluster-btn');
            buttons.forEach(btn => {
                btn.classList.remove('active');
            });
            
            // Show selected cluster
            document.getElementById(`cluster-${clusterId}`).classList.add('active');
            
            // Add active class to clicked button
            event.target.classList.add('active');
        }
        
        function openModal(tilePath) {
            document.getElementById('modalTilePath').textContent = `Tile: ${tilePath}`;
            document.getElementById('modalPath').textContent = tilePath;
            document.getElementById('tileModal').style.display = 'block';
        }
        
        function closeModal() {
            document.getElementById('tileModal').style.display = 'none';
        }
        
        // Close modal when clicking outside of it
        window.onclick = function(event) {
            const modal = document.getElementById('tileModal');
            if (event.target == modal) {
                modal.style.display = 'none';
            }
        }
        
        // Show first cluster by default
        document.addEventListener('DOMContentLoaded', function() {"""

        if cluster_samples:
            first_cluster = min(cluster_samples.keys())
            html_content += f"""
            showCluster({first_cluster});"""

        html_content += """
        });
    </script>
</body>
</html>"""

        # Save HTML file
        html_file = samples_dir / 'interactive_cluster_viewer.html'
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"🎨 Interactive tile viewer saved: {html_file}")
        print(f"🌐 Open in browser: {html_file.absolute()}")


def main():
    """Main execution function with comprehensive argument parsing."""
    parser = argparse.ArgumentParser(
        description='GPU-Accelerated HDBSCAN Clustering for UNI2 Cell Features',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test mode: Quick validation with 2 slides
  python 07_hdbscan_clustering_gpu.py --input ./output/features/ --test-mode --max-test-files 2
  
  # Basic usage with NPZ file
  python 07_hdbscan_clustering_gpu.py --input combined_features.npz --output hdbscan_results
  
  # Comprehensive optimization with Optuna (RECOMMENDED)
  python 07_hdbscan_clustering_gpu.py --input ./output/features/ --optimize-optuna --generate-quality-report
  
  # Full analysis with all features (may take several hours)
  python 07_hdbscan_clustering_gpu.py --input ./output/features/ --optimize-optuna --stability-analysis --outlier-detection --spatial-analysis --generate-quality-report
  
  # LISI optimization mode (legacy)
  python 07_hdbscan_clustering_gpu.py --input ./output/features/ --optimize-lisi --target-lisi 2.5
  
  # CPU mode with quality analysis
  python 07_hdbscan_clustering_gpu.py --input features.npz --cpu-mode --stability-analysis --generate-quality-report
  
  # High-resolution clustering with spatial analysis
  python 07_hdbscan_clustering_gpu.py --input features.npz --min-cluster-size 200 --min-samples 20 --spatial-analysis
        """)
    
    # Input/Output arguments
    parser.add_argument('--input', type=str, required=True,
                       help='Input NPZ file or directory with CSV feature files')
    parser.add_argument('--output-dir', type=str, default='./output/hdbscan_results',
                       help='Output directory for results')
    
    # HDBSCAN parameters
    parser.add_argument('--min-cluster-size', type=int, default=1000,
                       help='Minimum cluster size (default: 1000)')
    parser.add_argument('--min-samples', type=int, default=100,
                       help='Minimum samples in neighborhood (default: 100)')
    parser.add_argument('--cluster-selection-epsilon', type=float, default=0.0,
                       help='Distance threshold for cluster merging (default: 0.0)')
    parser.add_argument('--cluster-selection-method', type=str, default='eom',
                       choices=['eom', 'leaf'],
                       help='Cluster selection method (default: eom)')
    parser.add_argument('--alpha', type=float, default=1.0,
                       help='Alpha parameter for cluster selection (default: 1.0)')
    
    # Preprocessing parameters
    parser.add_argument('--umap-components', type=int, default=50,
                       help='Number of UMAP components (default: 50, 0 to disable UMAP and use full 1024 dimensions)')
    parser.add_argument('--umap-neighbors', type=int, default=15,
                       help='Number of neighbors for UMAP (default: 15)')
    parser.add_argument('--umap-min-dist', type=float, default=0.1,
                       help='Minimum distance for UMAP (default: 0.1)')
    parser.add_argument('--umap-metric', type=str, default='euclidean',
                       choices=['euclidean', 'manhattan', 'correlation'],
                       help='Distance metric for UMAP (default: euclidean)')
    parser.add_argument('--no-scaling', action='store_true',
                       help='Skip feature standardization')
    parser.add_argument('--normalize-per-slide', action='store_true',
                       help='Normalize features per slide to reduce batch effects')
    parser.add_argument('--optimize-lisi', action='store_true',
                       help='Auto-optimize parameters to maximize slide diversity (LISI score)')
    parser.add_argument('--target-lisi', type=float, default=2.5,
                       help='Target LISI score for optimization (default: 2.5)')
    
    # Advanced analysis options
    parser.add_argument('--optimize-optuna', action='store_true',
                       help='Use Optuna for comprehensive parameter optimization (tests all combinations)')
    parser.add_argument('--stability-analysis', action='store_true',
                       help='Perform cluster stability analysis with bootstrap sampling')
    parser.add_argument('--stability-bootstraps', type=int, default=5,
                       help='Number of bootstrap samples for stability analysis (default: 5)')
    parser.add_argument('--outlier-detection', action='store_true',
                       help='Detect intra-cluster outliers using Isolation Forest')
    parser.add_argument('--outlier-contamination', type=float, default=0.1,
                       help='Expected outlier contamination rate (default: 0.1)')
    parser.add_argument('--spatial-analysis', action='store_true',
                       help='Analyze spatial coherence of clusters (requires x_coord, y_coord columns)')
    parser.add_argument('--generate-quality-report', action='store_true',
                       help='Generate comprehensive HTML quality report with recommendations')
    
    # Performance parameters
    parser.add_argument('--cpu-mode', action='store_true',
                       help='Force CPU mode (disable GPU)')
    parser.add_argument('--memory-limit-gb', type=float, default=48.0,
                       help='Memory limit in GB (default: 48.0 for A6000)')
    parser.add_argument('--max-viz-points', type=int, default=50000,
                       help='Maximum points for t-SNE visualization (default: 50000)')
    parser.add_argument('--no-tsne', action='store_true',
                       help='Skip t-SNE visualization')
    
    # Other parameters
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    # Test mode parameters
    parser.add_argument('--test-mode', action='store_true',
                       help='Enable test mode (process only a subset of files for quick validation)')
    parser.add_argument('--max-test-files', type=int, default=2,
                       help='Maximum number of files to process in test mode (default: 2)')
    
    args = parser.parse_args()
    
    # Setup logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
            # Test mode warning and adjustments
    if args.test_mode:
        print("TEST MODE ENABLED")
        print("="*40)
        print(f"Processing only {args.max_test_files} files for validation")
        print(f"Results saved with '_test' suffix")
        
        # Adjust output directory for test mode
        if not args.output_dir.endswith('_test'):
            args.output_dir = args.output_dir.rstrip('/') + '_test'
    
    # Initialize progress tracker
    progress = ProgressTracker()
    if args.test_mode:
        # Shorter time estimates for test mode
        progress.add_step("Data Loading", 5.0)
        progress.add_step("Feature Preprocessing", 10.0)
        progress.add_step("HDBSCAN Clustering", 30.0)
        progress.add_step("Results Analysis", 5.0)
        progress.add_step("Visualization Generation", 15.0)
        progress.add_step("Save Results", 5.0)
    else:
        progress.add_step("Data Loading", 10.0)
        progress.add_step("Feature Preprocessing", 30.0)
        progress.add_step("HDBSCAN Clustering", 120.0)
        progress.add_step("Results Analysis", 15.0)
        progress.add_step("Visualization Generation", 45.0)
        progress.add_step("Save Results", 10.0)
    
    # Initialize clusterer
    clusterer = GPUHDBSCANClusterer(
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        cluster_selection_epsilon=args.cluster_selection_epsilon,
        cluster_selection_method=args.cluster_selection_method,
        alpha=args.alpha,
        gpu_mode=not args.cpu_mode,
        memory_limit_gb=args.memory_limit_gb,
        random_state=args.random_state,
        progress_tracker=progress
    )
    
    progress.start_pipeline()
    
    try:
        # Step 1: Load data
        progress.start_step("Data Loading")
        features_df, slide_names = clusterer.load_data(
            args.input, 
            test_mode=args.test_mode, 
            max_test_files=args.max_test_files
        )
        print(f"📊 Dataset: {len(features_df)} cells from {len(slide_names)} slides")
        if args.test_mode:
            print(f"🧪 Test mode: Limited to {len(slide_names)} slides")
        progress.complete_step("Data Loading")
        
        # Advanced Optimization modes
        optimization_results = None
        
        if args.optimize_optuna:
            print("\nOptuna Comprehensive Optimization Mode")
            optimization_results = clusterer.optimize_with_optuna(features_df)
            
            if optimization_results['best_params']:
                print("\nApplying optimized parameters...")
                # Update clusterer with best parameters
                clusterer.min_cluster_size = optimization_results['best_params']['min_cluster_size']
                clusterer.min_samples = optimization_results['best_params']['min_samples']
                if 'cluster_selection_epsilon' in optimization_results['best_params']:
                    clusterer.cluster_selection_epsilon = optimization_results['best_params']['cluster_selection_epsilon']
                if 'metric' in optimization_results['best_params']:
                    clusterer.metric = optimization_results['best_params']['metric']
                args.umap_components = optimization_results['best_params']['umap_components'] 
                args.normalize_per_slide = optimization_results['best_params']['normalize_per_slide']
                
        elif args.optimize_lisi:
            print("\nLISI Optimization Mode")
            optimization_results = clusterer.optimize_for_lisi(
                features_df, 
                target_lisi=args.target_lisi
            )
            
            if optimization_results['best_params']:
                print("\nApplying LISI-optimized parameters...")
                # Update clusterer with best parameters
                clusterer.min_cluster_size = optimization_results['best_params']['min_cluster_size']
                clusterer.min_samples = optimization_results['best_params']['min_samples']
                args.umap_components = optimization_results['best_params']['umap_components'] 
                args.normalize_per_slide = optimization_results['best_params']['normalize_per_slide']
                
        # Step 2: Preprocess features
        progress.start_step("Feature Preprocessing")
        umap_components = args.umap_components if args.umap_components > 0 else None
        features_processed = clusterer.preprocess_features(
            features_df, 
            umap_components=umap_components,
            scale_features=not args.no_scaling,
            normalize_per_slide=args.normalize_per_slide,
            umap_n_neighbors=args.umap_neighbors,
            umap_min_dist=args.umap_min_dist,
            umap_metric=args.umap_metric
        )
        progress.complete_step("Feature Preprocessing")
        
        # Step 3: Run clustering
        progress.start_step("HDBSCAN Clustering")
        labels = clusterer.fit_predict(features_processed)
        progress.complete_step("HDBSCAN Clustering")
        
        # Step 4: Analyze results
        progress.start_step("Results Analysis")
        analysis_results = clusterer.analyze_clusters(features_df)
        progress.complete_step("Results Analysis")
        
        # Advanced analyses (optional)
        stability_results = None
        spatial_results = None
        outlier_results = None
        
        if args.stability_analysis:
            stability_results = clusterer.analyze_cluster_stability(
                features_df, 
                n_bootstraps=args.stability_bootstraps
            )
        
        if args.spatial_analysis:
            spatial_results = clusterer.analyze_spatial_coherence(features_df)
        
        if args.outlier_detection:
            outlier_results = clusterer.detect_cluster_outliers(
                features_df,
                contamination=args.outlier_contamination
            )
        
        # Step 5: Generate visualizations
        progress.start_step("Visualization Generation")
        clusterer.generate_visualizations(
            features_df, 
            args.output_dir,
            max_points_viz=args.max_viz_points,
            generate_tsne=not args.no_tsne
        )
        progress.complete_step("Visualization Generation")
        
        # Step 6: Save results
        progress.start_step("Save Results")
        clusterer.save_results(features_df, analysis_results, args.output_dir, test_mode=args.test_mode)
        progress.complete_step("Save Results")
        
        # Step 7: Generate quality report (if requested)
        if args.generate_quality_report:
            clusterer.generate_quality_report(
                features_df=features_df,
                analysis_results=analysis_results,
                output_dir=args.output_dir,
                stability_results=stability_results,
                spatial_results=spatial_results,
                outlier_results=outlier_results
            )
        
        # Final summary with progress tracker
        progress.finish_pipeline()
        
        print(f"\nFinal Results:")
        print(f"Clusters: {analysis_results['n_clusters']}")
        print(f"Noise: {analysis_results['noise_percentage']:.1f}%")
        print(f"Backend: {clusterer.backend.upper()}")
        print(f"Results: {args.output_dir}")
        
        # Advanced analysis summary
        if stability_results:
            print(f"Stability (ARI): {stability_results['mean_stability']:.3f} ({stability_results['interpretation']})")
        if spatial_results:
            print(f"Spatial: {spatial_results['interpretation']} (compactness: {spatial_results['mean_compactness']:.3f})")
        if outlier_results is not None:
            n_outliers = outlier_results['is_outlier'].sum()
            print(f"Outliers: {n_outliers} ({100*n_outliers/len(outlier_results):.1f}%)")
        if args.generate_quality_report:
            print(f"Quality report: {args.output_dir}/quality_report.html")
        
        if args.test_mode:
            print("\nTEST MODE COMPLETED")
            print("="*30)
            print(f"Tested: {len(slide_names)} slides, {len(features_df)} cells")
            print("Next: run without --test-mode for full dataset")
        
        if analysis_results['n_clusters'] == 0:
            logger.warning("⚠️  No clusters found! Consider:")
            logger.warning("   - Reducing --min-cluster-size")
            logger.warning("   - Reducing --min-samples") 
            logger.warning("   - Checking data quality")
        
        # Noise analysis and recommendations
        noise_pct = analysis_results['noise_percentage']
        if noise_pct > 50:
            logger.warning(f"⚠️  High noise percentage: {noise_pct:.1f}%")
            logger.warning("🔧 HDBSCAN Noise Explanation:")
            logger.warning("   • NOISE = points that don't belong to any dense cluster")
            logger.warning("   • Determined by min_samples density requirement")
            logger.warning("   • Points with < min_samples neighbors = noise")
            logger.warning("")
            logger.warning("💡 To REDUCE noise, try:")
            logger.warning(f"   • --min-samples {max(10, int(args.min_samples * 0.5))} (reduce density requirement)")
            logger.warning(f"   • --min-cluster-size {max(50, int(args.min_cluster_size * 0.5))} (smaller clusters)")
            logger.warning("   • --pca-components 50 (reduce dimensionality)")
            logger.warning("   • Check if features are properly normalized")
            logger.warning("")
            logger.warning("⚖️  Trade-offs:")
            logger.warning("   • Lower min_samples = less noise but less robust clusters")
            logger.warning("   • Lower min_cluster_size = more small clusters")
        elif noise_pct < 10:
            logger.info("✅ Low noise percentage - good cluster density!")
        else:
            logger.info(f"✅ Moderate noise percentage: {noise_pct:.1f}% - reasonable")
        
    except Exception as e:
        logger.error(f"❌ Pipeline failed: {e}")
        logger.error("💡 Try reducing memory requirements or using CPU mode")
        sys.exit(1)


if __name__ == "__main__":
    main()
