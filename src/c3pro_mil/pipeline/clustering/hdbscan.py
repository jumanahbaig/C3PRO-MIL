"""
HDBSCAN GPU-Accelerated Clustering Module

Refactored from 07_hdbscan_clustering_gpu.py
Preserves core HDBSCAN clustering logic with GPU acceleration support.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
import warnings

warnings.filterwarnings('ignore')

# Attempt to import logger
try:
    from c3pro_mil.utils.logger import setup_logger
    logger = setup_logger("hdbscan_clustering")
except ImportError:
    import logging
    logger = logging.getLogger("hdbscan_clustering")
    logging.basicConfig(level=logging.INFO)


class HDBSCANClustering:
    """
    GPU-accelerated HDBSCAN clustering for cell features
    
    Supports GPU acceleration via cuML with automatic CPU fallback.
    Handles large-scale datasets with memory-efficient processing.
    
    Refactored from 07_hdbscan_clustering_gpu.py
    """
    
    def __init__(
        self,
        input_path: str,
        output_dir: str,
        min_cluster_size: int = 1000,
        min_samples: int = 100,
        cluster_selection_epsilon: float = 0.0,
        cluster_selection_method: str = 'eom',
        metric: str = 'euclidean',
        gpu_mode: bool = True,
        test_mode: bool = False,
        random_state: int = 42,
        verbose: bool = True
    ):
        """
        Initialize HDBSCAN clusterer
        
        Args:
            input_path: Path to NPZ file or directory with CSV files
            output_dir: Output directory for results
            min_cluster_size: Minimum size of clusters (500-2000 recommended)
            min_samples: Minimum samples in neighborhood (50-200 recommended)
            cluster_selection_epsilon: Distance threshold for cluster merging
            cluster_selection_method: 'eom' (Excess of Mass) or 'leaf'
            metric: Distance metric ('euclidean', 'cosine', 'manhattan')
            gpu_mode: Use GPU acceleration if available
            test_mode: Load only subset of data for testing
            random_state: Random seed for reproducibility
            verbose: Enable verbose output
        """
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.cluster_selection_method = cluster_selection_method
        self.metric = metric
        self.gpu_mode = gpu_mode
        self.test_mode = test_mode
        self.random_state = random_state
        self.verbose = verbose
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup backend
        self.backend = None
        self.clusterer = None
        self._setup_backend()
        
        # Results storage
        self.features_df = None
        self.slide_names = None
        self.labels_ = None
        self.probabilities_ = None
        
        if self.verbose:
            logger.info("="*60)
            logger.info("HDBSCAN Clustering Pipeline Initialized")
            logger.info("="*60)
            logger.info(f"  Input: {self.input_path}")
            logger.info(f"  Output: {self.output_dir}")
            logger.info(f"  Min cluster size: {self.min_cluster_size}")
            logger.info(f"  Min samples: {self.min_samples}")
            logger.info(f"  Metric: {self.metric}")
            logger.info(f"  Backend: {self.backend}")
    
    def _setup_backend(self):
        """Setup GPU or CPU backend for HDBSCAN"""
        if self.gpu_mode:
            try:
                import cuml
                from cuml import HDBSCAN as cuHDBSCAN
                import cudf
                
                # Test GPU availability
                test_clusterer = cuHDBSCAN(min_cluster_size=10)
                test_data = cudf.DataFrame({'x': [1, 2, 3], 'y': [1, 2, 3]})
                _ = test_clusterer.fit_predict(test_data)
                
                self.backend = 'gpu'
                self.HDBSCAN = cuHDBSCAN
                self.cudf = cudf
                
                if self.verbose:
                    logger.info("✅ GPU acceleration enabled (cuML)")
                
            except (ImportError, Exception) as e:
                if self.verbose:
                    logger.warning(f"⚠️  GPU setup failed: {e}")
                    logger.info("🔄 Falling back to CPU")
                self.gpu_mode = False
        
        if not self.gpu_mode:
            try:
                import hdbscan
                self.HDBSCAN = hdbscan.HDBSCAN
                self.backend = 'cpu'
                
                if self.verbose:
                    logger.info("✅ Using CPU HDBSCAN")
                    
            except ImportError:
                error_msg = (
                    "Neither cuML nor hdbscan available. Install with:\n"
                    "  GPU: conda install -c rapidsai cuml\n"
                    "  CPU: pip install hdbscan"
                )
                logger.error(error_msg)
                raise ImportError(error_msg)
    
    def load_data(self) -> Tuple[pd.DataFrame, List[str]]:
        """
        Load feature data from NPZ file or CSV directory
        
        Returns:
            Tuple of (features_df, slide_names)
        """
        if self.verbose:
            logger.info("Loading data...")
        
        if self.input_path.is_file() and self.input_path.suffix == '.npz':
            self.features_df, self.slide_names = self._load_from_npz()
        elif self.input_path.is_dir():
            self.features_df, self.slide_names = self._load_from_csv_dir()
        else:
            raise ValueError(
                f"Input must be NPZ file or CSV directory: {self.input_path}"
            )
        
        if self.verbose:
            logger.info(f"  Loaded {len(self.features_df)} samples from {len(self.slide_names)} slides")
        
        return self.features_df, self.slide_names
    
    def _load_from_npz(self) -> Tuple[pd.DataFrame, List[str]]:
        """Load features from NPZ file"""
        data = np.load(self.input_path, allow_pickle=True)
        
        # Extract features
        if 'features' in data:
            features = data['features']
        elif 'embeddings' in data:
            features = data['embeddings']
        else:
            raise ValueError("NPZ must contain 'features' or 'embeddings' array")
        
        # Extract metadata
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
        
        return df, list(set(df['slide_name'].tolist()))
    
    def _load_from_csv_dir(self) -> Tuple[pd.DataFrame, List[str]]:
        """Load features from CSV directory"""
        # Find CSV files
        csv_files = list(self.input_path.glob("*_features.csv"))
        if not csv_files:
            csv_files = list(self.input_path.glob("*.csv"))
        if not csv_files:
            csv_files = list(self.input_path.glob("**/*.csv"))
        
        if not csv_files:
            raise ValueError(f"No CSV files found in {self.input_path}")
        
        # Test mode: limit files
        if self.test_mode:
            csv_files = csv_files[:2]
            if self.verbose:
                logger.info(f"🧪 Test mode: Using {len(csv_files)} files")
        
        if self.verbose:
            logger.info(f"  Found {len(csv_files)} CSV files")
        
        all_features = []
        slide_names = []
        
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            
            # Extract slide name
            slide_name = csv_file.stem.replace('_features', '')
            if csv_file.parent != self.input_path:
                slide_name = f"{csv_file.parent.name}/{slide_name}"
            
            df['slide_name'] = slide_name
            df['original_index'] = df.index
            
            all_features.append(df)
            slide_names.append(slide_name)
        
        combined_df = pd.concat(all_features, ignore_index=True)
        
        return combined_df, slide_names
    
    def fit_predict(self, features: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Fit HDBSCAN and predict cluster labels
        
        Args:
            features: Feature DataFrame (uses self.features_df if None)
        
        Returns:
            Cluster labels array (-1 for noise)
        """
        if features is None:
            features = self.features_df
        
        if self.verbose:
            logger.info("Fitting HDBSCAN...")
        
        # Extract feature columns (exclude metadata)
        metadata_cols = ['slide_name', 'original_index', 'file_path']
        feature_cols = [col for col in features.columns if col not in metadata_cols]
        X = features[feature_cols].values
        
        # Initialize clusterer
        self.clusterer = self.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            cluster_selection_method=self.cluster_selection_method,
            metric=self.metric
        )
        
        # Convert to GPU format if needed
        if self.backend == 'gpu':
            X_gpu = self.cudf.DataFrame(X)
            self.labels_ = self.clusterer.fit_predict(X_gpu).to_numpy()
        else:
            self.labels_ = self.clusterer.fit_predict(X)
        
        # Extract probabilities if available
        if hasattr(self.clusterer, 'probabilities_'):
            if self.backend == 'gpu':
                self.probabilities_ = self.clusterer.probabilities_.to_numpy()
            else:
                self.probabilities_ = self.clusterer.probabilities_
        
        n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        n_noise = np.sum(self.labels_ == -1)
        
        if self.verbose:
            logger.info(f"  Found {n_clusters} clusters")
            logger.info(f"  Noise points: {n_noise} ({100*n_noise/len(self.labels_):.1f}%)")
        
        return self.labels_
    
    def save_results(
        self,
        labels: Optional[np.ndarray] = None,
        features: Optional[pd.DataFrame] = None,
        output_file: Optional[str] = None
    ):
        """
        Save clustering results to CSV
        
        Args:
            labels: Cluster labels (uses self.labels_ if None)
            features: Feature DataFrame (uses self.features_df if None)
            output_file: Output file path (auto-generated if None)
        """
        if labels is None:
            labels = self.labels_
        if features is None:
            features = self.features_df
        if output_file is None:
            output_file = self.output_dir / "hdbscan_results.csv"
        else:
            output_file = Path(output_file)
        
        if self.verbose:
            logger.info("Saving results...")
        
        # Create results DataFrame
        results = features.copy()
        results['cluster'] = labels
        
        if self.probabilities_ is not None:
            results['cluster_probability'] = self.probabilities_
        
        output_file.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_file, index=False)
        
        # Save cluster statistics
        stats_file = output_file.parent / "cluster_statistics.csv"
        cluster_counts = pd.Series(labels).value_counts().sort_index()
        stats_df = pd.DataFrame({
            'cluster_id': cluster_counts.index,
            'n_samples': cluster_counts.values
        })
        stats_df.to_csv(stats_file, index=False)
        
        if self.verbose:
            logger.info(f"  Results saved: {output_file}")
            logger.info(f"  Statistics saved: {stats_file}")
    
    def run(self) -> Dict[str, Any]:
        """
        Execute complete HDBSCAN pipeline
        
        Returns:
            Dictionary with clustering results
        """
        if self.verbose:
            logger.info("="*60)
            logger.info("Starting HDBSCAN Clustering Pipeline")
            logger.info("="*60)
        
        # Load data
        self.load_data()
        
        # Fit and predict
        self.fit_predict()
        
        # Save results
        results_file = self.output_dir / "hdbscan_results.csv"
        self.save_results(output_file=results_file)
        
        if self.verbose:
            logger.info("="*60)
            logger.info("Pipeline completed successfully!")
            logger.info("="*60)
        
        return {
            'labels': self.labels_,
            'probabilities': self.probabilities_,
            'n_clusters': len(set(self.labels_)) - (1 if -1 in self.labels_ else 0),
            'n_noise': np.sum(self.labels_ == -1),
            'results_file': str(results_file),
            'slide_names': self.slide_names
        }


def perform_hdbscan_clustering(
    input_path: str,
    output_dir: str,
    min_cluster_size: int = 1000,
    min_samples: int = 100,
    gpu_mode: bool = True,
    verbose: bool = True,
    **kwargs
) -> Dict[str, Any]:
    """
    Convenience function for HDBSCAN clustering
    
    Args:
        input_path: Path to NPZ file or CSV directory
        output_dir: Output directory
        min_cluster_size: Minimum cluster size
        min_samples: Minimum samples in neighborhood
        gpu_mode: Use GPU acceleration
        verbose: Enable verbose output
        **kwargs: Additional parameters for HDBSCANClustering
    
    Returns:
        Dictionary with clustering results
    
    Example:
        >>> results = perform_hdbscan_clustering(
        ...     input_path="features/",
        ...     output_dir="hdbscan_output",
        ...     min_cluster_size=1000
        ... )
    """
    clusterer = HDBSCANClustering(
        input_path=input_path,
        output_dir=output_dir,
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        gpu_mode=gpu_mode,
        verbose=verbose,
        **kwargs
    )
    
    return clusterer.run()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='HDBSCAN clustering for cell features'
    )
    parser.add_argument('--input-path', required=True,
                       help='Path to NPZ file or CSV directory')
    parser.add_argument('--output-dir', required=True,
                       help='Output directory')
    parser.add_argument('--min-cluster-size', type=int, default=1000,
                       help='Minimum cluster size')
    parser.add_argument('--min-samples', type=int, default=100,
                       help='Minimum samples in neighborhood')
    parser.add_argument('--metric', default='euclidean',
                       help='Distance metric')
    parser.add_argument('--no-gpu', action='store_true',
                       help='Disable GPU acceleration')
    parser.add_argument('--test-mode', action='store_true',
                       help='Test mode (load only 2 files)')
    parser.add_argument('--quiet', action='store_true',
                       help='Disable verbose output')
    
    args = parser.parse_args()
    
    perform_hdbscan_clustering(
        input_path=args.input_path,
        output_dir=args.output_dir,
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        metric=args.metric,
        gpu_mode=not args.no_gpu,
        test_mode=args.test_mode,
        verbose=not args.quiet
    )
