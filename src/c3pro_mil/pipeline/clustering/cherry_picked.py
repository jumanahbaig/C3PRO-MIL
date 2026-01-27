"""
Cherry-Picked Slides Clustering Analysis Module

Refactored from 05_clustering_analysis_cherry_picked.py
Performs clustering analysis on manually selected slides with elbow method optimization.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
import umap
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
import warnings
import json

warnings.filterwarnings('ignore')

# Attempt to import logger
try:
    from c3pro_mil.utils.logger import setup_logger
    logger = setup_logger("cherry_picked_clustering")
except ImportError:
    import logging
    logger = logging.getLogger("cherry_picked_clustering")
    logging.basicConfig(level=logging.INFO)

# Optional GPU acceleration
try:
    from cuml.cluster import KMeans as cuKMeans
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False


# Default cherry-picked slide IDs (PDAC100 project)
DEFAULT_CHERRY_PICKED_SLIDES = [
    "22HI056326-1-A01-7",
    "22HI055605-1-A02-1",
    "22HI054435-1-A01-2",
    "22HI055607-1-A01-1",
    "22HI054597-1-A02-9",
    "22HI054896-1-A01-4",
    "22HI056822-1-A01-1",
    "22HI056822-1-A02-1",
    "22HI055972-1-A02-1",
    "22HI056639-1-A02-6",
    "22HI055972-1-A01-9",
    "22HI056821-1-A01-6",
    "22HI054954-1-A02-4",
    "22HI055808-1-A01-13",
    "22HI055422-2-B01-1",
    "22HI055423-1-A01-1"
]


class CherryPickedClustering:
    """
    Clustering analysis for cherry-picked slides
    
    Performs K-means clustering with elbow method optimization and UMAP visualization
    on a manually selected subset of slides.
    
    Refactored from 05_clustering_analysis_cherry_picked.py
    """
    
    def __init__(
        self,
        features_dir: str,
        output_dir: str = "clustering_results_cherry_picked",
        target_slides: Optional[List[str]] = None,
        k_range: Optional[List[int]] = None,
        gpu_mode: bool = False,
        verbose: bool = True
    ):
        """
        Initialize cherry-picked clustering analysis
        
        Args:
            features_dir: Directory containing feature CSV files
            output_dir: Output directory for results
            target_slides: List of target slide IDs (uses default if None)
            k_range: Range of k values for elbow method (default: 5 to 100 by 5)
            gpu_mode: Use GPU acceleration if available
            verbose: Enable verbose output
        """
        self.features_dir = Path(features_dir)
        self.output_dir = Path(output_dir)
        self.target_slides = target_slides or DEFAULT_CHERRY_PICKED_SLIDES
        self.k_range = k_range or list(range(5, 101, 5))
        self.gpu_mode = gpu_mode and GPU_AVAILABLE
        self.verbose = verbose
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Results storage
        self.combined_features = None
        self.sample_info = None
        self.umap_embedding = None
        self.optimal_k = None
        self.cluster_labels = None
        self.elbow_results = None
        
        if self.verbose:
            logger.info("="*60)
            logger.info("Cherry-Picked Slides Clustering Analysis")
            logger.info("="*60)
            logger.info(f"  Features directory: {self.features_dir}")
            logger.info(f"  Output directory: {self.output_dir}")
            logger.info(f"  Target slides: {len(self.target_slides)}")
            logger.info(f"  K range: {self.k_range[0]}-{self.k_range[-1]}")
            logger.info(f"  GPU mode: {self.gpu_mode}")
    
    def load_features(self) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Load features from cherry-picked slides only
        
        Returns:
            Tuple of (combined_features, sample_info)
        """
        if self.verbose:
            logger.info("Loading cherry-picked features...")
        
        # Find all feature files
        all_files = list(self.features_dir.glob("*_features.csv"))
        if not all_files:
            all_files = list(self.features_dir.glob("*.csv"))
        
        if not all_files:
            raise ValueError(f"No feature files found in {self.features_dir}")
        
        # Filter for cherry-picked slides
        target_files = []
        missing_slides = []
        
        for slide_id in self.target_slides:
            matching = [f for f in all_files if slide_id in f.name]
            if matching:
                target_files.extend(matching)
            else:
                missing_slides.append(slide_id)
        
        if missing_slides and self.verbose:
            logger.warning(f"Missing files for {len(missing_slides)} slides: {missing_slides[:3]}...")
        
        if not target_files:
            raise ValueError(f"No files found for target slides in {self.features_dir}")
        
        if self.verbose:
            logger.info(f"  Found {len(target_files)} files for {len(target_files)} slides")
        
        # Load and combine features
        all_features = []
        all_info = []
        
        for file_path in target_files:
            try:
                df = pd.read_csv(file_path)
                slide_name = file_path.stem.replace('_features', '')
                
                # Extract features and metadata
                if 'filename' in df.columns:
                    features = df[[col for col in df.columns if col != 'filename']].values
                    filenames = df['filename'].values
                else:
                    features = df.iloc[:, 1:].values
                    filenames = df.iloc[:, 0].values
                
                # Create sample info
                info = pd.DataFrame({
                    'slide_name': slide_name,
                    'tile_filename': filenames,
                    'cell_index': range(len(features))
                })
                
                all_features.append(features)
                all_info.append(info)
                
            except Exception as e:
                if self.verbose:
                    logger.warning(f"Failed to load {file_path.name}: {e}")
                continue
        
        # Combine all features
        self.combined_features = np.vstack(all_features)
        self.sample_info = pd.concat(all_info, ignore_index=True)
        
        if self.verbose:
            logger.info(f"  Loaded {len(self.sample_info):,} cells")
            logger.info(f"  Feature dimensions: {self.combined_features.shape[1]}")
        
        return self.combined_features, self.sample_info
    
    def elbow_method(
        self,
        features: Optional[np.ndarray] = None,
        k_range: Optional[List[int]] = None
    ) -> int:
        """
        Determine optimal number of clusters using elbow method
        
        Args:
            features: Feature array (uses self.combined_features if None)
            k_range: K values to test (uses self.k_range if None)
        
        Returns:
            Optimal k value
        """
        if features is None:
            features = self.combined_features
        if k_range is None:
            k_range = self.k_range
        
        if self.verbose:
            logger.info(f"Performing elbow method analysis (k={k_range[0]}-{k_range[-1]})...")
        
        inertias = []
        silhouette_scores = []
        
        for k in k_range:
            # Choose algorithm based on GPU availability and dataset size
            if self.gpu_mode:
                kmeans = cuKMeans(n_clusters=k, random_state=42)
            elif len(features) > 1000000:
                kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=10000)
            else:
                kmeans = KMeans(n_clusters=k, random_state=42)
            
            labels = kmeans.fit_predict(features)
            inertias.append(kmeans.inertia_)
            
            # Calculate silhouette score on sample if dataset is large
            if len(features) > 50000:
                sample_idx = np.random.choice(len(features), 50000, replace=False)
                sil_score = silhouette_score(features[sample_idx], labels[sample_idx])
            else:
                sil_score = silhouette_score(features, labels)
            
            silhouette_scores.append(sil_score)
            
            if self.verbose:
                logger.info(f"  k={k:2d}: inertia={kmeans.inertia_:.2e}, silhouette={sil_score:.3f}")
        
        self.elbow_results = {
            'k_values': k_range,
            'inertias': inertias,
            'silhouette_scores': silhouette_scores
        }
        
        # Find elbow point using derivative method
        self.optimal_k = self._find_elbow_point(k_range, inertias)
        
        if self.verbose:
            logger.info(f"  Optimal k: {self.optimal_k}")
        
        return self.optimal_k
    
    def _find_elbow_point(self, k_values: List[int], inertias: List[float]) -> int:
        """Find elbow point in inertia curve using second derivative"""
        # Normalize inertias
        inertias = np.array(inertias)
        inertias_norm = (inertias - inertias.min()) / (inertias.max() - inertias.min())
        
        # Calculate second derivative
        second_deriv = np.diff(inertias_norm, n=2)
        
        # Find point with maximum curvature
        elbow_idx = np.argmax(second_deriv) + 2  # +2 due to two diff operations
        
        return k_values[elbow_idx]
    
    def perform_umap(
        self,
        features: Optional[np.ndarray] = None,
        n_components: int = 3,
        n_neighbors: int = 15,
        min_dist: float = 0.1
    ) -> np.ndarray:
        """
        Perform UMAP dimensionality reduction
        
        Args:
            features: Feature array (uses self.combined_features if None)
            n_components: Number of UMAP dimensions
            n_neighbors: UMAP n_neighbors parameter
            min_dist: UMAP min_dist parameter
        
        Returns:
            UMAP embedding array
        """
        if features is None:
            features = self.combined_features
        
        if self.verbose:
            logger.info(f"Performing UMAP (n_components={n_components})...")
        
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=42
        )
        
        self.umap_embedding = reducer.fit_transform(features)
        
        if self.verbose:
            logger.info(f"  UMAP embedding shape: {self.umap_embedding.shape}")
        
        return self.umap_embedding
    
    def perform_clustering(
        self,
        features: Optional[np.ndarray] = None,
        n_clusters: Optional[int] = None
    ) -> np.ndarray:
        """
        Perform K-means clustering
        
        Args:
            features: Feature array (uses self.combined_features if None)
            n_clusters: Number of clusters (uses self.optimal_k if None)
        
        Returns:
            Cluster labels array
        """
        if features is None:
            features = self.combined_features
        if n_clusters is None:
            n_clusters = self.optimal_k or 30
        
        if self.verbose:
            logger.info(f"Performing K-means clustering (k={n_clusters})...")
        
        # Choose algorithm
        if self.gpu_mode:
            kmeans = cuKMeans(n_clusters=n_clusters, random_state=42)
        elif len(features) > 1000000:
            kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=10000)
        else:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        
        self.cluster_labels = kmeans.fit_predict(features)
        
        if self.verbose:
            unique_clusters = np.unique(self.cluster_labels)
            logger.info(f"  Assigned samples to {len(unique_clusters)} clusters")
        
        return self.cluster_labels
    
    def save_results(self, output_file: Optional[str] = None):
        """
        Save clustering results
        
        Args:
            output_file: Output CSV path (auto-generated if None)
        """
        if output_file is None:
            output_file = self.output_dir / "final_results.csv"
        else:
            output_file = Path(output_file)
        
        if self.verbose:
            logger.info("Saving results...")
        
        # Combine all results
        results_df = self.sample_info.copy()
        
        if self.umap_embedding is not None:
            results_df['umap_x'] = self.umap_embedding[:, 0]
            results_df['umap_y'] = self.umap_embedding[:, 1]
            results_df['umap_z'] = self.umap_embedding[:, 2]
        
        if self.cluster_labels is not None:
            results_df['cluster'] = self.cluster_labels
        
        results_df.to_csv(output_file, index=False)
        
        # Save elbow analysis results
        if self.elbow_results:
            elbow_df = pd.DataFrame(self.elbow_results)
            elbow_df.to_csv(self.output_dir / "elbow_analysis.csv", index=False)
        
        # Save summary
        summary = {
            'target_slides': self.target_slides,
            'total_cells': len(self.sample_info),
            'feature_dimensions': self.combined_features.shape[1],
            'optimal_k': self.optimal_k,
            'k_range': self.k_range
        }
        
        with open(self.output_dir / 'analysis_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        if self.verbose:
            logger.info(f"  Results saved: {output_file}")
    
    def run(self) -> Dict[str, Any]:
        """
        Execute complete cherry-picked clustering pipeline
        
        Returns:
            Dictionary with results
        """
        if self.verbose:
            logger.info("="*60)
            logger.info("Starting Cherry-Picked Clustering Pipeline")
            logger.info("="*60)
        
        # Load features
        self.load_features()
        
        # Elbow method
        self.elbow_method()
        
        # UMAP
        self.perform_umap()
        
        # Clustering with optimal k
        self.perform_clustering()
        
        # Save results
        self.save_results()
        
        if self.verbose:
            logger.info("="*60)
            logger.info("Pipeline completed successfully!")
            logger.info("="*60)
        
        return {
            'features': self.combined_features,
            'sample_info': self.sample_info,
            'umap_embedding': self.umap_embedding,
            'clusters': self.cluster_labels,
            'optimal_k': self.optimal_k,
            'elbow_results': self.elbow_results,
            'results_file': str(self.output_dir / "final_results.csv")
        }


def perform_cherry_picked_clustering(
    features_dir: str,
    output_dir: str = "clustering_results_cherry_picked",
    target_slides: Optional[List[str]] = None,
    gpu_mode: bool = False,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Convenience function for cherry-picked clustering
    
    Args:
        features_dir: Directory containing feature CSV files
        output_dir: Output directory
        target_slides: List of target slide IDs (uses default if None)
        gpu_mode: Use GPU acceleration
        verbose: Enable verbose output
    
    Returns:
        Dictionary with clustering results
    
    Example:
        >>> results = perform_cherry_picked_clustering(
        ...     features_dir="features/",
        ...     output_dir="cherry_picked_results"
        ... )
    """
    clusterer = CherryPickedClustering(
        features_dir=features_dir,
        output_dir=output_dir,
        target_slides=target_slides,
        gpu_mode=gpu_mode,
        verbose=verbose
    )
    
    return clusterer.run()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Cherry-picked slides clustering analysis'
    )
    parser.add_argument('--features-dir', required=True,
                       help='Directory containing feature CSV files')
    parser.add_argument('--output-dir', default='clustering_results_cherry_picked',
                       help='Output directory')
    parser.add_argument('--slides', nargs='+',
                       help='Target slide IDs (uses default if not specified)')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU acceleration')
    parser.add_argument('--quiet', action='store_true',
                       help='Disable verbose output')
    
    args = parser.parse_args()
    
    perform_cherry_picked_clustering(
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        target_slides=args.slides,
        gpu_mode=args.gpu,
        verbose=not args.quiet
    )
