"""
UMAP + K-means Clustering Module

Refactored from 04_05_umap_3d_kmeans30.py
Preserves 100% of original clustering logic.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import umap
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

# Attempt to import logger
try:
    from c3pro_mil.utils.logger import setup_logger
    logger = setup_logger("kmeans_clustering")
except ImportError:
    import logging
    logger = logging.getLogger("kmeans_clustering")
    logging.basicConfig(level=logging.INFO)


class KMeansClustering:
    """
    UMAP + K-means clustering for cell features
    
    Performs dimensionality reduction with UMAP followed by K-means clustering.
    Generates 3D visualizations and exports cluster assignments.
    
    Refactored from 04_05_umap_3d_kmeans30.py
    """
    
    def __init__(
        self,
        features_path: str,
        output_dir: str,
        n_clusters: int = 30,
        n_neighbors: int = 30,
        min_dist: float = 0.0,
        n_components: int = 3,
        random_state: int = 42,
        verbose: bool = True
    ):
        """
        Initialize K-means clustering pipeline
        
        Args:
            features_path: Path to features CSV file
            output_dir: Directory for output files
            n_clusters: Number of K-means clusters
            n_neighbors: UMAP n_neighbors parameter
            min_dist: UMAP minimum distance parameter
            n_components: Number of UMAP components (use 3 for 3D visualization)
            random_state: Random seed for reproducibility
            verbose: Enable verbose output
        """
        self.features_path = Path(features_path)
        self.output_dir = Path(output_dir)
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.n_components = n_components
        self.random_state = random_state
        self.verbose = verbose
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Storage for results
        self.features = None
        self.paths = None
        self.embedding = None
        self.clusters = None
        
        if self.verbose:
            logger.info("Initialized K-means Clustering Pipeline")
            logger.info(f"  Features: {self.features_path}")
            logger.info(f"  Output: {self.output_dir}")
            logger.info(f"  K-means clusters: {self.n_clusters}")
            logger.info(f"  UMAP parameters: n_neighbors={self.n_neighbors}, "
                       f"min_dist={self.min_dist}, n_components={self.n_components}")
    
    def load_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load features from CSV file
        
        Returns:
            Tuple of (features array, paths array)
        """
        if self.verbose:
            logger.info("Loading features...")
        
        df = pd.read_csv(self.features_path)
        
        # Extract features and paths
        self.features = df.drop('path', axis=1).values
        self.paths = df['path'].values
        
        if self.verbose:
            logger.info(f"  Loaded {len(self.paths)} samples")
            logger.info(f"  Feature dimensions: {self.features.shape}")
        
        return self.features, self.paths
    
    def perform_umap(self, features: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Perform UMAP dimensionality reduction
        
        Args:
            features: Feature array (uses self.features if None)
        
        Returns:
            UMAP embedding array
        """
        if features is None:
            features = self.features
        
        if self.verbose:
            logger.info("Performing UMAP dimensionality reduction...")
        
        reducer = umap.UMAP(
            n_neighbors=self.n_neighbors,
            min_dist=self.min_dist,
            n_components=self.n_components,
            random_state=self.random_state
        )
        
        self.embedding = reducer.fit_transform(features)
        
        if self.verbose:
            logger.info(f"  UMAP embedding shape: {self.embedding.shape}")
        
        return self.embedding
    
    def perform_clustering(
        self,
        embedding: Optional[np.ndarray] = None,
        n_clusters: Optional[int] = None
    ) -> np.ndarray:
        """
        Perform K-means clustering
        
        Args:
            embedding: Embedding array (uses self.embedding if None)
            n_clusters: Number of clusters (uses self.n_clusters if None)
        
        Returns:
            Cluster assignment array
        """
        if embedding is None:
            embedding = self.embedding
        if n_clusters is None:
            n_clusters = self.n_clusters
        
        if self.verbose:
            logger.info(f"Performing K-means clustering (k={n_clusters})...")
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state)
        self.clusters = kmeans.fit_predict(embedding)
        
        if self.verbose:
            unique_clusters = np.unique(self.clusters)
            logger.info(f"  Assigned {len(self.clusters)} samples to {len(unique_clusters)} clusters")
        
        return self.clusters
    
    def plot_3d_umap(
        self,
        embedding: Optional[np.ndarray] = None,
        clusters: Optional[np.ndarray] = None,
        output_path: Optional[str] = None
    ):
        """
        Create 3D UMAP visualization
        
        Args:
            embedding: UMAP embedding (uses self.embedding if None)
            clusters: Cluster labels (uses self.clusters if None)
            output_path: Output file path (auto-generated if None)
        """
        if embedding is None:
            embedding = self.embedding
        if clusters is None:
            clusters = self.clusters
        if output_path is None:
            output_path = self.output_dir / "umap_3d.png"
        else:
            output_path = Path(output_path)
        
        if self.verbose:
            logger.info("Creating 3D visualization...")
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(
            embedding[:, 0],
            embedding[:, 1],
            embedding[:, 2],
            c=clusters,
            cmap='Spectral',
            s=5
        )
        
        plt.colorbar(scatter)
        ax.set_title('3D UMAP Visualization with K-means Clustering')
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        if self.verbose:
            logger.info(f"  Saved visualization: {output_path}")
    
    def save_results(
        self,
        embedding: Optional[np.ndarray] = None,
        clusters: Optional[np.ndarray] = None,
        paths: Optional[np.ndarray] = None,
        output_path: Optional[str] = None
    ):
        """
        Save UMAP coordinates and cluster assignments
        
        Args:
            embedding: UMAP embedding (uses self.embedding if None)
            clusters: Cluster labels (uses self.clusters if None)
            paths: Sample paths (uses self.paths if None)
            output_path: Output CSV path (auto-generated if None)
        """
        if embedding is None:
            embedding = self.embedding
        if clusters is None:
            clusters = self.clusters
        if paths is None:
            paths = self.paths
        if output_path is None:
            output_path = self.output_dir / "umap_results.csv"
        else:
            output_path = Path(output_path)
        
        if self.verbose:
            logger.info("Saving results...")
        
        results = pd.DataFrame({
            'path': paths,
            'umap_x': embedding[:, 0],
            'umap_y': embedding[:, 1],
            'umap_z': embedding[:, 2],
            'cluster': clusters
        })
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)
        
        if self.verbose:
            logger.info(f"  Saved results: {output_path}")
    
    def run(self) -> Dict[str, Any]:
        """
        Execute complete UMAP + K-means pipeline
        
        Returns:
            Dictionary with results and paths
        """
        if self.verbose:
            logger.info("="*60)
            logger.info("Starting UMAP + K-means Clustering Pipeline")
            logger.info("="*60)
        
        # Load features
        self.load_features()
        
        # UMAP dimensionality reduction
        self.perform_umap()
        
        # K-means clustering
        self.perform_clustering()
        
        # Create visualization
        viz_path = self.output_dir / "umap_3d.png"
        self.plot_3d_umap(output_path=viz_path)
        
        # Save results
        results_path = self.output_dir / "umap_results.csv"
        self.save_results(output_path=results_path)
        
        if self.verbose:
            logger.info("="*60)
            logger.info("Pipeline completed successfully!")
            logger.info("="*60)
        
        return {
            'embedding': self.embedding,
            'clusters': self.clusters,
            'paths': self.paths,
            'n_clusters': self.n_clusters,
            'results_file': str(results_path),
            'visualization_file': str(viz_path)
        }


def perform_kmeans_clustering(
    features_path: str,
    output_dir: str,
    n_clusters: int = 30,
    n_neighbors: int = 30,
    min_dist: float = 0.0,
    n_components: int = 3,
    random_state: int = 42,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Convenience function for UMAP + K-means clustering
    
    Args:
        features_path: Path to features CSV file
        output_dir: Directory for output files
        n_clusters: Number of K-means clusters
        n_neighbors: UMAP n_neighbors parameter
        min_dist: UMAP minimum distance parameter
        n_components: Number of UMAP components
        random_state: Random seed
        verbose: Enable verbose output
    
    Returns:
        Dictionary with clustering results
    
    Example:
        >>> results = perform_kmeans_clustering(
        ...     features_path="features/features.csv",
        ...     output_dir="umap_output",
        ...     n_clusters=30
        ... )
    """
    clusterer = KMeansClustering(
        features_path=features_path,
        output_dir=output_dir,
        n_clusters=n_clusters,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=n_components,
        random_state=random_state,
        verbose=verbose
    )
    
    return clusterer.run()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='UMAP + K-means clustering for cell features'
    )
    parser.add_argument('--features-path', required=True,
                       help='Path to features CSV file')
    parser.add_argument('--output-dir', required=True,
                       help='Output directory')
    parser.add_argument('--n-clusters', type=int, default=30,
                       help='Number of K-means clusters')
    parser.add_argument('--n-neighbors', type=int, default=30,
                       help='UMAP n_neighbors parameter')
    parser.add_argument('--min-dist', type=float, default=0.0,
                       help='UMAP min_dist parameter')
    parser.add_argument('--n-components', type=int, default=3,
                       help='Number of UMAP components')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--quiet', action='store_true',
                       help='Disable verbose output')
    
    args = parser.parse_args()
    
    perform_kmeans_clustering(
        features_path=args.features_path,
        output_dir=args.output_dir,
        n_clusters=args.n_clusters,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        n_components=args.n_components,
        random_state=args.random_state,
        verbose=not args.quiet
    )
