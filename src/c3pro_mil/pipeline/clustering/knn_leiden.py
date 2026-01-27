"""
KNN-Leiden Clustering Module

Implements KNN graph construction and Leiden community detection for
feature-based clustering of histopathology tiles.

Supports:
- Per-slide clustering (Phase 1)
- Global clustering (Phase 2)
- GPU acceleration (cuML, rapids-singlecell)
- Batch effect correction (Harmony)
- UMAP visualization
"""

import numpy as np
import pandas as pd
import warnings
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Union
import time
import gc
import json

# Core dependencies
try:
    import scanpy as sc
    import igraph as ig
    from sklearn.neighbors import NearestNeighbors
    SCANPY_AVAILABLE = True
except ImportError:
    SCANPY_AVAILABLE = False
    warnings.warn("scanpy/igraph not available. Install: pip install scanpy igraph-python leidenalg")

# Optional: UMAP
try:
    from umap import UMAP
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

# Optional: GPU acceleration
try:
    from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

# Optional: GPU Leiden
try:
    import rapids_singlecell as rsc
    GPU_LEIDEN_AVAILABLE = True
except ImportError:
    GPU_LEIDEN_AVAILABLE = False

# Optional: Harmony batch correction
try:
    import torch
    from harmony import harmonize
    HARMONY_AVAILABLE = True
except ImportError:
    HARMONY_AVAILABLE = False


class KNNLeidenClustering:
    """
    KNN-Leiden clustering for histopathology features
    
    Pipeline:
    1. Load features (CSV or NPZ)
    2. Build KNN graph (CPU or GPU)
    3. Leiden community detection
    4. Optional: UMAP visualization
    5. Optional: Harmony batch correction
    
    Example:
        # Per-slide clustering
        clusterer = KNNLeidenClustering(
            k_neighbors=30,
            resolution=0.6,
            use_gpu=True
        )
        
        results = clusterer.cluster_per_slide(
            features_dir='features/',
            output_dir='clusters_phase1/'
        )
        
        # Global clustering
        results = clusterer.cluster_global(
            features_dir='features/',
            output_dir='clusters_phase2/'
        )
    """
    
    def __init__(
        self,
        k_neighbors: int = 30,
        resolution: float = 0.6,
        use_gpu: bool = False,
        use_harmony: bool = False,
        random_state: int = 42,
        verbose: bool = True
    ):
        """
        Initialize KNN-Leiden clustering
        
        Args:
            k_neighbors: Number of nearest neighbors for KNN graph
            resolution: Leiden resolution parameter (higher = more clusters)
            use_gpu: Use GPU acceleration if available
            use_harmony: Apply Harmony batch correction
            random_state: Random seed for reproducibility
            verbose: Enable progress output
        """
        self.k_neighbors = k_neighbors
        self.resolution = resolution
        self.random_state = random_state
        self.verbose = verbose
        
        # Check GPU availability
        self.use_gpu = use_gpu and GPU_AVAILABLE
        if use_gpu and not GPU_AVAILABLE:
            warnings.warn("GPU requested but cuML not available. Using CPU.")
        
        # Check Harmony availability
        self.use_harmony = use_harmony and HARMONY_AVAILABLE
        if use_harmony and not HARMONY_AVAILABLE:
            warnings.warn("Harmony requested but not available. Skipping batch correction.")
        
        if self.verbose:
            print(f"KNN-Leiden Clustering")
            print(f"  K neighbors: {k_neighbors}")
            print(f"  Resolution: {resolution}")
            print(f"  GPU: {'Yes' if self.use_gpu else 'No'}")
            print(f"  Harmony: {'Yes' if self.use_harmony else 'No'}")
    
    def build_knn_graph(
        self,
        features: np.ndarray,
        k: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build KNN graph
        
        Args:
            features: Feature array (N x D)
            k: Number of neighbors (defaults to self.k_neighbors)
        
        Returns:
            Tuple of (distances, indices)
        """
        if k is None:
            k = self.k_neighbors
        
        start_time = time.time()
        
        if self.use_gpu:
            if self.verbose:
                print(f"Building KNN graph (GPU, k={k})...")
            
            # Convert to GPU
            features_gpu = cp.asarray(features, dtype=cp.float32)
            
            # Build KNN
            knn = cuNearestNeighbors(n_neighbors=k, metric='euclidean')
            knn.fit(features_gpu)
            distances, indices = knn.kneighbors(features_gpu)
            
            # Convert back to CPU
            distances = cp.asnumpy(distances)
            indices = cp.asnumpy(indices)
            
            # Cleanup GPU memory
            del features_gpu
            if GPU_AVAILABLE:
                cp.get_default_memory_pool().free_all_blocks()
                gc.collect()
        else:
            if self.verbose:
                print(f"Building KNN graph (CPU, k={k})...")
            
            knn = NearestNeighbors(n_neighbors=k, metric='euclidean', n_jobs=-1)
            knn.fit(features)
            distances, indices = knn.kneighbors(features)
        
        elapsed = time.time() - start_time
        if self.verbose:
            print(f"  KNN graph built in {elapsed:.1f}s")
        
        return distances, indices
    
    def leiden_clustering(
        self,
        features: np.ndarray,
        knn_indices: np.ndarray,
        resolution: Optional[float] = None
    ) -> np.ndarray:
        """
        Perform Leiden clustering on KNN graph
        
        Args:
            features: Feature array (N x D)
            knn_indices: KNN indices from build_knn_graph()
            resolution: Leiden resolution (defaults to self.resolution)
        
        Returns:
            Cluster labels (N,)
        """
        if resolution is None:
            resolution = self.resolution
        
        start_time = time.time()
        
        if self.verbose:
            print(f"Running Leiden clustering (resolution={resolution})...")
        
        # Create AnnData object
        adata = sc.AnnData(features.astype(np.float32))
        
        # Build connectivities from KNN indices
        n_samples = features.shape[0]
        n_neighbors = knn_indices.shape[1]
        
        # Create sparse connectivity matrix
        from scipy.sparse import csr_matrix
        row_indices = np.repeat(np.arange(n_samples), n_neighbors)
        col_indices = knn_indices.flatten()
        data = np.ones(len(row_indices))
        
        connectivities = csr_matrix(
            (data, (row_indices, col_indices)),
            shape=(n_samples, n_samples)
        )
        
        # Make symmetric
        connectivities = connectivities + connectivities.T
        connectivities.data = np.ones_like(connectivities.data)
        
        # Store in AnnData
        adata.obsp['connectivities'] = connectivities
        adata.obsp['distances'] = connectivities.copy()  # Use same for distances
        
        # Run Leiden
        if self.use_gpu and GPU_LEIDEN_AVAILABLE:
            if self.verbose:
                print("  Using GPU Leiden (rapids-singlecell)...")
            rsc.tl.leiden(
                adata,
                resolution=resolution,
                random_state=self.random_state,
                key_added='leiden'
            )
        else:
            sc.tl.leiden(
                adata,
                resolution=resolution,
                random_state=self.random_state,
                key_added='leiden'
            )
        
        clusters = adata.obs['leiden'].astype(int).values
        
        elapsed = time.time() - start_time
        n_clusters = len(np.unique(clusters))
        
        if self.verbose:
            print(f"  Found {n_clusters} clusters in {elapsed:.1f}s")
        
        return clusters
    
    def apply_harmony(
        self,
        features: np.ndarray,
        batch_labels: np.ndarray
    ) -> np.ndarray:
        """
        Apply Harmony batch effect correction
        
        Args:
            features: Feature array (N x D)
            batch_labels: Batch identifiers (N,)
        
        Returns:
            Corrected features (N x D)
        """
        if not HARMONY_AVAILABLE:
            warnings.warn("Harmony not available. Returning original features.")
            return features
        
        if self.verbose:
            print("Applying Harmony batch correction...")
        
        start_time = time.time()
        
        # Convert to torch tensors
        features_tensor = torch.from_numpy(features.astype(np.float32))
        
        # Create batch one-hot encoding
        unique_batches = np.unique(batch_labels)
        batch_indices = {batch: i for i, batch in enumerate(unique_batches)}
        batch_nums = np.array([batch_indices[b] for b in batch_labels])
        
        # Run Harmony
        corrected = harmonize(
            features_tensor,
            batch_nums,
            max_iter_harmony=10
        )
        
        corrected_features = corrected.numpy()
        
        elapsed = time.time() - start_time
        if self.verbose:
            print(f"  Harmony completed in {elapsed:.1f}s")
        
        return corrected_features
    
    def compute_umap(
        self,
        features: np.ndarray,
        n_components: int = 2,
        n_neighbors: int = 15,
        min_dist: float = 0.1
    ) -> np.ndarray:
        """
        Compute UMAP embedding
        
        Args:
            features: Feature array (N x D)
            n_components: UMAP dimensions (2 or 3)
            n_neighbors: UMAP n_neighbors parameter
            min_dist: UMAP min_dist parameter
        
        Returns:
            UMAP embedding (N x n_components)
        """
        if not UMAP_AVAILABLE:
            warnings.warn("UMAP not available. Skipping.")
            return None
        
        if self.verbose:
            print(f"Computing UMAP ({n_components}D)...")
        
        start_time = time.time()
        
        umap_model = UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=self.random_state,
            verbose=False
        )
        
        embedding = umap_model.fit_transform(features)
        
        elapsed = time.time() - start_time
        if self.verbose:
            print(f"  UMAP completed in {elapsed:.1f}s")
        
        return embedding
    
    def cluster_features(
        self,
        features: np.ndarray,
        sample_info: Optional[pd.DataFrame] = None,
        compute_umap: bool = True
    ) -> Dict:
        """
        Complete clustering pipeline
        
        Args:
            features: Feature array (N x D)
            sample_info: Metadata DataFrame (optional)
            compute_umap: Whether to compute UMAP embedding
        
        Returns:
            Dict with keys: clusters, umap_embedding, knn_indices, knn_distances
        """
        results = {}
        
        # Apply Harmony if requested
        if self.use_harmony and sample_info is not None and 'slide_name' in sample_info.columns:
            features = self.apply_harmony(features, sample_info['slide_name'].values)
            results['harmony_corrected'] = True
        else:
            results['harmony_corrected'] = False
        
        # Build KNN graph
        distances, indices = self.build_knn_graph(features)
        results['knn_distances'] = distances
        results['knn_indices'] = indices
        
        # Leiden clustering
        clusters = self.leiden_clustering(features, indices)
        results['clusters'] = clusters
        results['n_clusters'] = len(np.unique(clusters))
        
        # UMAP embedding
        if compute_umap and UMAP_AVAILABLE:
            embedding = self.compute_umap(features)
            results['umap_embedding'] = embedding
        else:
            results['umap_embedding'] = None
        
        return results
    
    def cluster_per_slide(
        self,
        features_dir: Path,
        output_dir: Path,
        diagnostics_filter: Optional[List[str]] = None,
        slides_filter: Optional[List[str]] = None
    ) -> Dict:
        """
        Cluster each slide independently (Phase 1)
        
        Args:
            features_dir: Directory with hierarchical CSV structure
            output_dir: Where to save results
            diagnostics_filter: Only process these diagnostics
            slides_filter: Only process these slides
        
        Returns:
            Dict with clustering statistics
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load features hierarchically
        from .leiden_utils import load_features_hierarchical, save_clustering_results
        
        features, sample_info = load_features_hierarchical(
            features_dir,
            diagnostics_filter=diagnostics_filter,
            slides_filter=slides_filter
        )
        
        # Process each slide separately
        all_results = []
        
        for slide_name in sample_info['slide_name'].unique():
            if self.verbose:
                print(f"\nProcessing slide: {slide_name}")
            
            # Get slide data
            slide_mask = sample_info['slide_name'] == slide_name
            slide_features = features[slide_mask]
            slide_info = sample_info[slide_mask].copy()
            
            # Cluster
            results = self.cluster_features(slide_features, slide_info)
            
            # Add clusters to sample info
            slide_info['cluster'] = results['clusters']
            if results['umap_embedding'] is not None:
                slide_info['umap_1'] = results['umap_embedding'][:, 0]
                slide_info['umap_2'] = results['umap_embedding'][:, 1]
            
            # Save
            slide_output = output_dir / f"{slide_name}_clusters.csv"
            slide_info.to_csv(slide_output, index=False)
            
            all_results.append({
                'slide_name': slide_name,
                'n_cells': len(slide_features),
                'n_clusters': results['n_clusters']
            })
        
        # Save summary
        summary_df = pd.DataFrame(all_results)
        summary_df.to_csv(output_dir / 'clustering_summary.csv', index=False)
        
        if self.verbose:
            print(f"\nClustering complete!")
            print(f"  Total slides: {len(all_results)}")
            print(f"  Results saved to: {output_dir}")
        
        return {'summary': summary_df, 'output_dir': output_dir}
    
    def cluster_global(
        self,
        features_dir: Path,
        output_dir: Path,
        diagnostics_filter: Optional[List[str]] = None,
        slides_filter: Optional[List[str]] = None
    ) -> Dict:
        """
        Global clustering across all slides (Phase 2)
        
        Args:
            features_dir: Directory with features
            output_dir: Where to save results
            diagnostics_filter: Only process these diagnostics
            slides_filter: Only process these slides
        
        Returns:
            Dict with results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load all features
        from .leiden_utils import load_features_hierarchical
        
        features, sample_info = load_features_hierarchical(
            features_dir,
            diagnostics_filter=diagnostics_filter,
            slides_filter=slides_filter
        )
        
        if self.verbose:
            print(f"\nGlobal clustering: {len(features):,} cells from {sample_info['slide_name'].nunique()} slides")
        
        # Cluster
        results = self.cluster_features(features, sample_info, compute_umap=True)
        
        # Add results to sample info
        sample_info['cluster'] = results['clusters']
        if results['umap_embedding'] is not None:
            sample_info['umap_1'] = results['umap_embedding'][:, 0]
            sample_info['umap_2'] = results['umap_embedding'][:, 1]
        
        # Save
        sample_info.to_csv(output_dir / 'final_clusters.csv', index=False)
        
        # Save metadata
        metadata = {
            'k_neighbors': self.k_neighbors,
            'resolution': self.resolution,
            'n_cells': len(features),
            'n_slides': sample_info['slide_name'].nunique(),
            'n_clusters': results['n_clusters'],
            'use_gpu': self.use_gpu,
            'use_harmony': results['harmony_corrected']
        }
        
        with open(output_dir / 'clustering_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        if self.verbose:
            print(f"\nGlobal clustering complete!")
            print(f"  Clusters: {results['n_clusters']}")
            print(f"  Results saved to: {output_dir}")
        
        return {'sample_info': sample_info, 'metadata': metadata, 'output_dir': output_dir}
