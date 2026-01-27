"""
Clustering modules

Multiple clustering algorithms:
- knn_leiden: Two-phase KNN + Leiden (graph-based)
- kmeans: K-means + UMAP dimensionality reduction  
- hdbscan: Hierarchical density-based clustering with GPU support
- cherry_picked: Analysis on curated slide subset
"""

import warnings

# KNN-Leiden clustering
try:
    from .knn_leiden import KNNLeidenClustering
    from .leiden_utils import (
        load_features_hierarchical,
        load_npz_features,
        save_clustering_results,
        compute_cluster_statistics
    )
    _knn_leiden_available = True
except ImportError as e:
    _knn_leiden_available = False
    if "scanpy" not in str(e) and "igraph" not in str(e):
        warnings.warn(f"KNN-Leiden clustering unavailable: {e}")

# K-means clustering
try:
    from .kmeans import KMeansClustering, perform_kmeans_clustering
    _kmeans_available = True
except ImportError as e:
    _kmeans_available = False
    warnings.warn(f"K-means clustering unavailable: {e}. Install: pip install umap-learn scikit-learn")

# HDBSCAN clustering
try:
    from .hdbscan import HDBSCANClustering, perform_hdbscan_clustering
    _hdbscan_available = True
except ImportError as e:
    _hdbscan_available = False
    warnings.warn(f"HDBSCAN clustering unavailable: {e}. Install: pip install hdbscan")

# Cherry-picked clustering
try:
    from .cherry_picked import CherryPickedClustering, perform_cherry_picked_clustering
    _cherry_picked_available = True
except ImportError as e:
    _cherry_picked_available = False
    warnings.warn(f"Cherry-picked clustering unavailable: {e}. Install: pip install umap-learn scikit-learn")

# Build __all__ list based on available modules
__all__ = []

if _knn_leiden_available:
    __all__.extend([
        'KNNLeidenClustering',
        'load_features_hierarchical',
        'load_npz_features',
        'save_clustering_results',
        'compute_cluster_statistics'
    ])

if _kmeans_available:
    __all__.extend(['KMeansClustering', 'perform_kmeans_clustering'])

if _hdbscan_available:
    __all__.extend(['HDBSCANClustering', 'perform_hdbscan_clustering'])

if _cherry_picked_available:
    __all__.extend(['CherryPickedClustering', 'perform_cherry_picked_clustering'])
