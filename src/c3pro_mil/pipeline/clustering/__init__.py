"""
Clustering modules

Multiple clustering algorithms:
- knn_leiden: Two-phase KNN + Leiden (graph-based)
- kmeans_umap: K-means + UMAP dimensionality reduction
- hdbscan_cluster: Hierarchical density-based clustering
- cherry_picked: Analysis on curated slide subset
"""

try:
    from .knn_leiden import KNNLeidenClustering
    from .leiden_utils import (
        load_features_hierarchical,
        load_npz_features,
        save_clustering_results,
        compute_cluster_statistics
    )
    __all__ = [
        'KNNLeidenClustering',
        'load_features_hierarchical',
        'load_npz_features',
        'save_clustering_results',
        'compute_cluster_statistics'
    ]
except ImportError:
    # Dependencies not available (scanpy, igraph, leidenalg)
    __all__ = []
