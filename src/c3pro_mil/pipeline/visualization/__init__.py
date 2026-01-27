"""
Visualization modules

Heatmap generation and representative sampling:
- heatmaps: Spatial diagnostic heatmaps with Gaussian smoothing
- sampling: Diversified and SHAP-based tile sampling
"""

# Try to import visualization modules with graceful fallback
try:
    from .heatmap import HeatmapGenerator, create_heatmap
    __all__ = ['HeatmapGenerator', 'create_heatmap']
except ImportError as e:
    import warnings
    warnings.warn(f"Could not import heatmap: {e}")
    __all__ = []

try:
    from .sampling import ClusterSampler, sample_clusters
    __all__ += ['ClusterSampler', 'sample_clusters']
except ImportError as e:
    import warnings
    warnings.warn(f"Could not import sampling: {e}")

try:
    from .shap_clusters import ShapClusterExtractor, extract_shap_clusters
    __all__ += ['ShapClusterExtractor', 'extract_shap_clusters']
except ImportError as e:
    import warnings
    warnings.warn(f"Could not import shap_clusters: {e}")
