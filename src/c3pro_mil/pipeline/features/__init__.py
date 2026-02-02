"""
Feature extraction modules

UNI Vision Transformer (1024-dimensional embeddings) for cell tiles
"""

try:
    from .uni_extractor import UNIExtractor, PatchDataset, extract_features_simple
    __all__ = ['UNIExtractor', 'PatchDataset', 'extract_features_simple']
except ImportError:
    # Dependencies not installed (torch, timm, PIL)
    __all__ = []
