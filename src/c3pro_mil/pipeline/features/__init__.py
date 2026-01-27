"""
Feature extraction modules

UNI2 Vision Transformer (1536-dimensional embeddings) for cell tiles
"""

try:
    from .uni2_extractor import UNI2Extractor, PatchDataset, extract_features_simple
    __all__ = ['UNI2Extractor', 'PatchDataset', 'extract_features_simple']
except ImportError:
    # Dependencies not installed (torch, timm, PIL)
    __all__ = []
