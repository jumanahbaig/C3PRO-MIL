"""
C3PRO-MIL: Multiple Instance Learning Pipeline for Pancreatic Cancer Histopathology

A comprehensive pipeline for analyzing whole slide images (WSI) of pancreatic tissue,
from tissue segmentation through cell detection, feature extraction, clustering,
statistical analysis, and spatial heatmap visualization.

Main Components:
- preprocessing: QuPath integration for tissue segmentation and cell detection
- features: UNI2 Vision Transformer feature extraction
- clustering: KNN-Leiden, K-means+UMAP, HDBSCAN clustering
- analysis: Statistical analysis and diagnostic prediction
- visualization: Heatmap generation and representative sampling

Author: Refactored for modularity while preserving original logic
Date: 2026-01-27
"""

# Import version information
from .__version__ import (
    __version__,
    __author__,
    __email__,
    __license__,
    get_version,
    get_full_version
)

# Package-level imports for convenience
from c3pro_mil import pipeline, utils

__all__ = [
    'pipeline',
    'utils',
    '__version__',
    '__author__',
    '__email__',
    '__license__',
    'get_version',
    'get_full_version'
]
