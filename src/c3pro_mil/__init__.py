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

__version__ = "1.0.0"
__author__ = "C3PRO-MIL Team"

# Package-level imports for convenience
from c3pro_mil import pipeline, utils

__all__ = ['pipeline', 'utils', '__version__']
