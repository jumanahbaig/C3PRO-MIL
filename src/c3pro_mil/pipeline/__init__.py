"""
Pipeline modules for C3PRO-MIL

Contains all processing stages:
- preprocessing: QuPath wrappers, TRIDENT import, cell segmentation, tile extraction
- features: UNI2 feature extraction
- clustering: Multiple clustering algorithms
- analysis: Statistical analysis and diagnostic prediction
- visualization: Heatmaps and sampling
"""

__all__ = ['preprocessing', 'features', 'clustering', 'analysis', 'visualization']
