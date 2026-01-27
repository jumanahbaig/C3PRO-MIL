"""
Analysis modules

Statistical analysis and diagnostic prediction:
- diagnostic_stats: Fisher's exact, Chi-square, XGBoost + SHAP
- spatial_scoring: Tile-level SHAP score generation
- survival_analysis: Kaplan-Meier and survival associations
- cluster_diagnostics: Cluster-diagnosis enrichment analysis
"""

# Try to import analysis modules with graceful fallback
try:
    from .diagnostic_stats import DiagnosticStats, analyze_diagnosis
    __all__ = ['DiagnosticStats', 'analyze_diagnosis']
except ImportError as e:
    import warnings
    warnings.warn(f"Could not import diagnostic_stats: {e}")
    __all__ = []

try:
    from .spatial_scoring import SpatialScoring, generate_spatial_scores
    __all__ += ['SpatialScoring', 'generate_spatial_scores']
except ImportError as e:
    import warnings
    warnings.warn(f"Could not import spatial_scoring: {e}")

try:
    from .survival import SurvivalAnalysis, analyze_survival
    __all__ += ['SurvivalAnalysis', 'analyze_survival']
except ImportError as e:
    import warnings
    warnings.warn(f"Could not import survival: {e}")
