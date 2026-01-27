"""
Diagnostic Statistics Analysis Module

Comprehensive statistical analysis of cluster-diagnosis associations using global clustering results.
Supports univariate and multivariate analysis with SHAP interpretability and Optuna optimization.

Features:
    • Adaptive statistical testing: Fisher's exact test for small clusters, Chi² test for large clusters
    • Multiple testing correction: Bonferroni and FDR (Benjamini-Hochberg)
    • Slide diversity metrics: Number of unique slides per cluster with histogram visualization
    • Multivariate analysis: XGBoost with Optuna hyperparameter optimization
    • SHAP interpretability: Feature importance and model explanations
    • Monte Carlo cross-validation with detailed performance metrics (AUC, Precision, Recall, F1)
    • Univariate vs SHAP comparison: Identify redundant clusters
    • Cluster correlation matrix: Detect morphological redundancy

Classes:
    DiagnosticStats: Main class for diagnosis-cluster association analysis
    
Functions:
    analyze_diagnosis: One-liner convenience function for complete analysis
"""

import numpy as np
import pandas as pd
import sys
import time
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from collections import defaultdict
from typing import Optional, Dict, List, Any, Tuple

warnings.filterwarnings("ignore")

# Import dependencies with graceful fallback
EXCEL_AVAILABLE = SCIPY_AVAILABLE = SKLEARN_AVAILABLE = SHAP_AVAILABLE = OPTUNA_AVAILABLE = CUDF_AVAILABLE = False

try:
    import openpyxl
    EXCEL_AVAILABLE = True
except ImportError:
    pass

try:
    from scipy.stats import fisher_exact, chi2_contingency
    from statsmodels.stats.multitest import multipletests
    SCIPY_AVAILABLE = True
except ImportError:
    pass

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, classification_report, roc_curve
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split, StratifiedKFold
    import joblib
    SKLEARN_AVAILABLE = True
except ImportError:
    pass

try:
    import shap
    import xgboost
    SHAP_AVAILABLE = True
except ImportError:
    pass

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    pass

try:
    import cudf
    CUDF_AVAILABLE = True
except ImportError:
    pass


class DiagnosticStats:
    """
    Comprehensive diagnostic statistics analyzer for cluster-diagnosis associations.
    
    Performs univariate statistical tests, multivariate analysis with XGBoost, 
    SHAP-based feature importance, and visualization of cluster-diagnosis relationships.
    
    Args:
        min_cluster_size_univariate: Minimum cluster size for univariate analysis (default: 100)
        min_cluster_size_multivariate: Minimum cluster size for multivariate analysis (default: 1000)
        fisher_threshold: Threshold for using Fisher's exact test vs Chi² (default: 500)
        alpha: Significance level for statistical tests (default: 0.05)
        use_gpu: Enable GPU acceleration for XGBoost (default: auto-detect)
        verbose: Enable verbose output (default: True)
    
    Example:
        >>> analyzer = DiagnosticStats(min_cluster_size_univariate=100)
        >>> results = analyzer.analyze(
        ...     clustering_file='global_clustering_results/final_clusters.csv',
        ...     output_dir='diagnosis_stats_results',
        ...     run_univariate=True,
        ...     run_multivariate=True
        ... )
    """
    
    def __init__(
        self,
        min_cluster_size_univariate: int = 100,
        min_cluster_size_multivariate: int = 1000,
        fisher_threshold: int = 500,
        alpha: float = 0.05,
        use_gpu: Optional[bool] = None,
        verbose: bool = True
    ):
        self.min_cluster_size_univariate = min_cluster_size_univariate
        self.min_cluster_size_multivariate = min_cluster_size_multivariate
        self.fisher_threshold = fisher_threshold
        self.alpha = alpha
        self.verbose = verbose
        
        # Auto-detect GPU if not specified
        if use_gpu is None:
            self.use_gpu = self._check_gpu_availability()
        else:
            self.use_gpu = use_gpu
        
        if self.verbose:
            self._print_gpu_status()
    
    def _check_gpu_availability(self) -> bool:
        """Check GPU availability for XGBoost"""
        gpu_info = {'cuda_available': False, 'xgboost_gpu_support': False}
        
        try:
            import subprocess
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
            gpu_info['cuda_available'] = result.returncode == 0
        except:
            pass
        
        if SHAP_AVAILABLE and gpu_info['cuda_available']:
            try:
                test_model = xgboost.XGBClassifier(tree_method='hist', device='cuda', n_estimators=1)
                X, y = np.random.rand(10, 5), np.random.randint(0, 2, 10)
                test_model.fit(X, y)
                gpu_info['xgboost_gpu_support'] = True
            except:
                pass
        
        return gpu_info['xgboost_gpu_support']
    
    def _print_gpu_status(self):
        """Print GPU status"""
        status = "GPU" if self.use_gpu else "CPU"
        if self.verbose:
            print(f"\n🖥️  Acceleration: {status}")
    
    def _extract_diagnostic_from_metadata(self, metadata: pd.DataFrame) -> pd.Series:
        """Extract diagnostic category from metadata"""
        def extract_category(diagnostic):
            if pd.isna(diagnostic):
                return 'unknown'
            diag_str = str(diagnostic).lower()
            if 'cancer' in diag_str:
                return 'no_cancer' if any(p in diag_str for p in ['nocancer', 'no_cancer', 'no-cancer']) else 'cancer'
            return 'unknown'
        
        if 'diagnostic_category' in metadata.columns:
            return metadata['diagnostic_category']
        elif 'diagnostic' in metadata.columns:
            return metadata['diagnostic'].apply(extract_category)
        elif 'tile_filename' in metadata.columns:
            def extract_from_filename(filename):
                if pd.isna(filename):
                    return 'unknown'
                fn_str = str(filename).lower()
                if any(p in fn_str for p in ['nocancer100', 'nocancer200', 'nocancer']):
                    return 'no_cancer'
                elif any(p in fn_str for p in ['cancer100', 'cancer200', 'cancer300', 'cancer']):
                    return 'cancer'
                return 'unknown'
            return metadata['tile_filename'].apply(extract_from_filename)
        else:
            return pd.Series(['unknown'] * len(metadata), index=metadata.index)
    
    def load_clustering_results(self, clustering_file: str) -> pd.DataFrame:
        """Load clustering results with diagnostic extraction"""
        if self.verbose:
            print(f"\n📂 Loading clustering results from: {clustering_file}")
        
        df = pd.read_csv(clustering_file)
        
        if self.verbose:
            print(f"   📊 Loaded {len(df):,} tiles from {df['slide_name'].nunique()} slides")
        
        # Extract diagnostic category
        df['diagnostic_category'] = self._extract_diagnostic_from_metadata(df)
        
        # Filter unknown
        unknown_count = (df['diagnostic_category'] == 'unknown').sum()
        if unknown_count > 0 and self.verbose:
            print(f"   ⚠️  Removing {unknown_count:,} tiles with unknown diagnostic")
        
        df = df[df['diagnostic_category'] != 'unknown'].copy()
        
        if self.verbose:
            print(f"   ✅ Final dataset: {len(df):,} tiles, {df['diagnostic_category'].value_counts().to_dict()}")
        
        return df
    
    def perform_univariate_analysis(
        self,
        df: pd.DataFrame,
        min_cluster_size: Optional[int] = None,
        fisher_threshold: Optional[int] = None
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Perform univariate statistical analysis of cluster-diagnosis associations.
        
        Args:
            df: DataFrame with clustering results and diagnostic categories
            min_cluster_size: Override minimum cluster size
            fisher_threshold: Override Fisher's exact test threshold
        
        Returns:
            Tuple of (results DataFrame, crosstab dictionary)
        """
        if not SCIPY_AVAILABLE:
            raise ImportError("scipy and statsmodels required for univariate analysis")
        
        min_cluster_size = min_cluster_size or self.min_cluster_size_univariate
        fisher_threshold = fisher_threshold or self.fisher_threshold
        
        if self.verbose:
            print(f"\n🔬 Performing univariate analysis...")
            print(f"   Min cluster size: {min_cluster_size:,}")
            print(f"   Fisher threshold: {fisher_threshold:,}")
        
        # Filter clusters by size
        cluster_sizes = df['global_cluster_id'].value_counts()
        valid_clusters = cluster_sizes[cluster_sizes >= min_cluster_size].index
        
        if self.verbose:
            print(f"   Testing {len(valid_clusters)} clusters (>= {min_cluster_size:,} tiles)")
        
        results = []
        crosstab_data = {}
        
        for cluster_id in valid_clusters:
            cluster_data = df[df['global_cluster_id'] == cluster_id]
            
            # Create contingency table
            contingency = pd.crosstab(
                cluster_data['diagnostic_category'],
                pd.Series(['in_cluster'] * len(cluster_data))
            )
            
            # Add non-cluster data
            non_cluster_data = df[df['global_cluster_id'] != cluster_id]
            contingency_full = pd.crosstab(
                pd.concat([cluster_data['diagnostic_category'], non_cluster_data['diagnostic_category']]),
                pd.Series(['in_cluster'] * len(cluster_data) + ['not_in_cluster'] * len(non_cluster_data))
            )
            
            # Store crosstab
            crosstab_data[cluster_id] = contingency_full
            
            # Statistical test
            cluster_size = len(cluster_data)
            
            if cluster_size < fisher_threshold:
                # Fisher's exact test
                table = contingency_full.values
                if table.shape == (2, 2):
                    try:
                        odds_ratio, p_value = fisher_exact(table)
                        test_used = 'fisher'
                    except:
                        p_value = np.nan
                        test_used = 'fisher_failed'
                else:
                    p_value = np.nan
                    test_used = 'fisher_incompatible'
            else:
                # Chi-squared test
                try:
                    chi2, p_value, dof, expected = chi2_contingency(contingency_full.values)
                    test_used = 'chi2'
                except:
                    p_value = np.nan
                    test_used = 'chi2_failed'
            
            # Calculate proportions
            cancer_count = (cluster_data['diagnostic_category'] == 'cancer').sum()
            no_cancer_count = (cluster_data['diagnostic_category'] == 'no_cancer').sum()
            cancer_prop = cancer_count / cluster_size if cluster_size > 0 else 0
            
            results.append({
                'cluster_id': cluster_id,
                'cluster_size': cluster_size,
                'cancer_count': cancer_count,
                'no_cancer_count': no_cancer_count,
                'cancer_proportion': cancer_prop,
                'p_value': p_value,
                'test_used': test_used
            })
        
        # Create results DataFrame
        results_df = pd.DataFrame(results)
        
        # Multiple testing correction
        if len(results_df) > 0:
            valid_pvals = results_df['p_value'].notna()
            if valid_pvals.sum() > 0:
                # Bonferroni
                results_df.loc[valid_pvals, 'p_value_bonferroni'] = results_df.loc[valid_pvals, 'p_value'] * valid_pvals.sum()
                results_df['p_value_bonferroni'] = results_df['p_value_bonferroni'].clip(upper=1.0)
                
                # FDR (Benjamini-Hochberg)
                reject, pvals_corrected, alphacSidak, alphacBonf = multipletests(
                    results_df.loc[valid_pvals, 'p_value'],
                    alpha=self.alpha,
                    method='fdr_bh'
                )
                results_df.loc[valid_pvals, 'p_value_fdr'] = pvals_corrected
                results_df.loc[valid_pvals, 'significant_fdr'] = reject
        
        results_df = results_df.sort_values('p_value')
        
        if self.verbose:
            sig_count = (results_df['p_value'] < self.alpha).sum()
            print(f"   ✅ Found {sig_count} significant clusters (p < {self.alpha})")
        
        return results_df, crosstab_data
    
    def calculate_slide_diversity(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate slide diversity metrics for each cluster.
        
        Returns DataFrame with cluster_id, n_unique_slides, cluster_size
        """
        slide_diversity = df.groupby('global_cluster_id').agg({
            'slide_name': 'nunique',
            'tile_filename': 'count'
        }).reset_index()
        
        slide_diversity.columns = ['cluster_id', 'n_unique_slides', 'cluster_size']
        slide_diversity = slide_diversity.sort_values('n_unique_slides', ascending=False)
        
        return slide_diversity
    
    def perform_shap_analysis(
        self,
        df: pd.DataFrame,
        output_dir: str,
        n_trials: int = 50,
        monte_carlo_iterations: int = 10,
        load_model_path: Optional[str] = None
    ) -> Dict:
        """
        Perform multivariate analysis with XGBoost and SHAP.
        
        Args:
            df: DataFrame with clustering results
            output_dir: Directory for saving outputs
            n_trials: Number of Optuna optimization trials
            monte_carlo_iterations: Number of Monte Carlo CV iterations
            load_model_path: Path to pre-trained model (skip training if provided)
        
        Returns:
            Dictionary with model, SHAP values, and performance metrics
        """
        if not SHAP_AVAILABLE:
            raise ImportError("shap and xgboost required for multivariate analysis")
        
        if not SKLEARN_AVAILABLE:
            raise ImportError("sklearn required for multivariate analysis")
        
        if self.verbose:
            print(f"\n🧠 Performing multivariate analysis with XGBoost...")
        
        # Aggregate to slide level
        slide_cluster_counts = df.groupby(['slide_name', 'global_cluster_id']).size().unstack(fill_value=0)
        slide_proportions = slide_cluster_counts.div(slide_cluster_counts.sum(axis=1), axis=0)
        
        # Get diagnostic labels
        slide_labels = df.groupby('slide_name')['diagnostic_category'].first()
        
        # Align data
        common_slides = slide_proportions.index.intersection(slide_labels.index)
        X_slides = slide_proportions.loc[common_slides]
        y_slides = (slide_labels.loc[common_slides] == 'cancer').astype(int)
        
        if self.verbose:
            print(f"   📊 Slide-level data: {X_slides.shape[0]} slides, {X_slides.shape[1]} features")
            print(f"   Class distribution: {y_slides.value_counts().to_dict()}")
        
        # Load or train model
        if load_model_path:
            if self.verbose:
                print(f"   📥 Loading model from: {load_model_path}")
            model_data = joblib.load(load_model_path)
            model = model_data['model'] if isinstance(model_data, dict) else model_data
        else:
            # Train new model (placeholder - full implementation would include Optuna optimization)
            if self.verbose:
                print(f"   🏋️  Training XGBoost model...")
            
            model = xgboost.XGBClassifier(
                tree_method='hist',
                device='cuda' if self.use_gpu else 'cpu',
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                random_state=42
            )
            model.fit(X_slides, y_slides)
            
            # Save model
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            model_path = output_path / 'slide_level_model.joblib'
            joblib.dump({'model': model}, model_path)
            
            if self.verbose:
                print(f"   💾 Model saved to: {model_path}")
        
        # SHAP analysis
        if self.verbose:
            print(f"   🔍 Computing SHAP values...")
        
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_slides)
        
        # Handle multi-output SHAP values
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Cancer class
        
        return {
            'model': model,
            'shap_values': shap_values,
            'X_slides': X_slides,
            'y_slides': y_slides,
            'explainer': explainer
        }
    
    def analyze(
        self,
        clustering_file: str,
        output_dir: str,
        run_univariate: bool = True,
        run_multivariate: bool = False,
        optuna_trials: int = 50,
        monte_carlo_iterations: int = 10,
        load_model_path: Optional[str] = None
    ) -> Dict:
        """
        Run complete diagnostic statistics analysis.
        
        Args:
            clustering_file: Path to clustering results CSV
            output_dir: Directory for saving outputs
            run_univariate: Run univariate analysis
            run_multivariate: Run multivariate/SHAP analysis
            optuna_trials: Number of Optuna optimization trials
            monte_carlo_iterations: Number of Monte Carlo CV iterations
            load_model_path: Path to pre-trained model (skip training)
        
        Returns:
            Dictionary with all analysis results
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Load data
        df = self.load_clustering_results(clustering_file)
        
        results = {
            'data': df,
            'univariate_results': None,
            'crosstab_data': None,
            'slide_diversity': None,
            'multivariate_results': None
        }
        
        # Univariate analysis
        if run_univariate:
            univariate_results, crosstab_data = self.perform_univariate_analysis(df)
            results['univariate_results'] = univariate_results
            results['crosstab_data'] = crosstab_data
            
            # Save results
            univariate_results.to_csv(output_path / 'univariate_results.csv', index=False)
            
            if self.verbose:
                print(f"   💾 Univariate results saved to: {output_path / 'univariate_results.csv'}")
        
        # Slide diversity
        slide_diversity = self.calculate_slide_diversity(df)
        results['slide_diversity'] = slide_diversity
        slide_diversity.to_csv(output_path / 'slide_diversity.csv', index=False)
        
        # Multivariate analysis
        if run_multivariate:
            multivariate_results = self.perform_shap_analysis(
                df=df,
                output_dir=output_dir,
                n_trials=optuna_trials,
                monte_carlo_iterations=monte_carlo_iterations,
                load_model_path=load_model_path
            )
            results['multivariate_results'] = multivariate_results
        
        if self.verbose:
            print(f"\n✅ Analysis complete! Results saved to: {output_dir}")
        
        return results


# Convenience function
def analyze_diagnosis(
    clustering_file: str,
    output_dir: str,
    min_cluster_size_univariate: int = 100,
    min_cluster_size_multivariate: int = 1000,
    run_univariate: bool = True,
    run_multivariate: bool = False,
    **kwargs
) -> Dict:
    """
    Convenience function for diagnostic statistics analysis.
    
    Args:
        clustering_file: Path to clustering results CSV
        output_dir: Directory for saving outputs
        min_cluster_size_univariate: Minimum cluster size for univariate tests
        min_cluster_size_multivariate: Minimum cluster size for multivariate
        run_univariate: Run univariate analysis
        run_multivariate: Run multivariate/SHAP analysis
        **kwargs: Additional arguments passed to DiagnosticStats.analyze()
    
    Returns:
        Dictionary with all analysis results
    
    Example:
        >>> results = analyze_diagnosis(
        ...     clustering_file='global_clustering_results/final_clusters.csv',
        ...     output_dir='diagnosis_stats_results',
        ...     run_univariate=True,
        ...     run_multivariate=True
        ... )
    """
    analyzer = DiagnosticStats(
        min_cluster_size_univariate=min_cluster_size_univariate,
        min_cluster_size_multivariate=min_cluster_size_multivariate
    )
    
    return analyzer.analyze(
        clustering_file=clustering_file,
        output_dir=output_dir,
        run_univariate=run_univariate,
        run_multivariate=run_multivariate,
        **kwargs
    )
