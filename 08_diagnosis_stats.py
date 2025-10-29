#!/usr/bin/env python3
"""
Diagnosis Statistics Analysis

Performs comprehensive statistical analysis of cluster-diagnosis associations using global clustering results.
Includes univariate and multivariate analysis with SHAP interpretability and Optuna optimization.

Features:
    • Adaptive statistical testing: Fisher's exact test for small clusters, Chi² test for large clusters
    • Multiple testing correction: Bonferroni and FDR (Benjamini-Hochberg)
    • Slide diversity metrics: Number of unique slides per cluster with histogram visualization
    • Multivariate analysis: XGBoost with Optuna hyperparameter optimization
    • SHAP interpretability: Feature importance and model explanations
    • Monte Carlo cross-validation with detailed performance metrics (AUC, Precision, Recall, F1)
    • Univariate vs SHAP comparison: Identify redundant clusters
    • Cluster correlation matrix: Detect morphological redundancy

Usage:
    # Full analysis (train new model with 100 Monte Carlo iterations)
    python 08_diagnosis_stats.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --output-dir diagnosis_stats_results \
        --univariate --multivariate \
        --min-cluster-size-univariate 100 \
        --min-cluster-size-multivariate 1000 \
        --fisher-threshold 500 \
        --optuna-trials 150 \
        --monte-carlo-iterations 100
    
    # Use existing model (skip optimization)
    python 08_diagnosis_stats.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --output-dir diagnosis_stats_results \
        --univariate --multivariate \
        --load-model previous_results/slide_level_model.joblib
    
    # Univariate analysis only
    python 08_diagnosis_stats.py \
        --clustering-results global_clustering_results/final_clusters.csv \
        --output-dir diagnosis_stats_results \
        --univariate \
        --fisher-threshold 500
"""

import numpy as np
import pandas as pd
import sys
import time
import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from collections import defaultdict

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
    print("Error: scipy and statsmodels required")
    sys.exit(1)

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, classification_report, roc_curve
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split, StratifiedKFold
    import joblib
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import shap
    import xgboost
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

try:
    import cudf
    CUDF_AVAILABLE = True
except ImportError:
    pass

# ============================================================================
# GPU UTILITIES
# ============================================================================

def check_gpu_availability():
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
    
    return gpu_info

def print_gpu_status():
    """Print GPU status"""
    gpu_info = check_gpu_availability()
    status = "GPU" if gpu_info['xgboost_gpu_support'] else "CPU"
    print(f"\nAcceleration: {status}")
    return gpu_info

# ============================================================================
# DATA LOADING
# ============================================================================

def extract_diagnostic_from_metadata(metadata):
    """Extract diagnostic category from metadata"""
    def extract_category(diagnostic):
        if pd.isna(diagnostic):
            return 'unknown'
        diag_str = str(diagnostic).lower()
        if 'cancer' in diag_str:
            return 'no_cancer' if any(p in diag_str for p in ['nocancer', 'no_cancer', 'no-cancer']) else 'cancer'
        return 'unknown'
    
    col = 'diagnostic' if 'diagnostic' in metadata.columns else 'diagnostic_category'
    if col in metadata.columns:
        return metadata[col].apply(extract_category)
    return pd.Series(['unknown'] * len(metadata), index=metadata.index)

def load_clustering_results(clustering_file):
    """Load clustering results"""
    print(f"\nLoading: {clustering_file}")
    df = pd.read_csv(clustering_file)
    
    # Handle cluster ID column
    if 'global_cluster_id' not in df.columns:
        if 'projected_global_cluster_id' in df.columns:
            df['global_cluster_id'] = df['projected_global_cluster_id']
        else:
            print(f"Error: No cluster ID column found")
            sys.exit(1)
    
    # Extract diagnostics
    df['diagnostic_category'] = extract_diagnostic_from_metadata(df)
    df = df[df['diagnostic_category'] != 'unknown'].copy()
    
    print(f"Loaded: {len(df):,} tiles, {df['global_cluster_id'].nunique()} clusters")
    for diag, count in df['diagnostic_category'].value_counts().items():
        print(f"  {diag}: {count:,} ({count/len(df)*100:.1f}%)")
    
    return df

# ============================================================================
# UNIVARIATE ANALYSIS
# ============================================================================

def perform_univariate_analysis(df, alpha=0.05, min_cluster_size=100, fisher_threshold=500):
    """
    Perform univariate statistical test for each cluster.
    Uses Fisher's exact test for small clusters (<fisher_threshold) and Chi² test for large clusters.
    
    Args:
        df: DataFrame with clustering results
        alpha: Significance level
        min_cluster_size: Minimum cluster size to test
        fisher_threshold: Switch to Chi² test above this cluster size (default: 500)
    """
    print(f"\nUnivariate analysis (min cluster size: {min_cluster_size})")
    print(f"Test strategy: Fisher's exact (<{fisher_threshold} tiles), Chi² (≥{fisher_threshold} tiles)")
    
    # Filter clusters by size
    cluster_sizes = df['global_cluster_id'].value_counts()
    valid_clusters = cluster_sizes[cluster_sizes >= min_cluster_size].index.tolist()
    print(f"Testing {len(valid_clusters)} clusters (≥{min_cluster_size} tiles)")
    
    test_results = []
    n_fisher = 0
    n_chi2 = 0
    
    for cluster_id in valid_clusters:
        cluster_mask = df['global_cluster_id'] == cluster_id
        
        # 2x2 contingency table
        cluster_cancer = sum((cluster_mask) & (df['diagnostic_category'] == 'cancer'))
        cluster_no_cancer = sum((cluster_mask) & (df['diagnostic_category'] == 'no_cancer'))
        other_cancer = sum((~cluster_mask) & (df['diagnostic_category'] == 'cancer'))
        other_no_cancer = sum((~cluster_mask) & (df['diagnostic_category'] == 'no_cancer'))
        
        contingency_table = [[cluster_cancer, cluster_no_cancer],
                            [other_cancer, other_no_cancer]]
        
        cluster_total = cluster_cancer + cluster_no_cancer
        
        if cluster_total > 0 and other_cancer + other_no_cancer > 0:
            try:
                # Choose test based on cluster size
                if cluster_total < fisher_threshold:
                    # Fisher's exact test for small clusters
                    odds_ratio, p_value = fisher_exact(contingency_table)
                    test_used = 'fisher'
                    n_fisher += 1
                else:
                    # Chi² test for large clusters (more stable)
                    chi2_stat, p_value, dof, expected = chi2_contingency(contingency_table)
                    # Calculate odds ratio manually
                    odds_ratio = (cluster_cancer * other_no_cancer) / (cluster_no_cancer * other_cancer) if cluster_no_cancer > 0 and other_cancer > 0 else np.inf
                    test_used = 'chi2'
                    n_chi2 += 1
                
                cluster_cancer_prop = cluster_cancer / cluster_total
                overall_cancer_prop = (cluster_cancer + other_cancer) / len(df)
                
                # Calculate 95% CI for odds ratio using Woolf method
                # Contingency table: a=cluster_cancer, b=cluster_no_cancer, c=other_cancer, d=other_no_cancer
                a, b, c, d = cluster_cancer, cluster_no_cancer, other_cancer, other_no_cancer
                
                # Handle edge cases (add continuity correction of 0.5 if any cell is 0)
                if a == 0 or b == 0 or c == 0 or d == 0:
                    a_adj, b_adj, c_adj, d_adj = a + 0.5, b + 0.5, c + 0.5, d + 0.5
                    odds_ratio_ci = (a_adj * d_adj) / (b_adj * c_adj)
                    log_or = np.log(odds_ratio_ci)
                    se_log_or = np.sqrt(1/a_adj + 1/b_adj + 1/c_adj + 1/d_adj)
                else:
                    log_or = np.log(odds_ratio)
                    se_log_or = np.sqrt(1/a + 1/b + 1/c + 1/d)
                
                ci_lower = np.exp(log_or - 1.96 * se_log_or)
                ci_upper = np.exp(log_or + 1.96 * se_log_or)
                
                test_results.append({
                    'global_cluster_id': cluster_id,
                    'cluster_total': cluster_total,
                    'cluster_cancer': cluster_cancer,
                    'cluster_no_cancer': cluster_no_cancer,
                    'cluster_cancer_prop': cluster_cancer_prop,
                    'odds_ratio': odds_ratio,
                    'ci_lower': ci_lower,
                    'ci_upper': ci_upper,
                    'p_value': p_value,
                    'test_used': test_used,
                    'enriched_in': 'cancer' if cluster_cancer_prop > overall_cancer_prop else 'no_cancer'
                })
            except Exception as e:
                print(f"  Warning: Failed to test cluster {cluster_id}: {e}")
                pass
    
    if not test_results:
        return None
    
    test_df = pd.DataFrame(test_results)
    
    # Multiple testing correction
    _, p_corrected, _, _ = multipletests(test_df['p_value'], alpha=alpha, method='bonferroni')
    test_df['p_bonferroni'] = p_corrected
    _, p_fdr, _, _ = multipletests(test_df['p_value'], alpha=alpha, method='fdr_bh')
    test_df['p_fdr'] = p_fdr
    
    n_sig = (test_df['p_value'] < alpha).sum()
    n_sig_fdr = (test_df['p_fdr'] < alpha).sum()
    
    print(f"Tests performed: {n_fisher} Fisher's exact, {n_chi2} Chi²")
    print(f"Significant: {n_sig} raw, {n_sig_fdr} FDR-corrected")
    
    return test_df

# ============================================================================
# MULTIVARIATE ANALYSIS
# ============================================================================
# NOTE: Simple logistic regression has been replaced by XGBoost with SHAP analysis
# The function below is kept for reference but is no longer used in the pipeline

# def perform_multivariate_analysis(df, min_cluster_size=1000, alpha=0.05):
#     """Perform multivariate logistic regression (DEPRECATED - use XGBoost instead)"""
#     if not SKLEARN_AVAILABLE:
#         return None
#     
#     print(f"\nMultivariate analysis (min cluster size: {min_cluster_size})")
#     
#     cluster_sizes = df['global_cluster_id'].value_counts()
#     large_clusters = cluster_sizes[cluster_sizes > min_cluster_size].index.tolist()
#     
#     if len(large_clusters) < 2:
#         print("Not enough large clusters")
#         return None
#     
#     print(f"Using {len(large_clusters)} clusters")
#     
#     # Create binary features
#     df_mv = df.copy()
#     for cluster_id in large_clusters:
#         df_mv[f'cluster_{cluster_id}'] = (df_mv['global_cluster_id'] == cluster_id).astype(int)
#     
#     y = (df_mv['diagnostic_category'] == 'cancer').astype(int)
#     feature_cols = [f'cluster_{cid}' for cid in large_clusters]
#     X = df_mv[feature_cols].values
#     
#     # Fit logistic regression
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)
#     lr = LogisticRegression(random_state=42, max_iter=1000)
#     lr.fit(X_scaled, y)
#     
#     auc_score = roc_auc_score(y, lr.predict_proba(X_scaled)[:, 1])
#     
#     coefficients = pd.DataFrame({
#         'cluster_id': large_clusters,
#         'coefficient': lr.coef_[0],
#         'abs_coefficient': np.abs(lr.coef_[0])
#     }).sort_values('abs_coefficient', ascending=False)
#     
#     print(f"AUC: {auc_score:.3f}")
#     
#     return {
#         'logistic_regression': {
#             'coefficients': coefficients,
#             'auc_score': auc_score,
#             'model': lr,
#             'scaler': scaler
#         },
#         'large_clusters': large_clusters
#     }

# ============================================================================
# SHAP ANALYSIS WITH OPTUNA OPTIMIZATION
# ============================================================================

def optuna_objective_for_split(trial, X_train, y_train, X_test, y_test, use_gpu=False):
    """Optuna objective function for hyperparameter optimization"""
    param = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'random_state': 42,
        'tree_method': 'hist',
        'use_label_encoder': False,
        'device': 'cuda' if use_gpu else 'cpu',
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000, step=100),
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0, step=0.1),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0, step=0.1),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log=True)
    }
    
    try:
        model = xgboost.XGBClassifier(**param)
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_test_numpy = y_test.to_numpy() if hasattr(y_test, 'to_numpy') else (y_test.values if hasattr(y_test, 'values') else y_test)
        return roc_auc_score(y_test_numpy, y_pred_proba)
    except:
        return 0.0

def monte_carlo_cv_with_optuna(X_slides, y_slides, output_dir, training_ratios=[1.0, 0.75, 0.5], 
                               n_iterations=10, n_trials_per_ratio=20):
    """Monte Carlo Cross-Validation with Optuna optimization
    
    Standard practice from literature: 100 iterations for robust validation
    Saves all trials for robust plateau analysis
    """
    if not OPTUNA_AVAILABLE:
        return None
    
    print(f"\nMonte Carlo CV with Optuna")
    print(f"Ratios: {[f'{r*100:.0f}%' for r in training_ratios]}, Iterations: {n_iterations}, Trials: {n_trials_per_ratio}")
    print(f"Total iterations: {len(training_ratios) * n_iterations}, Total models: {len(training_ratios) * n_iterations * n_trials_per_ratio}")
    
    gpu_info = check_gpu_availability()
    use_gpu = gpu_info['xgboost_gpu_support']
    
    y_numpy = y_slides.to_numpy() if hasattr(y_slides, 'to_numpy') else (y_slides.values if hasattr(y_slides, 'values') else y_slides)
    
    all_results = {}
    best_model_global = None
    best_auc_global = 0.0
    colors = ['#DC143C', '#4169E1', '#2E8B57']
    
    # Store ALL trials for plateau analysis
    all_trials_data = []
    
    plt.figure(figsize=(12, 10))
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', alpha=0.7, label='Random (AUC = 0.500)')
    
    for ratio, color in zip(training_ratios, colors):
        label = f'{ratio*100:.0f}% training'
        print(f"  {label}...")
        
        ratio_aucs = []
        ratio_precisions = []
        ratio_recalls = []
        ratio_f1s = []
        ratio_best_params = []
        all_tprs = []
        base_fpr = np.linspace(0, 1, 101)
        
        for iteration in range(n_iterations):
            try:
                # Stratified split
                n_train_samples = int(len(X_slides) * ratio)
                
                if ratio < 1.0:
                    train_indices = np.arange(len(X_slides))
                    train_subset, _ = train_test_split(train_indices, test_size=1-ratio, stratify=y_numpy, random_state=42 + iteration)
                    X_train_subset = X_slides.iloc[train_subset]
                    y_train_subset = y_slides.iloc[train_subset]
                else:
                    X_train_subset = X_slides
                    y_train_subset = y_slides
                
                y_subset_numpy = y_train_subset.to_numpy() if hasattr(y_train_subset, 'to_numpy') else (y_train_subset.values if hasattr(y_train_subset, 'values') else y_train_subset)
                
                train_idx, test_idx = train_test_split(np.arange(len(X_train_subset)), test_size=0.2, stratify=y_subset_numpy, random_state=42 + iteration)
                
                X_train_iter = X_train_subset.iloc[train_idx]
                X_test_iter = X_train_subset.iloc[test_idx]
                y_train_iter = y_train_subset.iloc[train_idx]
                y_test_iter = y_train_subset.iloc[test_idx]
                
                # Optuna optimization
                study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42 + iteration))
                study.optimize(lambda trial: optuna_objective_for_split(trial, X_train_iter, y_train_iter, X_test_iter, y_test_iter, use_gpu), 
                             n_trials=n_trials_per_ratio, show_progress_bar=False)
                
                # Save all trials for plateau analysis
                for trial in study.trials:
                    trial_data = {
                        'training_ratio': ratio,
                        'iteration': iteration,
                        'trial_number': trial.number,
                        'auc': trial.value if trial.value is not None else 0.0,
                        'state': trial.state.name,
                        **trial.params
                    }
                    all_trials_data.append(trial_data)
                
                # Train best model
                best_params = study.best_params
                best_params.update({'objective': 'binary:logistic', 'eval_metric': 'logloss', 'random_state': 42,
                                  'tree_method': 'hist', 'use_label_encoder': False, 'device': 'cuda' if use_gpu else 'cpu'})
                
                final_model = xgboost.XGBClassifier(**best_params)
                final_model.fit(X_train_iter, y_train_iter)
                
                y_pred_proba = final_model.predict_proba(X_test_iter)[:, 1]
                y_test_numpy = y_test_iter.to_numpy() if hasattr(y_test_iter, 'to_numpy') else (y_test_iter.values if hasattr(y_test_iter, 'values') else y_test_iter)
                
                # Calculate AUC
                iteration_auc = roc_auc_score(y_test_numpy, y_pred_proba)
                
                # Calculate additional metrics (sklearn already imported at top)
                y_pred = (y_pred_proba > 0.5).astype(int)
                
                if SKLEARN_AVAILABLE:
                    from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
                    iteration_metrics = {
                        'auc': iteration_auc,
                        'precision': precision_score(y_test_numpy, y_pred, zero_division=0),
                        'recall': recall_score(y_test_numpy, y_pred, zero_division=0),
                        'f1': f1_score(y_test_numpy, y_pred, zero_division=0),
                        'confusion_matrix': confusion_matrix(y_test_numpy, y_pred).tolist()
                    }
                else:
                    iteration_metrics = {
                        'auc': iteration_auc,
                        'precision': 0.0,
                        'recall': 0.0,
                        'f1': 0.0,
                        'confusion_matrix': [[0, 0], [0, 0]]
                    }
                
                ratio_aucs.append(iteration_auc)
                ratio_precisions.append(iteration_metrics['precision'])
                ratio_recalls.append(iteration_metrics['recall'])
                ratio_f1s.append(iteration_metrics['f1'])
                ratio_best_params.append(study.best_params)
                
                # Save best model
                if iteration_auc > best_auc_global:
                    best_auc_global = iteration_auc
                    best_model_global = {
                        'model': final_model,
                        'auc_score': iteration_auc,
                        'best_params': study.best_params,
                        'training_ratio': ratio,
                        'iteration': iteration,
                        'X_train': X_train_iter,
                        'X_test': X_test_iter,
                        'y_train': y_train_iter,
                        'y_test': y_test_iter
                    }
                
                # ROC curve
                fpr, tpr, _ = roc_curve(y_test_numpy, y_pred_proba)
                tpr_interp = np.interp(base_fpr, fpr, tpr)
                tpr_interp[0] = 0.0
                all_tprs.append(tpr_interp)
                
            except Exception as e:
                continue
        
        if ratio_aucs:
            mean_auc = np.mean(ratio_aucs)
            std_auc = np.std(ratio_aucs)
            mean_precision = np.mean(ratio_precisions)
            std_precision = np.std(ratio_precisions)
            mean_recall = np.mean(ratio_recalls)
            std_recall = np.std(ratio_recalls)
            mean_f1 = np.mean(ratio_f1s)
            std_f1 = np.std(ratio_f1s)
            
            # Analyze parameter frequency
            param_frequency = analyze_param_frequency(ratio_best_params)
            
            all_results[label] = {
                'mean_auc': mean_auc,
                'std_auc': std_auc,
                'mean_precision': mean_precision,
                'std_precision': std_precision,
                'mean_recall': mean_recall,
                'std_recall': std_recall,
                'mean_f1': mean_f1,
                'std_f1': std_f1,
                'auc_scores': ratio_aucs,
                'precision_scores': ratio_precisions,
                'recall_scores': ratio_recalls,
                'f1_scores': ratio_f1s,
                'best_params_frequency': param_frequency
            }
            
            # Plot ROC
            mean_tpr = np.mean(all_tprs, axis=0)
            std_tpr = np.std(all_tprs, axis=0)
            
            plt.plot(base_fpr, mean_tpr, color=color, linewidth=2, label=f'{label} (AUC = {mean_auc:.3f} ± {std_auc:.3f})')
            plt.fill_between(base_fpr, np.maximum(mean_tpr - std_tpr, 0), np.minimum(mean_tpr + std_tpr, 1), color=color, alpha=0.2)
            
            print(f"    AUC = {mean_auc:.3f} ± {std_auc:.3f}")
            print(f"    Precision = {mean_precision:.3f} ± {std_precision:.3f}")
            print(f"    Recall = {mean_recall:.3f} ± {std_recall:.3f}")
            print(f"    F1-Score = {mean_f1:.3f} ± {std_f1:.3f}")
    
    # Save ROC plot
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Monte Carlo CV with Optuna Optimization', fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path / 'monte_carlo_cv_roc.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Create performance summary table
    summary_table_data = []
    for label, results in all_results.items():
        summary_table_data.append({
            'Training Ratio': label,
            'AUC': f"{results['mean_auc']:.3f} ± {results['std_auc']:.3f}",
            'Precision': f"{results['mean_precision']:.3f} ± {results['std_precision']:.3f}",
            'Recall': f"{results['mean_recall']:.3f} ± {results['std_recall']:.3f}",
            'F1-Score': f"{results['mean_f1']:.3f} ± {results['std_f1']:.3f}"
        })
    
    summary_table_df = pd.DataFrame(summary_table_data)
    summary_table_df.to_csv(output_path / 'performance_summary_table.csv', index=False)
    
    # Create visual performance summary table
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=summary_table_df.values, 
                    colLabels=summary_table_df.columns,
                    cellLoc='center', loc='center',
                    colColours=['#3498db']*len(summary_table_df.columns))
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)
    
    # Style header
    for i in range(len(summary_table_df.columns)):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(summary_table_df) + 1):
        for j in range(len(summary_table_df.columns)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
            else:
                table[(i, j)].set_facecolor('white')
    
    plt.title('Performance Summary: Monte Carlo Cross-Validation', fontsize=14, pad=20, weight='bold')
    plt.tight_layout()
    plt.savefig(output_path / 'performance_summary_table.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nPerformance summary table saved")
    
    # Save results
    with open(output_path / 'monte_carlo_cv_results.json', 'w') as f:
        json_results = {
            'all_results': all_results,
            'best_model_info': {
                'auc_score': best_model_global['auc_score'],
                'best_params': best_model_global['best_params'],
                'training_ratio': best_model_global['training_ratio'],
                'iteration': best_model_global['iteration']
            },
            'parameters': {
                'training_ratios': training_ratios,
                'n_iterations': n_iterations,
                'n_trials_per_ratio': n_trials_per_ratio,
                'use_gpu': use_gpu
            }
        }
        json.dump(json_results, f, indent=2)
    
    # Save all trials for plateau analysis
    trials_df = pd.DataFrame(all_trials_data)
    trials_df.to_csv(output_path / 'all_optuna_trials.csv', index=False)
    print(f"\nSaved {len(trials_df)} trials to all_optuna_trials.csv for plateau analysis")
    
    return {
        'all_results': all_results, 
        'best_model': best_model_global, 
        'parameters': json_results['parameters'],
        'all_trials': trials_df
    }

def create_plateau_analysis_visualizations(trials_df, output_dir, top_percentile=90):
    """Occam's Razor approach for robust hyperparameter selection
    
    When the classification problem is "saturated" (many hyperparameters achieve 
    excellent performance), we select the SIMPLEST model among the elite performers.
    This follows Occam's Razor: the simplest model that is "good enough" will 
    generalize best.
    
    Args:
        trials_df: DataFrame with all Optuna trials
        output_dir: Output directory for plots
        top_percentile: Only consider trials in this percentile (default: 90th = top 10%)
    
    Returns:
        Dict with plateau analysis results and recommendations
    """
    print(f"\n{'='*80}")
    print("OCCAM'S RAZOR: Selecting the Simplest High-Performing Model")
    print(f"{'='*80}")
    print(f"Total trials: {len(trials_df)}")
    
    output_path = Path(output_dir) / 'plateau_analysis'
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Filter to successful trials only
    successful_trials = trials_df[trials_df['state'] == 'COMPLETE'].copy()
    print(f"Successful trials: {len(successful_trials)}")
    
    # Define AUC threshold (top 10% by default)
    auc_threshold = np.percentile(successful_trials['auc'], top_percentile)
    elite_trials = successful_trials[successful_trials['auc'] >= auc_threshold].copy()
    print(f"\nTop {100-top_percentile}% threshold: AUC >= {auc_threshold:.4f}")
    print(f"Elite trials: {len(elite_trials)} ({len(elite_trials)/len(successful_trials)*100:.1f}%)")
    print(f"AUC range in elite: [{elite_trials['auc'].min():.4f}, {elite_trials['auc'].max():.4f}]")
    
    # ========================================================================
    # OCCAM'S RAZOR SELECTION: Find the SIMPLEST model among elite performers
    # ========================================================================
    
    print(f"\nApplying Occam's Razor...")
    print(f"Strategy: Find simplest model that achieves 'good enough' performance")
    print(f"         'Good enough' = median AUC of elite trials (avoids overfitting)")
    
    # Define "good enough" as median of elite trials (robust target)
    good_enough_auc = elite_trials['auc'].median()
    print(f"         Target AUC (median of elite): {good_enough_auc:.5f}")
    
    # Filter to models that meet the "good enough" threshold
    good_enough_trials = elite_trials[elite_trials['auc'] >= good_enough_auc].copy()
    print(f"         {len(good_enough_trials)} trials meet this threshold")
    
    # Among "good enough" models, find the SIMPLEST
    # Sort ONLY by complexity (ignore AUC - we already filtered for performance)
    simplest_elite = good_enough_trials.sort_values(
        by=['max_depth', 'n_estimators'],
        ascending=[True, True]  # Simplest first, no AUC tiebreaker
    ).iloc[0]
    
    print(f"         Selected model AUC: {simplest_elite['auc']:.5f} (not necessarily maximum)")
    
    # Extract recommended parameters from the simplest elite model
    param_names = ['n_estimators', 'learning_rate', 'max_depth', 'subsample', 
                   'colsample_bytree', 'reg_alpha', 'reg_lambda', 'gamma']
    
    recommended_params = {param: simplest_elite[param] for param in param_names}
    
    # Round integers
    for param in ['n_estimators', 'max_depth']:
        recommended_params[param] = int(recommended_params[param])
    
    print(f"\n{'='*80}")
    print(f"SELECTED MODEL: Simplest among 'good enough' performers")
    print(f"{'='*80}")
    print(f"  Elite threshold: AUC >= {auc_threshold:.4f}")
    print(f"  'Good enough' target: AUC >= {good_enough_auc:.5f} (median of elite)")
    print(f"  Selected model AUC: {simplest_elite['auc']:.5f}")
    print(f"  Training ratio: {simplest_elite['training_ratio']}")
    print(f"  Iteration: {simplest_elite['iteration']}")
    print(f"\n  Hyperparameters:")
    for param in param_names:
        val = recommended_params[param]
        if param in ['n_estimators', 'max_depth']:
            print(f"    {param:20s} = {val}")
        else:
            print(f"    {param:20s} = {val:.6g}")
    
    # 1. Visualization: Show distribution of elite models and the selected one
    print(f"\nGenerating visualizations...")
    
    fig, axes = plt.subplots(4, 2, figsize=(16, 20))
    axes = axes.flatten()
    
    for idx, param in enumerate(param_names):
        ax = axes[idx]
        
        # Plot all trials (gray)
        ax.scatter(successful_trials[param], successful_trials['auc'], 
                  alpha=0.2, s=15, c='lightgray', label='All trials', zorder=1)
        
        # Plot elite trials (blue)
        ax.scatter(elite_trials[param], elite_trials['auc'],
                  c='steelblue', s=40, alpha=0.6, edgecolors='white', 
                  linewidth=0.5, label=f'Elite (top {100-top_percentile}%)', zorder=2)
        
        # Highlight the SELECTED model (red star)
        ax.scatter(simplest_elite[param], simplest_elite['auc'],
                  c='red', s=400, marker='*', edgecolors='black',
                  linewidth=2, label=f'Selected (AUC={simplest_elite["auc"]:.3f})', zorder=3)
        
        # Add vertical line at selected value
        ax.axvline(simplest_elite[param], color='red', linestyle='--', 
                  alpha=0.7, linewidth=2)
        
        # Statistics
        elite_min = elite_trials[param].min()
        elite_max = elite_trials[param].max()
        elite_median = elite_trials[param].median()
        
        # Add statistics text
        stats_text = f"Elite range: [{elite_min:.4g}, {elite_max:.4g}]\n"
        stats_text += f"Elite median: {elite_median:.4g}\n"
        stats_text += f"Selected: {simplest_elite[param]:.4g}"
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               verticalalignment='top', fontsize=8,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Formatting
        ax.set_xlabel(param, fontsize=12, fontweight='bold')
        ax.set_ylabel('AUC', fontsize=12)
        ax.set_title(f"Occam's Razor: {param}", fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc='lower right')
        
        # Log scale for specific parameters
        if param in ['learning_rate', 'reg_alpha', 'reg_lambda', 'gamma']:
            ax.set_xscale('log')
    
    plt.tight_layout()
    plt.savefig(output_path / 'occams_razor_selection.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Visualization saved")
    
    # 2. Model complexity analysis
    print(f"\nAnalyzing model complexity distribution...")
    
    # Create complexity vs AUC scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # max_depth vs AUC
    ax1.scatter(successful_trials['max_depth'], successful_trials['auc'], 
               alpha=0.2, s=15, c='lightgray', label='All trials')
    ax1.scatter(elite_trials['max_depth'], elite_trials['auc'],
               c='steelblue', s=40, alpha=0.6, edgecolors='white', linewidth=0.5,
               label=f'Elite (top {100-top_percentile}%)')
    ax1.scatter(simplest_elite['max_depth'], simplest_elite['auc'],
               c='red', s=400, marker='*', edgecolors='black', linewidth=2,
               label='Selected (simplest)')
    ax1.set_xlabel('max_depth (Model Complexity)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('AUC', fontsize=12)
    ax1.set_title('Complexity vs Performance', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)
    
    # n_estimators vs AUC
    ax2.scatter(successful_trials['n_estimators'], successful_trials['auc'], 
               alpha=0.2, s=15, c='lightgray', label='All trials')
    ax2.scatter(elite_trials['n_estimators'], elite_trials['auc'],
               c='steelblue', s=40, alpha=0.6, edgecolors='white', linewidth=0.5,
               label=f'Elite (top {100-top_percentile}%)')
    ax2.scatter(simplest_elite['n_estimators'], simplest_elite['auc'],
               c='red', s=400, marker='*', edgecolors='black', linewidth=2,
               label='Selected (simplest)')
    ax2.set_xlabel('n_estimators (Number of Trees)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('AUC', fontsize=12)
    ax2.set_title('Number of Trees vs Performance', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path / 'complexity_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Complexity analysis saved")
    
    # 3. Final summary
    print(f"\n{'='*80}")
    print("RATIONALE: Occam's Razor Selection")
    print(f"{'='*80}")
    print(f"When {len(elite_trials)} models ({len(elite_trials)/len(successful_trials)*100:.1f}%) achieve AUC >= {auc_threshold:.3f},")
    print(f"the problem is 'saturated' - most hyperparameters work well.")
    print(f"\nStep 1: Define 'good enough' performance")
    print(f"  • Target: Median AUC of elite = {good_enough_auc:.5f}")
    print(f"  • Rationale: Avoids chasing perfect scores (likely overfit)")
    print(f"\nStep 2: Find SIMPLEST model that meets target")
    print(f"  • Lowest max_depth = {recommended_params['max_depth']} (simplest trees)")
    print(f"  • Lowest n_estimators = {recommended_params['n_estimators']} (fewest trees)")
    print(f"  • Achieved AUC = {simplest_elite['auc']:.5f}")
    print(f"\nThis approach:")
    print(f"  ✓ Avoids overfitting (targets median, not maximum)")
    print(f"  ✓ Prioritizes simplicity over marginal gains")
    print(f"  ✓ Faster training and inference")
    print(f"  ✓ More interpretable (fewer, shallower trees)")
    print(f"  ✓ Better generalization to new data")
    print(f"{'='*80}\n")
    
    # Save recommendations
    recommendations_df = pd.DataFrame([
        {
            'parameter': param,
            'selected_value': recommended_params[param],
            'elite_min': elite_trials[param].min(),
            'elite_max': elite_trials[param].max(),
            'elite_median': elite_trials[param].median(),
            'elite_q25': elite_trials[param].quantile(0.25),
            'elite_q75': elite_trials[param].quantile(0.75)
        }
        for param in param_names
    ])
    recommendations_df.to_csv(output_path / 'occams_razor_selection.csv', index=False)
    
    # Save as JSON for easy loading
    selection_info = {
        'recommended_params': recommended_params,
        'selected_model': {
            'auc': float(simplest_elite['auc']),
            'training_ratio': float(simplest_elite['training_ratio']),
            'iteration': int(simplest_elite['iteration']),
            'trial_number': int(simplest_elite['trial_number'])
        },
        'selection_method': 'occams_razor_median_target',
        'rationale': 'Simplest model that achieves median AUC of elite performers',
        'elite_threshold': float(auc_threshold),
        'good_enough_threshold': float(good_enough_auc),
        'n_elite_trials': int(len(elite_trials)),
        'n_good_enough_trials': int(len(good_enough_trials)),
        'n_total_trials': int(len(successful_trials)),
        'note': 'Targets median AUC (not maximum) to avoid overfitting'
    }
    
    with open(output_path / 'recommended_params.json', 'w') as f:
        json.dump(selection_info, f, indent=2)
    
    print(f"Selection details saved to: {output_path / 'occams_razor_selection.csv'}")
    print(f"Parameters JSON saved to: {output_path / 'recommended_params.json'}")
    
    return {
        'recommended_params': recommended_params,
        'selected_model': simplest_elite,
        'elite_trials': elite_trials,
        'auc_threshold': auc_threshold,
        'good_enough_threshold': good_enough_auc,
        'selection_method': 'occams_razor_median_target'
    }

def analyze_param_frequency(best_params_list):
    """Analyze parameter frequency (DEPRECATED - use plateau analysis instead)"""
    if not best_params_list:
        return {}
    
    param_counts = {}
    for params in best_params_list:
        param_key = tuple(sorted(params.items()))
        param_counts[param_key] = param_counts.get(param_key, 0) + 1
    
    if param_counts:
        most_common = max(param_counts.items(), key=lambda x: x[1])
        return {
            'most_common_params': dict(most_common[0]),
            'frequency': most_common[1],
            'total_iterations': len(best_params_list)
        }
    return {}

def create_univariate_vs_shap_table(univariate_results, shap_values, X_slides, output_dir):
    """Compare univariate OR with multivariate SHAP importance
    
    Args:
        univariate_results: DataFrame with univariate analysis results
        shap_values: SHAP values object
        X_slides: Slide-level features DataFrame
        output_dir: Output directory
    
    Returns:
        Tuple of (comparison_df, divergent_clusters, correlation_stats)
    """
    print("\nComparing univariate OR vs SHAP importance")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Mean absolute SHAP per cluster (with signed values for direction)
    mean_abs_shap = pd.DataFrame({
        'cluster_id': [int(col.split('_')[1]) for col in X_slides.columns],
        'mean_abs_shap': np.abs(shap_values.values).mean(axis=0),
        'mean_shap_signed': shap_values.values.mean(axis=0)  # Direction: positive = cancer
    })
    
    # Merge with univariate
    comparison = univariate_results.merge(
        mean_abs_shap, 
        left_on='global_cluster_id', 
        right_on='cluster_id',
        how='inner'
    )
    
    # Rank correlation
    from scipy.stats import spearmanr
    corr, p = spearmanr(np.log10(comparison['odds_ratio']), comparison['mean_abs_shap'])
    
    comparison['or_rank'] = comparison['odds_ratio'].rank(ascending=False)
    comparison['shap_rank'] = comparison['mean_abs_shap'].rank(ascending=False)
    comparison['rank_diff'] = np.abs(comparison['or_rank'] - comparison['shap_rank'])
    
    # Sort by rank difference to identify divergent clusters
    comparison_sorted = comparison.sort_values('rank_diff', ascending=False)
    
    # Top divergences (high OR but low SHAP = redundant or confounded)
    divergent = comparison_sorted.head(10)[[
        'global_cluster_id', 'odds_ratio', 'mean_abs_shap', 'mean_shap_signed', 'or_rank', 'shap_rank', 'rank_diff', 'enriched_in'
    ]].copy()
    
    # Also get top clusters by OR and by SHAP
    top_or = comparison_sorted.nlargest(20, 'odds_ratio')[[
        'global_cluster_id', 'odds_ratio', 'mean_abs_shap', 'mean_shap_signed', 'or_rank', 'shap_rank', 'enriched_in'
    ]].copy()
    
    top_shap = comparison_sorted.nlargest(20, 'mean_abs_shap')[[
        'global_cluster_id', 'odds_ratio', 'mean_abs_shap', 'mean_shap_signed', 'or_rank', 'shap_rank', 'enriched_in'
    ]].copy()
    
    # Save results
    comparison_sorted.to_csv(output_path / 'univariate_vs_shap_comparison.csv', index=False)
    divergent.to_csv(output_path / 'divergent_clusters.csv', index=False)
    top_or.to_csv(output_path / 'top20_by_odds_ratio_with_shap.csv', index=False)
    top_shap.to_csv(output_path / 'top20_by_shap_with_or.csv', index=False)
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot 1: Scatter plot OR vs SHAP
    colors = comparison['enriched_in'].map({'cancer': '#e74c3c', 'no_cancer': '#3498db'})
    
    ax1.scatter(np.log10(comparison['odds_ratio']), comparison['mean_abs_shap'], 
               c=colors, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    ax1.set_xlabel('log₁₀(Odds Ratio)', fontsize=12)
    ax1.set_ylabel('Mean |SHAP Value|', fontsize=12)
    ax1.set_title(f'Univariate OR vs Multivariate SHAP\nSpearman ρ = {corr:.3f}, p = {p:.2e}', 
                 fontsize=14, pad=20)
    ax1.grid(True, alpha=0.3)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', label='Cancer-enriched'),
        Patch(facecolor='#3498db', label='No-cancer-enriched')
    ]
    ax1.legend(handles=legend_elements, loc='best')
    
    # Annotate top divergent clusters
    for _, row in divergent.head(5).iterrows():
        ax1.annotate(f"C{int(row['global_cluster_id'])}", 
                    xy=(np.log10(row['odds_ratio']), row['mean_abs_shap']),
                    xytext=(5, 5), textcoords='offset points', fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    # Plot 2: Rank comparison
    ax2.scatter(comparison['or_rank'], comparison['shap_rank'], 
               c=colors, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    # Add diagonal line (perfect agreement)
    max_rank = max(comparison['or_rank'].max(), comparison['shap_rank'].max())
    ax2.plot([0, max_rank], [0, max_rank], 'k--', alpha=0.5, linewidth=2, label='Perfect agreement')
    
    ax2.set_xlabel('Odds Ratio Rank', fontsize=12)
    ax2.set_ylabel('SHAP Importance Rank', fontsize=12)
    ax2.set_title('Rank Comparison: Univariate vs Multivariate', fontsize=14, pad=20)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best')
    
    # Annotate top divergent clusters
    for _, row in divergent.head(5).iterrows():
        ax2.annotate(f"C{int(row['global_cluster_id'])}", 
                    xy=(row['or_rank'], row['shap_rank']),
                    xytext=(5, 5), textcoords='offset points', fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(output_path / 'univariate_vs_shap_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Spearman correlation: ρ = {corr:.3f}, p = {p:.2e}")
    print(f"  Top 10 divergent clusters (potential redundancy) saved")
    print(f"  Top 20 by OR and Top 20 by SHAP tables saved")
    
    return comparison_sorted, divergent, (corr, p)

def analyze_cluster_redundancy(X_slides, shap_values, output_dir, threshold=0.7):
    """Identify redundant clusters via correlation matrix
    
    Args:
        X_slides: Slide-level features DataFrame
        shap_values: SHAP values object
        output_dir: Output directory
        threshold: Correlation threshold for redundancy (default: 0.7)
    
    Returns:
        DataFrame with redundant cluster pairs
    """
    print(f"\nAnalyzing cluster redundancy (correlation threshold: {threshold})")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Correlation between cluster proportions
    cluster_corr = X_slides.corr()
    
    # Find highly correlated pairs
    redundant_pairs = []
    for i in range(len(cluster_corr.columns)):
        for j in range(i+1, len(cluster_corr.columns)):
            if abs(cluster_corr.iloc[i, j]) > threshold:
                cluster_i = int(cluster_corr.columns[i].split('_')[1])
                cluster_j = int(cluster_corr.columns[j].split('_')[1])
                redundant_pairs.append({
                    'cluster_1': cluster_i,
                    'cluster_2': cluster_j,
                    'correlation': cluster_corr.iloc[i, j],
                    'shap_1': np.abs(shap_values.values[:, i]).mean(),
                    'shap_2': np.abs(shap_values.values[:, j]).mean(),
                    'shap_max': max(np.abs(shap_values.values[:, i]).mean(), 
                                   np.abs(shap_values.values[:, j]).mean())
                })
    
    redundant_df = pd.DataFrame(redundant_pairs).sort_values('shap_max', ascending=False)
    redundant_df.to_csv(output_path / 'redundant_cluster_pairs.csv', index=False)
    
    print(f"  Found {len(redundant_df)} redundant cluster pairs (|r| > {threshold})")
    
    # Heatmap of top clusters by SHAP importance
    top_n = min(30, len(X_slides.columns))
    top_clusters_idx = np.argsort(np.abs(shap_values.values).mean(axis=0))[-top_n:]
    corr_subset = cluster_corr.iloc[top_clusters_idx, top_clusters_idx]
    
    # Extract cluster IDs for labels
    cluster_labels = [f"C{int(X_slides.columns[i].split('_')[1])}" for i in top_clusters_idx]
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(corr_subset, cmap='RdBu_r', center=0, vmin=-1, vmax=1, 
                square=True, linewidths=0.5, cbar_kws={'label': 'Correlation'},
                xticklabels=cluster_labels, yticklabels=cluster_labels)
    plt.title(f'Cluster Correlation Matrix (Top {top_n} by SHAP Importance)', fontsize=14, pad=20)
    plt.xlabel('Cluster ID', fontsize=12)
    plt.ylabel('Cluster ID', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path / 'cluster_correlation_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Correlation matrix saved")
    
    return redundant_df

def perform_shap_analysis(df, output_dir, n_trials=50, monte_carlo_iterations=10, load_model_path=None):
    """Perform SHAP analysis with Optuna-optimized model or load existing model
    
    Args:
        df: DataFrame with clustering results
        output_dir: Output directory
        n_trials: Number of Optuna trials (ignored if load_model_path is provided)
        monte_carlo_iterations: Number of Monte Carlo iterations (default: 10, literature: 100)
        load_model_path: Path to existing .joblib model to load (skip optimization)
    """
    if not SHAP_AVAILABLE:
        return None
    
    print("\nSHAP analysis")
    
    # Aggregate to slide level
    slide_level_counts = df.pivot_table(index='slide_name', columns='global_cluster_id', aggfunc='size', fill_value=0)
    slide_level_proportions = slide_level_counts.div(slide_level_counts.sum(axis=1), axis=0)
    slide_level_proportions.columns = [f"Cluster_{int(col)}" for col in slide_level_proportions.columns]
    
    slide_diagnostics = df.groupby('slide_name')['diagnostic_category'].first()
    X_slides = slide_level_proportions
    y_slides = (slide_diagnostics[X_slides.index] == 'cancer').astype(int)
    
    print(f"Aggregated: {X_slides.shape[0]} slides, {X_slides.shape[1]} features")
    
    cancer_count = y_slides.sum()
    no_cancer_count = (y_slides == 0).sum()
    print(f"Cancer: {cancer_count}, No cancer: {no_cancer_count}")
    
    if cancer_count < 2 or no_cancer_count < 2:
        return None
    
    X_slides_pd = X_slides.to_pandas() if hasattr(X_slides, 'to_pandas') else X_slides
    y_slides_pd = y_slides.to_pandas() if hasattr(y_slides, 'to_pandas') else y_slides
    
    # Load existing model or train new one
    if load_model_path and Path(load_model_path).exists():
        print(f"\nLoading existing model from: {load_model_path}")
        model_data = joblib.load(load_model_path)
        model = model_data['model']
        stable_auc_score = model_data['training_info'].get('auc_score', 0.0)
        stable_params = model_data['training_info'].get('optuna_best_params', {})
        monte_carlo_results = None
        
        print(f"Model loaded successfully (AUC: {stable_auc_score:.3f})")
        print("Skipping optimization (using pre-trained model)")
        
    else:
        if load_model_path:
            print(f"Warning: Model path {load_model_path} not found. Training new model.")
        
        # Monte Carlo CV with Optuna
        monte_carlo_results = monte_carlo_cv_with_optuna(
            X_slides, y_slides, output_dir,
            training_ratios=[1.0, 0.75, 0.5],
            n_iterations=monte_carlo_iterations,
            n_trials_per_ratio=n_trials // 3 if n_trials > 0 else 20
        )
        
        # Perform Occam's Razor selection: simplest among elite models
        print("\nPerforming Occam's Razor selection...")
        occam_results = create_plateau_analysis_visualizations(
            monte_carlo_results['all_trials'], 
            output_dir,
            top_percentile=90  # Top 10% of trials
        )
        
        # Train final robust model with Occam's Razor parameters
        print("\nTraining final model with Occam's Razor hyperparameters")
        
        stable_params = occam_results['recommended_params'].copy()
        stable_auc_score = occam_results['selected_model']['auc']
        
        stable_params.update({
            'objective': 'binary:logistic', 'eval_metric': 'logloss', 'random_state': 42,
            'tree_method': 'hist', 'use_label_encoder': False
        })
        
        gpu_info = check_gpu_availability()
        stable_params['device'] = 'cuda' if gpu_info['xgboost_gpu_support'] else 'cpu'
        
        model = xgboost.XGBClassifier(**stable_params)
        model.fit(X_slides_pd, y_slides_pd)
        print(f"Model trained with Occam's Razor params (AUC from selected trial: {stable_auc_score:.5f})")
        print(f"  max_depth={stable_params['max_depth']}, n_estimators={stable_params['n_estimators']}")
    
    # Compute SHAP values
    print("Computing SHAP values")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_slides_pd)
    
    # Generate visualizations
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)  # Ensure main output dir exists
    shap_output_path = output_path / 'shap_plots'
    shap_output_path.mkdir(parents=True, exist_ok=True)
    
    # Feature importance (bar plot)
    plt.figure(figsize=(10, 8))
    mean_shap_values = np.abs(shap_values.values).mean(axis=0)
    importance_order = np.argsort(mean_shap_values)[::-1][:20]
    
    plt.barh(range(len(importance_order)), mean_shap_values[importance_order], color='steelblue', alpha=0.7)
    plt.yticks(range(len(importance_order)), [X_slides_pd.columns[i] for i in importance_order])
    plt.xlabel('Mean |SHAP Value|')
    plt.title('Feature Importance (Absolute SHAP)')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(output_path / 'shap_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # SHAP Summary Plot (Beeswarm) - CRITICAL for showing direction
    print("  Generating SHAP beeswarm plot (shows direction: cancer vs no-cancer)")
    plt.figure(figsize=(12, 10))
    shap.summary_plot(shap_values, X_slides_pd, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(output_path / 'shap_summary_beeswarm.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  SHAP beeswarm saved")
    
    # SHAP Waterfall Plots for extreme slides
    print("  Generating SHAP waterfall plots for typical cases")
    
    # Get predictions
    y_pred_proba = model.predict_proba(X_slides_pd)[:, 1]
    
    # Identify extreme slides
    cancer_slides_idx = np.where(y_slides_pd == 1)[0]
    no_cancer_slides_idx = np.where(y_slides_pd == 0)[0]
    
    if len(cancer_slides_idx) > 0:
        # Most confident cancer prediction (high proba + true positive)
        cancer_extreme_idx = cancer_slides_idx[np.argmax(y_pred_proba[cancer_slides_idx])]
        cancer_slide_name = X_slides_pd.index[cancer_extreme_idx]
        
        shap.plots.waterfall(shap_values[cancer_extreme_idx], max_display=15, show=False)
        plt.title(f'SHAP Explanation: {cancer_slide_name}\nCancer, P={y_pred_proba[cancer_extreme_idx]:.3f}', fontsize=12)
        plt.tight_layout()
        plt.savefig(output_path / f'shap_waterfall_cancer_{cancer_slide_name.replace("/", "_")}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    Cancer waterfall: {cancer_slide_name} (P={y_pred_proba[cancer_extreme_idx]:.3f})")
    
    if len(no_cancer_slides_idx) > 0:
        # Most confident no-cancer prediction (low proba + true negative)
        no_cancer_extreme_idx = no_cancer_slides_idx[np.argmin(y_pred_proba[no_cancer_slides_idx])]
        no_cancer_slide_name = X_slides_pd.index[no_cancer_extreme_idx]
        
        shap.plots.waterfall(shap_values[no_cancer_extreme_idx], max_display=15, show=False)
        plt.title(f'SHAP Explanation: {no_cancer_slide_name}\nNo Cancer, P={y_pred_proba[no_cancer_extreme_idx]:.3f}', fontsize=12)
        plt.tight_layout()
        plt.savefig(output_path / f'shap_waterfall_no_cancer_{no_cancer_slide_name.replace("/", "_")}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    No-cancer waterfall: {no_cancer_slide_name} (P={y_pred_proba[no_cancer_extreme_idx]:.3f})")
    
    # Save model
    model_save_path = output_path / 'slide_level_model.joblib'
    model_data = {
        'model': model,
        'feature_names': model.get_booster().feature_names,
        'slide_proportions_example': X_slides_pd.head(),
        'training_info': {
            'n_slides': len(X_slides_pd),
            'auc_score': stable_auc_score,
            'model_params': model.get_params(),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'optimized_with_optuna': True,
            'occams_razor_params': stable_params,
            'selection_method': 'occams_razor_median_target',
            'rationale': 'Simplest model that achieves median AUC of elite performers (not maximum)',
            'note': 'Targets median performance to avoid overfitting, then selects simplest model meeting target'
        }
    }
    joblib.dump(model_data, model_save_path)
    print(f"Model saved: {model_save_path}")
    print(f"  Method: Occam's Razor (simplest among elite performers)")
    
    # Analyze cluster redundancy
    redundant_clusters = analyze_cluster_redundancy(X_slides_pd, shap_values, output_dir, threshold=0.7)
    
    return {
        'model': model,
        'explainer': explainer,
        'shap_values': shap_values,
        'X_slides': X_slides_pd,
        'y_slides': y_slides_pd,
        'auc_score': stable_auc_score,
        'monte_carlo_results': monte_carlo_results,
        'optimized_params': stable_params,
        'model_saved': model_save_path.exists(),
        'model_save_path': str(model_save_path),
        'redundant_clusters': redundant_clusters
    }

# ============================================================================
# SLIDE DIVERSITY ANALYSIS
# ============================================================================

def calculate_slide_diversity(df):
    """Calculate slide diversity for each cluster
    
    Args:
        df: DataFrame with clustering results
        
    Returns:
        DataFrame with cluster_id, n_slides, and n_tiles
    """
    print("\nCalculating slide diversity per cluster")
    
    diversity_data = []
    
    for cluster_id in sorted(df['global_cluster_id'].unique()):
        cluster_data = df[df['global_cluster_id'] == cluster_id]
        n_slides = cluster_data['slide_name'].nunique()
        n_tiles = len(cluster_data)
        
        diversity_data.append({
            'global_cluster_id': cluster_id,
            'n_slides': n_slides,
            'n_tiles': n_tiles,
            'tiles_per_slide': n_tiles / n_slides if n_slides > 0 else 0
        })
    
    diversity_df = pd.DataFrame(diversity_data).sort_values('global_cluster_id')
    
    print(f"Slide diversity calculated for {len(diversity_df)} clusters")
    print(f"  Mean slides per cluster: {diversity_df['n_slides'].mean():.1f}")
    print(f"  Median slides per cluster: {diversity_df['n_slides'].median():.1f}")
    print(f"  Range: {diversity_df['n_slides'].min()}-{diversity_df['n_slides'].max()} slides")
    
    return diversity_df

def create_slide_diversity_histogram(slide_diversity, output_dir, univariate_results=None, top_n=50):
    """Create histogram of slide diversity per cluster
    
    Args:
        slide_diversity: DataFrame with slide diversity metrics
        output_dir: Output directory
        univariate_results: Optional univariate results for coloring by significance
        top_n: Number of top clusters to show (by tile count)
    """
    print(f"\nGenerating slide diversity histogram (top {top_n} clusters by tile count)")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Select top N clusters by tile count for better visualization
    top_clusters = slide_diversity.nlargest(top_n, 'n_tiles')
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))
    
    # Prepare colors based on statistical significance if available
    if univariate_results is not None:
        # Merge with univariate results
        plot_data = top_clusters.merge(
            univariate_results[['global_cluster_id', 'p_fdr', 'enriched_in']], 
            on='global_cluster_id', 
            how='left'
        )
        
        # Color by enrichment and significance
        colors = []
        for _, row in plot_data.iterrows():
            if pd.notna(row['p_fdr']) and row['p_fdr'] < 0.05:
                if row['enriched_in'] == 'cancer':
                    colors.append('#e74c3c')  # Red for cancer-enriched
                else:
                    colors.append('#3498db')  # Blue for no-cancer-enriched
            else:
                colors.append('#95a5a6')  # Gray for not significant
    else:
        plot_data = top_clusters
        colors = ['#34495e'] * len(plot_data)
    
    # Plot 1: Number of slides per cluster
    x_positions = range(len(plot_data))
    bars1 = ax1.bar(x_positions, plot_data['n_slides'], color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
    
    ax1.set_xlabel('Cluster ID', fontsize=12)
    ax1.set_ylabel('Number of Slides', fontsize=12)
    ax1.set_title(f'Slide Diversity per Cluster (Top {len(plot_data)} by Tile Count)', fontsize=14, pad=20)
    ax1.set_xticks(x_positions[::max(1, len(plot_data)//20)])  # Show every Nth label to avoid crowding
    ax1.set_xticklabels([f"C{int(cid)}" for cid in plot_data['global_cluster_id'].iloc[::max(1, len(plot_data)//20)]], rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add mean line
    mean_slides = plot_data['n_slides'].mean()
    ax1.axhline(y=mean_slides, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_slides:.1f}')
    ax1.legend(loc='upper right')
    
    # Plot 2: Distribution histogram
    ax2.hist(slide_diversity['n_slides'], bins=50, color='#3498db', alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Number of Slides per Cluster', fontsize=12)
    ax2.set_ylabel('Frequency (Number of Clusters)', fontsize=12)
    ax2.set_title('Distribution of Slide Diversity Across All Clusters', fontsize=14, pad=20)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add statistics
    stats_text = f"Total clusters: {len(slide_diversity)}\n"
    stats_text += f"Mean: {slide_diversity['n_slides'].mean():.1f} slides\n"
    stats_text += f"Median: {slide_diversity['n_slides'].median():.1f} slides\n"
    stats_text += f"Std: {slide_diversity['n_slides'].std():.1f}\n"
    stats_text += f"Range: {slide_diversity['n_slides'].min()}-{slide_diversity['n_slides'].max()}"
    
    ax2.text(0.98, 0.97, stats_text, transform=ax2.transAxes, 
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             fontsize=10, family='monospace')
    
    # Add legend for colors if using univariate results
    if univariate_results is not None:
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#e74c3c', label='Cancer-enriched (FDR < 0.05)'),
            Patch(facecolor='#3498db', label='No-cancer-enriched (FDR < 0.05)'),
            Patch(facecolor='#95a5a6', label='Not significant')
        ]
        ax1.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path / 'slide_diversity_histogram.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Slide diversity histogram saved: {output_path / 'slide_diversity_histogram.png'}")

def create_slide_diversity_violin_plot(slide_diversity, output_dir):
    """Create violin plot of slide diversity with log scale, colored by cluster size
    
    Args:
        slide_diversity: DataFrame with slide diversity metrics
        output_dir: Output directory
    """
    print("\nGenerating slide diversity violin plot (log scale, colored by cluster size)")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Prepare data for violin plot
    # Create categorical bins for cluster sizes
    slide_diversity_copy = slide_diversity.copy()
    
    # Define cluster size bins (quantiles for balanced categories)
    quantiles = [0, 0.25, 0.5, 0.75, 1.0]
    labels = ['Small', 'Medium', 'Large', 'Very Large']
    slide_diversity_copy['cluster_size_category'] = pd.qcut(
        slide_diversity_copy['n_tiles'], 
        q=quantiles, 
        labels=labels,
        duplicates='drop'
    )
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    # Plot 1: Violin plot by cluster size category (log scale)
    categories = slide_diversity_copy['cluster_size_category'].cat.categories
    colors_map = {
        'Small': '#3498db',
        'Medium': '#2ecc71', 
        'Large': '#f39c12',
        'Very Large': '#e74c3c'
    }
    
    # Prepare data for violin plot
    violin_data = [
        slide_diversity_copy[slide_diversity_copy['cluster_size_category'] == cat]['n_slides'].values 
        for cat in categories
    ]
    colors = [colors_map.get(cat, '#95a5a6') for cat in categories]
    
    # Create violin plot with log scale
    parts = ax1.violinplot(
        violin_data,
        positions=range(len(categories)),
        showmeans=True,
        showmedians=True,
        widths=0.7
    )
    
    # Color the violin plots
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
        pc.set_edgecolor('black')
        pc.set_linewidth(1.5)
    
    # Style the violin plot elements
    for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians', 'cmeans'):
        if partname in parts:
            parts[partname].set_edgecolor('black')
            parts[partname].set_linewidth(2)
    
    # Set log scale
    ax1.set_yscale('log')
    ax1.set_ylabel('Number of Slides per Cluster (log scale)', fontsize=12)
    ax1.set_xlabel('Cluster Size Category', fontsize=12)
    ax1.set_title('Slide Diversity Distribution by Cluster Size (Log Scale)', fontsize=14, pad=20)
    ax1.set_xticks(range(len(categories)))
    ax1.set_xticklabels(categories, fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y', which='both')
    
    # Add statistics annotations
    for i, cat in enumerate(categories):
        data = slide_diversity_copy[slide_diversity_copy['cluster_size_category'] == cat]['n_slides']
        n_clusters = len(data)
        median_val = data.median()
        
        # Add text with cluster count
        ax1.text(i, ax1.get_ylim()[1] * 0.8, f'n={n_clusters}\nmed={median_val:.0f}',
                ha='center', va='center', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Plot 2: Scatter plot - cluster size vs number of slides (log-log scale)
    scatter_colors = slide_diversity_copy['cluster_size_category'].map(colors_map)
    
    sc = ax2.scatter(
        slide_diversity_copy['n_tiles'],
        slide_diversity_copy['n_slides'],
        c=scatter_colors,
        s=50,
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5
    )
    
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Cluster Size (number of tiles, log scale)', fontsize=12)
    ax2.set_ylabel('Number of Slides (log scale)', fontsize=12)
    ax2.set_title('Cluster Size vs Slide Diversity (Log-Log Scale)', fontsize=14, pad=20)
    ax2.grid(True, alpha=0.3, which='both')
    
    # Add correlation coefficient
    from scipy.stats import spearmanr
    corr, p_value = spearmanr(slide_diversity_copy['n_tiles'], slide_diversity_copy['n_slides'])
    ax2.text(0.05, 0.95, f'Spearman ρ = {corr:.3f}\np = {p_value:.2e}',
            transform=ax2.transAxes, fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Create legend for categories
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors_map[cat], label=cat, alpha=0.7) for cat in categories]
    ax2.legend(handles=legend_elements, title='Cluster Size', loc='lower right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path / 'slide_diversity_violin_plot.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Create summary table of quantile boundaries
    quantile_summary = slide_diversity_copy.groupby('cluster_size_category').agg({
        'n_tiles': ['min', 'max', 'mean'],
        'n_slides': ['min', 'max', 'mean', 'median'],
        'global_cluster_id': 'count'
    }).round(1)
    quantile_summary.columns = ['tiles_min', 'tiles_max', 'tiles_mean', 
                                 'slides_min', 'slides_max', 'slides_mean', 'slides_median', 
                                 'n_clusters']
    quantile_summary.to_csv(output_path / 'slide_diversity_by_cluster_size.csv')
    
    print(f"Violin plot saved: {output_path / 'slide_diversity_violin_plot.png'}")
    print(f"Cluster size summary saved: {output_path / 'slide_diversity_by_cluster_size.csv'}")
    
    return quantile_summary

def create_cluster_size_distribution_histogram(slide_diversity, output_dir):
    """Create histogram of cluster size distribution with log scale
    
    Args:
        slide_diversity: DataFrame with slide diversity metrics
        output_dir: Output directory
    """
    print("\nGenerating cluster size distribution histogram (log scale)")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
    
    # Plot 1: Histogram with log-scaled bins
    cluster_sizes = slide_diversity['n_tiles'].values
    
    # Create logarithmic bins
    min_size = cluster_sizes.min()
    max_size = cluster_sizes.max()
    
    # Generate log-spaced bins
    log_bins = np.logspace(np.log10(min_size), np.log10(max_size), 50)
    
    # Create histogram with log bins and log y-axis
    counts, bins, patches = ax1.hist(
        cluster_sizes, 
        bins=log_bins, 
        color='#3498db', 
        alpha=0.7, 
        edgecolor='black',
        linewidth=0.5
    )
    
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlabel('Cluster Size (number of tiles, log scale)', fontsize=12)
    ax1.set_ylabel('Frequency (number of clusters, log scale)', fontsize=12)
    ax1.set_title('Distribution of Cluster Sizes (Log-Log Scale)', fontsize=14, pad=20)
    ax1.grid(True, alpha=0.3, which='both')
    
    # Add percentile lines
    percentiles = [25, 50, 75, 90, 95]
    colors_percentiles = ['#2ecc71', '#f39c12', '#e74c3c', '#9b59b6', '#34495e']
    
    for percentile, color in zip(percentiles, colors_percentiles):
        value = np.percentile(cluster_sizes, percentile)
        ax1.axvline(x=value, color=color, linestyle='--', linewidth=2, alpha=0.7, 
                    label=f'P{percentile}: {value:.0f}')
    
    # Add legend with percentiles at top left
    ax1.legend(loc='upper left', fontsize=9, framealpha=0.9)
    
    # Add statistics box below the legend on the left side
    stats_text = f"Total clusters: {len(cluster_sizes):,}\n"
    stats_text += f"Min size: {min_size:,} tiles\n"
    stats_text += f"Max size: {max_size:,} tiles\n"
    stats_text += f"Mean: {cluster_sizes.mean():.1f} tiles\n"
    stats_text += f"Median: {np.median(cluster_sizes):.1f} tiles\n"
    stats_text += f"Std dev: {cluster_sizes.std():.1f}"
    
    ax1.text(0.02, 0.45, stats_text, transform=ax1.transAxes, 
             verticalalignment='top', horizontalalignment='left',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black'),
             fontsize=10, family='monospace')
    
    # Plot 2: Cumulative distribution function (CDF) with log x-axis
    sorted_sizes = np.sort(cluster_sizes)
    cumulative = np.arange(1, len(sorted_sizes) + 1) / len(sorted_sizes) * 100
    
    ax2.plot(sorted_sizes, cumulative, color='#e74c3c', linewidth=2.5, alpha=0.8)
    ax2.fill_between(sorted_sizes, 0, cumulative, color='#e74c3c', alpha=0.2)
    
    ax2.set_xscale('log')
    ax2.set_xlabel('Cluster Size (number of tiles, log scale)', fontsize=12)
    ax2.set_ylabel('Cumulative Percentage (%)', fontsize=12)
    ax2.set_title('Cumulative Distribution of Cluster Sizes', fontsize=14, pad=20)
    ax2.grid(True, alpha=0.3, which='both')
    ax2.set_ylim([0, 105])
    
    # Add percentile reference lines on CDF
    for percentile, color in zip([25, 50, 75, 90, 95], colors_percentiles):
        value = np.percentile(cluster_sizes, percentile)
        ax2.axvline(x=value, color=color, linestyle='--', linewidth=1.5, alpha=0.5)
        ax2.axhline(y=percentile, color=color, linestyle='--', linewidth=1.5, alpha=0.5)
        
        # Add annotation
        ax2.scatter([value], [percentile], color=color, s=80, zorder=5, edgecolors='black', linewidths=1.5)
        ax2.annotate(f'P{percentile}\n{value:.0f}', 
                    xy=(value, percentile), 
                    xytext=(10, 10),
                    textcoords='offset points',
                    fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.7, edgecolor='black'),
                    color='white',
                    weight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path / 'cluster_size_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Create a detailed statistics table
    percentile_values = {
        'percentile': [1, 5, 10, 25, 50, 75, 90, 95, 99],
        'cluster_size': [np.percentile(cluster_sizes, p) for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]]
    }
    percentile_df = pd.DataFrame(percentile_values)
    percentile_df['cluster_size'] = percentile_df['cluster_size'].round(0).astype(int)
    percentile_df.to_csv(output_path / 'cluster_size_percentiles.csv', index=False)
    
    print(f"Cluster size distribution saved: {output_path / 'cluster_size_distribution.png'}")
    print(f"Percentiles saved: {output_path / 'cluster_size_percentiles.csv'}")
    
    return percentile_df

# ============================================================================
# VISUALIZATIONS
# ============================================================================

def create_proportion_plot(df, output_dir, univariate_results=None, top_n=20):
    """Create cluster proportion plot for top clusters by odds ratio"""
    print("\nGenerating visualizations")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
    
    # Filter and order clusters by odds ratio if univariate results available
    if univariate_results is not None:
        # Get top N cancer-enriched (highest OR)
        top_cancer = univariate_results[univariate_results['enriched_in'] == 'cancer'].nlargest(top_n//2, 'odds_ratio')
        # Get top N no-cancer-enriched (lowest OR, or highest for no_cancer)
        top_no_cancer = univariate_results[univariate_results['enriched_in'] == 'no_cancer'].nsmallest(top_n//2, 'odds_ratio')
        
        # Combine and sort by odds ratio (descending)
        top_clusters = pd.concat([top_cancer, top_no_cancer]).sort_values('odds_ratio', ascending=False)
        selected_cluster_ids = top_clusters['global_cluster_id'].tolist()
        
        # Filter dataframe to only include top clusters
        df_filtered = df[df['global_cluster_id'].isin(selected_cluster_ids)].copy()
        
        print(f"  Showing top {len(selected_cluster_ids)} clusters by odds ratio")
    else:
        df_filtered = df
        selected_cluster_ids = None
    
    crosstab = pd.crosstab(df_filtered['diagnostic_category'], df_filtered['global_cluster_id'], normalize='index')
    cluster_sizes = df_filtered['global_cluster_id'].value_counts()
    
    # Order by odds ratio if available, otherwise by size
    if selected_cluster_ids is not None:
        cluster_order = selected_cluster_ids
        crosstab = crosstab.reindex(columns=cluster_order)
    else:
        cluster_order = cluster_sizes.sort_values(ascending=False).index.tolist()
        crosstab = crosstab.reindex(columns=cluster_order)
    
    plt.figure(figsize=(16, 8))
    ax = crosstab.T.plot(kind='bar', stacked=True, figsize=(16, 8), color=['#c85450', '#5a8fc4'], width=0.8)
    
    title = f'Cluster Distribution by Diagnosis (Top {len(cluster_order)} by Odds Ratio)' if selected_cluster_ids else 'Cluster Distribution by Diagnosis'
    plt.title(title, fontsize=14, pad=20)
    plt.xlabel('Cluster ID (ordered by Odds Ratio)', fontsize=12)
    plt.ylabel('Proportion', fontsize=12)
    plt.legend(title='Diagnosis', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=45, ha='right')
    
    for i, cluster_id in enumerate(cluster_order):
        if cluster_id in cluster_sizes.index:
            plt.text(i, 1.02, f'n={cluster_sizes[cluster_id]}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path / 'cluster_proportions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    return crosstab, None

def create_slide_composition_heatmap(df, output_dir, univariate_results=None, top_n=20):
    """Create slide composition heatmap for top clusters by odds ratio"""
    output_path = Path(output_dir)
    
    # Filter clusters if univariate results available
    if univariate_results is not None:
        top_cancer = univariate_results[univariate_results['enriched_in'] == 'cancer'].nlargest(top_n//2, 'odds_ratio')
        top_no_cancer = univariate_results[univariate_results['enriched_in'] == 'no_cancer'].nsmallest(top_n//2, 'odds_ratio')
        top_clusters = pd.concat([top_cancer, top_no_cancer]).sort_values('odds_ratio', ascending=False)
        selected_cluster_ids = top_clusters['global_cluster_id'].tolist()
        df_filtered = df[df['global_cluster_id'].isin(selected_cluster_ids)].copy()
        print(f"  Slide heatmap: showing top {len(selected_cluster_ids)} clusters by odds ratio")
    else:
        df_filtered = df
        selected_cluster_ids = None
    
    slide_cluster_counts = df_filtered.groupby(['slide_name', 'global_cluster_id']).size().unstack(fill_value=0)
    slide_cluster_props = slide_cluster_counts.div(slide_cluster_counts.sum(axis=1), axis=0) * 100
    slide_diagnostics = df.groupby('slide_name')['diagnostic_category'].first()
    
    # Remove slides with no data (all zeros)
    slides_with_data = slide_cluster_props[(slide_cluster_props > 0).any(axis=1)].index.tolist()
    slide_cluster_props_filtered = slide_cluster_props.loc[slides_with_data]
    
    cancer_slides = [s for s in slides_with_data if slide_diagnostics.loc[s] == 'cancer']
    no_cancer_slides = [s for s in slides_with_data if slide_diagnostics.loc[s] == 'no_cancer']
    sorted_slides = cancer_slides + no_cancer_slides
    
    # Reindex and sort by odds ratio if available
    slide_cluster_props_sorted = slide_cluster_props_filtered.reindex(sorted_slides)
    if selected_cluster_ids is not None:
        slide_cluster_props_sorted = slide_cluster_props_sorted[selected_cluster_ids]
    
    slide_cluster_props_sorted = slide_cluster_props_sorted.T
    
    plt.figure(figsize=(max(12, len(sorted_slides) * 0.2), 18))
    im = plt.imshow(slide_cluster_props_sorted.values, aspect='auto', cmap='viridis', interpolation='nearest')
    
    # Add diagnostic color indicators below x-axis
    ax = plt.gca()
    
    # Create diagnostic color map
    colors = ['#e74c3c' if slide_diagnostics.loc[s] == 'cancer' else '#3498db' for s in sorted_slides]
    
    # Add colored rectangles below the heatmap
    for i, (slide, color) in enumerate(zip(sorted_slides, colors)):
        rect = plt.Rectangle((i-0.4, -1), 0.8, 0.5, facecolor=color, edgecolor='white', linewidth=0.5)
        ax.add_patch(rect)
    
    plt.xticks(range(len(sorted_slides)), [s[:15] + '...' if len(s) > 15 else s for s in sorted_slides], rotation=90, ha='center', fontsize=8)
    plt.yticks(range(len(slide_cluster_props_sorted.index)), [f"C{int(c)}" for c in slide_cluster_props_sorted.index], fontsize=10)
    
    # Adjust y-axis limits to accommodate diagnostic indicators
    plt.ylim(-1.5, len(slide_cluster_props_sorted.index) - 0.5)
    
    cbar = plt.colorbar(im, shrink=0.6)
    cbar.set_label('Cluster Abundance (%)', rotation=270, labelpad=20)
    
    # Add legend for diagnostic colors
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#e74c3c', label='Cancer'), Patch(facecolor='#3498db', label='No Cancer')]
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
    
    title = f'Slide Composition Heatmap (Top {len(slide_cluster_props_sorted.index)} by Odds Ratio)' if selected_cluster_ids else 'Slide Composition Heatmap'
    plt.title(title, fontsize=14, pad=20)
    plt.ylabel('Cluster ID (ordered by Odds Ratio)' if selected_cluster_ids else 'Cluster ID', fontsize=12)
    plt.xlabel('Slide Name', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_path / 'slide_composition_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    slide_cluster_props.to_csv(output_path / 'slide_composition_matrix.csv')
    
    return slide_cluster_props, slide_diagnostics

def create_diagnostic_composition_heatmap(df, output_dir, univariate_results=None, top_n=20):
    """Create diagnostic composition heatmap for top clusters by odds ratio"""
    output_path = Path(output_dir)
    
    # Filter clusters if univariate results available
    if univariate_results is not None:
        top_cancer = univariate_results[univariate_results['enriched_in'] == 'cancer'].nlargest(top_n//2, 'odds_ratio')
        top_no_cancer = univariate_results[univariate_results['enriched_in'] == 'no_cancer'].nsmallest(top_n//2, 'odds_ratio')
        top_clusters = pd.concat([top_cancer, top_no_cancer]).sort_values('odds_ratio', ascending=False)
        selected_cluster_ids = top_clusters['global_cluster_id'].tolist()
        df_filtered = df[df['global_cluster_id'].isin(selected_cluster_ids)].copy()
        print(f"  Diagnostic heatmap: showing top {len(selected_cluster_ids)} clusters by odds ratio")
    else:
        df_filtered = df
        selected_cluster_ids = None
    
    diagnostic_cluster_counts = df_filtered.groupby(['diagnostic_category', 'global_cluster_id']).size().unstack(fill_value=0)
    diagnostic_cluster_props = diagnostic_cluster_counts.div(diagnostic_cluster_counts.sum(axis=1), axis=0) * 100
    
    if 'cancer' not in diagnostic_cluster_props.index:
        diagnostic_cluster_props.loc['cancer'] = 0
    if 'no_cancer' not in diagnostic_cluster_props.index:
        diagnostic_cluster_props.loc['no_cancer'] = 0
    
    diagnostic_cluster_props = diagnostic_cluster_props.reindex(['cancer', 'no_cancer'])
    
    # Reorder columns by odds ratio if available
    if selected_cluster_ids is not None:
        # Keep only selected clusters in the right order
        diagnostic_cluster_props = diagnostic_cluster_props[[c for c in selected_cluster_ids if c in diagnostic_cluster_props.columns]]
    
    diagnostic_cluster_props = diagnostic_cluster_props.T
    
    plt.figure(figsize=(8, 20))
    im = plt.imshow(diagnostic_cluster_props.values, aspect='auto', cmap='viridis', interpolation='nearest')
    
    plt.xticks(range(2), ['Cancer', 'No Cancer'], fontsize=14)
    plt.yticks(range(len(diagnostic_cluster_props.index)), [f"C{int(c)}" for c in diagnostic_cluster_props.index], fontsize=10)
    
    cbar = plt.colorbar(im, shrink=0.6)
    cbar.set_label('Cluster Abundance (%)', rotation=270, labelpad=20)
    
    title = f'Diagnostic Composition Heatmap (Top {len(diagnostic_cluster_props.index)} by Odds Ratio)' if selected_cluster_ids else 'Diagnostic Composition Heatmap'
    plt.title(title, fontsize=14, pad=20)
    plt.ylabel('Cluster ID (ordered by Odds Ratio)' if selected_cluster_ids else 'Cluster ID', fontsize=12)
    plt.xlabel('Diagnostic Category', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_path / 'diagnostic_composition_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Difference heatmap
    difference = diagnostic_cluster_props['cancer'] - diagnostic_cluster_props['no_cancer']
    
    plt.figure(figsize=(6, 20))
    im = plt.imshow(difference.values.reshape(-1, 1), aspect='auto', cmap='RdBu_r', 
                    vmin=-difference.abs().max(), vmax=difference.abs().max(), interpolation='nearest')
    
    plt.xticks([0], ['Cancer - No Cancer'], fontsize=12)
    plt.yticks(range(len(difference.index)), [f"C{int(c)}" for c in difference.index], fontsize=10)
    
    cbar = plt.colorbar(im, shrink=0.6)
    cbar.set_label('Abundance Difference (%)', rotation=270, labelpad=20)
    
    diff_title = f'Cluster Abundance Difference (Top {len(difference.index)} by Odds Ratio)' if selected_cluster_ids else 'Cluster Abundance Difference'
    plt.title(diff_title, fontsize=14, pad=20)
    plt.ylabel('Cluster ID (ordered by Odds Ratio)' if selected_cluster_ids else 'Cluster ID', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_path / 'diagnostic_difference_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    diagnostic_cluster_props.T.to_csv(output_path / 'diagnostic_composition_matrix.csv')
    difference.to_csv(output_path / 'diagnostic_difference_matrix.csv')
    
    return diagnostic_cluster_props.T, difference

# DEPRECATED: Logistic regression visualization no longer used
# def create_multivariate_visualizations(mv_results, output_dir):
#     """Create multivariate coefficient plot (DEPRECATED)"""
#     if mv_results is None:
#         return
#     
#     output_path = Path(output_dir)
#     output_path.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
#     coefficients = mv_results['logistic_regression']['coefficients']
#     
#     plt.figure(figsize=(10, max(6, len(coefficients) * 0.4)))
#     colors = ['#c85450' if coef > 0 else '#5a8fc4' for coef in coefficients['coefficient']]
#     
#     plt.barh(range(len(coefficients)), coefficients['coefficient'], color=colors, alpha=0.7, edgecolor='black')
#     plt.axvline(x=0, color='black', linestyle='--', alpha=0.7)
#     
#     plt.yticks(range(len(coefficients)), [f"Cluster {int(cid)}" for cid in coefficients['cluster_id']])
#     plt.xlabel('Coefficient')
#     plt.title(f'Multivariate Analysis (AUC: {mv_results["logistic_regression"]["auc_score"]:.3f})')
#     plt.grid(True, alpha=0.3, axis='x')
#     
#     plt.tight_layout()
#     plt.savefig(output_path / 'multivariate_coefficients.png', dpi=150, bbox_inches='tight')
#     plt.close()


# ============================================================================
# RESULTS SAVING
# ============================================================================

def save_results(df, univariate_results, multivariate_results, crosstab_data, shap_results, slide_diversity, output_dir, args):
    """Save all results"""
    print("\nSaving results")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Univariate
    univariate_summary = {}
    if univariate_results is not None:
        univariate_results.to_csv(output_path / 'univariate_analysis.csv', index=False)
        univariate_summary = {
            'total_clusters_tested': len(univariate_results),
            'significant_fdr': int((univariate_results['p_fdr'] < args.alpha).sum()),
            'cancer_enriched': int((univariate_results['enriched_in'] == 'cancer').sum()),
            'no_cancer_enriched': int((univariate_results['enriched_in'] == 'no_cancer').sum()),
            'n_fisher_tests': int((univariate_results['test_used'] == 'fisher').sum()),
            'n_chi2_tests': int((univariate_results['test_used'] == 'chi2').sum())
        }
    
    # Slide diversity
    slide_diversity_summary = {}
    if slide_diversity is not None:
        slide_diversity.to_csv(output_path / 'slide_diversity.csv', index=False)
        slide_diversity_summary = {
            'total_clusters': len(slide_diversity),
            'mean_slides_per_cluster': float(slide_diversity['n_slides'].mean()),
            'median_slides_per_cluster': float(slide_diversity['n_slides'].median()),
            'std_slides_per_cluster': float(slide_diversity['n_slides'].std()),
            'min_slides': int(slide_diversity['n_slides'].min()),
            'max_slides': int(slide_diversity['n_slides'].max()),
            'mean_tiles_per_slide': float(slide_diversity['tiles_per_slide'].mean()),
            'cluster_size_range': {
                'min_cluster_size': int(slide_diversity['n_tiles'].min()),
                'max_cluster_size': int(slide_diversity['n_tiles'].max()),
                'mean_cluster_size': float(slide_diversity['n_tiles'].mean()),
                'median_cluster_size': float(slide_diversity['n_tiles'].median())
            }
        }
    
    # Multivariate (now using XGBoost/SHAP only, no more simple logistic regression)
    multivariate_summary = {}
    if shap_results is not None:
        multivariate_summary = {
            'xgboost_auc': float(shap_results.get('auc_score', 0.0)),
            'model_saved': shap_results.get('model_saved', False),
            'model_path': shap_results.get('model_save_path', 'N/A')
        }
    
    # Crosstab
    if crosstab_data is not None:
        crosstab_data[0].to_csv(output_path / 'cluster_proportions_by_diagnosis.csv')
    
    # Metadata
    metadata = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'parameters': {
            'clustering_results': args.clustering_results,
            'univariate': args.univariate,
            'multivariate': args.multivariate,
            'alpha': args.alpha,
            'min_cluster_size_univariate': args.min_cluster_size_univariate,
            'min_cluster_size_multivariate': args.min_cluster_size_multivariate,
            'fisher_threshold': args.fisher_threshold
        },
        'data_summary': {
            'total_tiles': len(df),
            'unique_clusters': int(df['global_cluster_id'].nunique()),
            'cancer_tiles': int((df['diagnostic_category'] == 'cancer').sum()),
            'no_cancer_tiles': int((df['diagnostic_category'] == 'no_cancer').sum())
        },
        'univariate_summary': univariate_summary,
        'multivariate_summary': multivariate_summary,
        'slide_diversity_summary': slide_diversity_summary
    }
    
    with open(output_path / 'analysis_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nCompleted: {output_dir}")

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Diagnosis Statistics Analysis")
    parser.add_argument('--clustering-results', required=True, help='Path to clustering results CSV')
    parser.add_argument('--output-dir', default='diagnosis_stats_results', help='Output directory')
    parser.add_argument('--univariate', action='store_true', help='Perform univariate analysis')
    parser.add_argument('--multivariate', action='store_true', help='Perform multivariate analysis')
    parser.add_argument('--alpha', type=float, default=0.05, help='Significance level')
    parser.add_argument('--min-cluster-size-univariate', type=int, default=100, help='Min cluster size for univariate')
    parser.add_argument('--min-cluster-size-multivariate', type=int, default=1000, help='Min cluster size for multivariate')
    parser.add_argument('--fisher-threshold', type=int, default=500, help='Switch to Chi² test above this cluster size (default: 500)')
    parser.add_argument('--optuna-trials', type=int, default=50, help='Number of Optuna trials per training ratio')
    parser.add_argument('--monte-carlo-iterations', type=int, default=10, help='Number of Monte Carlo iterations (literature standard: 100)')
    parser.add_argument('--top-n-heatmaps', type=int, default=20, help='Number of top clusters in heatmaps by odds ratio (default: 20)')
    parser.add_argument('--load-model', default=None, help='Path to existing .joblib model to load (skip optimization)')
    
    args = parser.parse_args()
    
    if not args.univariate and not args.multivariate:
        print("Error: Must specify --univariate or --multivariate")
        sys.exit(1)
    
    print("Diagnosis Statistics Analysis")
    print(f"Output: {args.output_dir}")
    
    gpu_info = print_gpu_status()
    
    df = load_clustering_results(args.clustering_results)
    
    univariate_results = None
    multivariate_results = None
    shap_results = None
    slide_diversity = None
    
    # Calculate slide diversity metrics
    slide_diversity = calculate_slide_diversity(df)
    
    # Perform analyses first
    if args.univariate:
        univariate_results = perform_univariate_analysis(df, args.alpha, args.min_cluster_size_univariate, args.fisher_threshold)
    
    if args.multivariate:
        # Only use XGBoost with SHAP (skip simple logistic regression)
        print("\nMultivariate analysis: XGBoost with SHAP")
        shap_results = perform_shap_analysis(df, args.output_dir, args.optuna_trials, args.monte_carlo_iterations, args.load_model)
        
        # Compare univariate vs SHAP if both analyses were performed
        if args.univariate and univariate_results is not None and shap_results is not None:
            comparison, divergent, corr_stats = create_univariate_vs_shap_table(
                univariate_results, 
                shap_results['shap_values'], 
                shap_results['X_slides'],
                args.output_dir
            )
        
        # Set multivariate_results to None since we're not using logistic regression anymore
        multivariate_results = None
    
    # Create visualizations with filtered clusters (top by odds ratio)
    crosstab_data = create_proportion_plot(df, args.output_dir, univariate_results, top_n=args.top_n_heatmaps)
    create_slide_composition_heatmap(df, args.output_dir, univariate_results, top_n=args.top_n_heatmaps)
    create_diagnostic_composition_heatmap(df, args.output_dir, univariate_results, top_n=args.top_n_heatmaps)
    
    # Create slide diversity visualizations
    create_slide_diversity_histogram(slide_diversity, args.output_dir, univariate_results, top_n=50)
    create_slide_diversity_violin_plot(slide_diversity, args.output_dir)
    create_cluster_size_distribution_histogram(slide_diversity, args.output_dir)
    
    save_results(df, univariate_results, multivariate_results, crosstab_data, shap_results, slide_diversity, args.output_dir, args)

if __name__ == "__main__":
    main()
