#!/usr/bin/env python3
"""
Survival and Clustering Analysis Script
Comprehensive statistical analysis of clustering results with survival data

Usage:
    python survival_clustering_analysis.py --clustering-results clustering_results.csv --survival-data survival_data.csv

Features:
    - Cluster proportions per diagnosis
    - Chi-square tests for cluster-diagnosis associations
    - Log-rank tests for survival analysis
    - Kaplan-Meier survival curves by cluster
    - Comprehensive statistical reporting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, fisher_exact
from lifelines import KaplanMeierFitter, logrank_test, CoxPHFitter
from lifelines.plotting import plot_lifetimes
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data(clustering_file, survival_file):
    """Load and prepare clustering and survival data"""
    print("📂 Loading clustering results...")
    clustering_df = pd.read_csv(clustering_file)
    
    print("📂 Loading survival data...")
    survival_df = pd.read_csv(survival_file)
    
    # Display data structure
    print(f"\n📊 Clustering data shape: {clustering_df.shape}")
    print(f"   Columns: {list(clustering_df.columns)}")
    print(f"   Unique slides: {clustering_df['slide_name'].nunique()}")
    print(f"   Total cells: {len(clustering_df):,}")
    print(f"   Unique clusters: {clustering_df['cluster'].nunique()}")
    
    print(f"\n📊 Survival data shape: {survival_df.shape}")
    print(f"   Columns: {list(survival_df.columns)}")
    
    # Extract case ID from slide names for matching
    clustering_df['case_id'] = clustering_df['slide_name'].str.extract(r'(\d+HI\d+)', expand=False)
    
    # Match with survival data
    print("\n🔗 Matching with survival data...")
    
    # Display matching statistics
    clustering_cases = set(clustering_df['case_id'].dropna())
    survival_cases = set(survival_df.iloc[:, 0])  # Assume first column is case ID
    
    matched_cases = clustering_cases.intersection(survival_cases)
    print(f"   Clustering cases: {len(clustering_cases)}")
    print(f"   Survival cases: {len(survival_cases)}")
    print(f"   Matched cases: {len(matched_cases)}")
    
    return clustering_df, survival_df, matched_cases

def calculate_cluster_proportions(clustering_df):
    """Calculate cluster proportions per slide/case"""
    print("\n📊 Calculating cluster proportions per case...")
    
    # Group by case and cluster
    cluster_counts = clustering_df.groupby(['case_id', 'cluster']).size().reset_index(name='cell_count')
    
    # Calculate total cells per case
    total_cells = clustering_df.groupby('case_id').size().reset_index(name='total_cells')
    
    # Merge and calculate proportions
    cluster_proportions = cluster_counts.merge(total_cells, on='case_id')
    cluster_proportions['proportion'] = cluster_proportions['cell_count'] / cluster_proportions['total_cells']
    
    # Pivot to get clusters as columns
    proportions_wide = cluster_proportions.pivot(index='case_id', columns='cluster', values='proportion').fillna(0)
    
    # Add diagnostic information
    case_diagnostics = clustering_df.groupby('case_id')['diagnostic'].first().reset_index()
    proportions_wide = proportions_wide.merge(case_diagnostics, on='case_id')
    
    print(f"   ✅ Calculated proportions for {len(proportions_wide)} cases")
    print(f"   ✅ {len(proportions_wide.columns)-2} clusters analyzed")
    
    return proportions_wide

def perform_chi_square_analysis(proportions_df):
    """Perform chi-square tests for cluster-diagnosis associations"""
    print("\n🔬 Performing Chi-square Analysis...")
    
    results = []
    
    # Get cluster columns (exclude case_id and diagnostic)
    cluster_cols = [col for col in proportions_df.columns if col not in ['case_id', 'diagnostic']]
    
    print(f"   Analyzing {len(cluster_cols)} clusters...")
    
    for cluster in cluster_cols:
        # Create contingency table
        # High vs Low proportion (median split)
        median_prop = proportions_df[cluster].median()
        proportions_df[f'{cluster}_high'] = proportions_df[cluster] > median_prop
        
        # Contingency table: Diagnosis vs High/Low cluster proportion
        contingency = pd.crosstab(proportions_df['diagnostic'], proportions_df[f'{cluster}_high'])
        
        # Chi-square test
        chi2, p_value, dof, expected = chi2_contingency(contingency)
        
        # Effect size (Cramer's V)
        n = contingency.sum().sum()
        cramers_v = np.sqrt(chi2 / (n * (min(contingency.shape) - 1)))
        
        results.append({
            'cluster': cluster,
            'chi2_statistic': chi2,
            'p_value': p_value,
            'cramers_v': cramers_v,
            'median_proportion': median_prop,
            'significant': p_value < 0.05
        })
        
        print(f"   Cluster {cluster}: χ² = {chi2:.3f}, p = {p_value:.3f}, Cramer's V = {cramers_v:.3f}")
    
    results_df = pd.DataFrame(results)
    
    # Multiple testing correction (Bonferroni)
    results_df['p_value_bonferroni'] = results_df['p_value'] * len(results_df)
    results_df['significant_bonferroni'] = results_df['p_value_bonferroni'] < 0.05
    
    print(f"\n   ✅ Significant associations (p < 0.05): {results_df['significant'].sum()}")
    print(f"   ✅ Significant after Bonferroni correction: {results_df['significant_bonferroni'].sum()}")
    
    return results_df

def perform_survival_analysis(proportions_df, survival_df, results_dir):
    """Perform survival analysis by cluster proportions"""
    print("\n⏱️ Performing Survival Analysis...")
    
    # Merge survival data
    survival_cols = survival_df.columns.tolist()
    case_col = survival_cols[0]  # Assume first column is case ID
    
    # Rename for consistency
    survival_df = survival_df.rename(columns={case_col: 'case_id'})
    
    # Merge with proportions
    survival_merged = proportions_df.merge(survival_df, on='case_id', how='inner')
    
    print(f"   📊 Cases with survival data: {len(survival_merged)}")
    
    # Identify survival columns (look for common patterns)
    survival_time_col = None
    survival_event_col = None
    
    for col in survival_merged.columns:
        if any(keyword in col.lower() for keyword in ['time', 'days', 'months', 'survival']):
            survival_time_col = col
        elif any(keyword in col.lower() for keyword in ['event', 'death', 'dod', 'status']):
            survival_event_col = col
    
    if survival_time_col is None or survival_event_col is None:
        print("   ❌ Could not identify survival time and event columns")
        print(f"   Available columns: {list(survival_merged.columns)}")
        return None
    
    print(f"   ✅ Using survival time: {survival_time_col}")
    print(f"   ✅ Using survival event: {survival_event_col}")
    
    # Get cluster columns
    cluster_cols = [col for col in survival_merged.columns if str(col).isdigit()]
    
    survival_results = []
    
    for cluster in cluster_cols:
        print(f"\n   🔍 Analyzing Cluster {cluster}...")
        
        # Median split for survival analysis
        median_prop = survival_merged[cluster].median()
        survival_merged[f'cluster_{cluster}_high'] = survival_merged[cluster] > median_prop
        
        # Create survival groups
        high_group = survival_merged[survival_merged[f'cluster_{cluster}_high']]
        low_group = survival_merged[~survival_merged[f'cluster_{cluster}_high']]
        
        if len(high_group) == 0 or len(low_group) == 0:
            print(f"      ⚠️ Skipping cluster {cluster} (empty groups)")
            continue
        
        # Log-rank test
        try:
            logrank_result = logrank_test(
                high_group[survival_time_col], 
                low_group[survival_time_col],
                high_group[survival_event_col], 
                low_group[survival_event_col]
            )
            
            survival_results.append({
                'cluster': cluster,
                'logrank_statistic': logrank_result.test_statistic,
                'p_value': logrank_result.p_value,
                'high_group_median': high_group[survival_time_col].median(),
                'low_group_median': low_group[survival_time_col].median(),
                'high_group_n': len(high_group),
                'low_group_n': len(low_group),
                'significant': logrank_result.p_value < 0.05
            })
            
            print(f"      Log-rank p = {logrank_result.p_value:.3f}")
            print(f"      High group median survival: {high_group[survival_time_col].median():.1f}")
            print(f"      Low group median survival: {low_group[survival_time_col].median():.1f}")
            
            # Create Kaplan-Meier curves
            create_kaplan_meier_plot(high_group, low_group, survival_time_col, 
                                   survival_event_col, cluster, results_dir)
            
        except Exception as e:
            print(f"      ❌ Error in survival analysis for cluster {cluster}: {e}")
            continue
    
    survival_results_df = pd.DataFrame(survival_results)
    
    if len(survival_results_df) > 0:
        # Multiple testing correction
        survival_results_df['p_value_bonferroni'] = survival_results_df['p_value'] * len(survival_results_df)
        survival_results_df['significant_bonferroni'] = survival_results_df['p_value_bonferroni'] < 0.05
        
        print(f"\n   ✅ Significant survival associations (p < 0.05): {survival_results_df['significant'].sum()}")
        print(f"   ✅ Significant after Bonferroni correction: {survival_results_df['significant_bonferroni'].sum()}")
    
    return survival_results_df, survival_merged

def create_kaplan_meier_plot(high_group, low_group, time_col, event_col, cluster, results_dir):
    """Create Kaplan-Meier survival curves"""
    
    plt.figure(figsize=(10, 6))
    
    # High proportion group
    kmf_high = KaplanMeierFitter()
    kmf_high.fit(high_group[time_col], high_group[event_col], label=f'High Cluster {cluster} (n={len(high_group)})')
    kmf_high.plot()
    
    # Low proportion group
    kmf_low = KaplanMeierFitter()
    kmf_low.fit(low_group[time_col], low_group[event_col], label=f'Low Cluster {cluster} (n={len(low_group)})')
    kmf_low.plot()
    
    plt.title(f'Kaplan-Meier Survival Curves - Cluster {cluster}')
    plt.xlabel('Time (days)')
    plt.ylabel('Survival Probability')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save plot
    plt.savefig(Path(results_dir) / f'kaplan_meier_cluster_{cluster}.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_comprehensive_visualizations(proportions_df, chi_square_results, results_dir):
    """Create comprehensive visualizations"""
    print("\n🎨 Creating visualizations...")
    
    results_path = Path(results_dir)
    results_path.mkdir(exist_ok=True)
    
    # 1. Cluster proportion heatmap by diagnosis
    cluster_cols = [col for col in proportions_df.columns if str(col).isdigit()]
    
    plt.figure(figsize=(15, 8))
    
    # Calculate mean proportions by diagnosis
    heatmap_data = proportions_df.groupby('diagnostic')[cluster_cols].mean()
    
    sns.heatmap(heatmap_data.T, annot=True, fmt='.3f', cmap='RdYlBu_r', 
                cbar_kws={'label': 'Mean Proportion'})
    plt.title('Cluster Proportions by Diagnosis')
    plt.xlabel('Diagnosis')
    plt.ylabel('Cluster')
    plt.tight_layout()
    plt.savefig(results_path / 'cluster_proportions_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Chi-square results
    plt.figure(figsize=(12, 8))
    
    # Sort by p-value
    chi_square_sorted = chi_square_results.sort_values('p_value')
    
    # Create bar plot
    bars = plt.bar(range(len(chi_square_sorted)), -np.log10(chi_square_sorted['p_value']), 
                   color=['red' if sig else 'gray' for sig in chi_square_sorted['significant']])
    
    plt.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
    plt.xlabel('Cluster')
    plt.ylabel('-log10(p-value)')
    plt.title('Chi-square Test Results: Cluster-Diagnosis Association')
    plt.xticks(range(len(chi_square_sorted)), chi_square_sorted['cluster'], rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_path / 'chi_square_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Cluster distribution by diagnosis
    plt.figure(figsize=(15, 6))
    
    for i, cluster in enumerate(cluster_cols[:6]):  # Show first 6 clusters
        plt.subplot(2, 3, i+1)
        
        for diagnosis in proportions_df['diagnostic'].unique():
            data = proportions_df[proportions_df['diagnostic'] == diagnosis][cluster]
            plt.hist(data, alpha=0.7, label=diagnosis, bins=20)
        
        plt.xlabel(f'Cluster {cluster} Proportion')
        plt.ylabel('Frequency')
        plt.title(f'Cluster {cluster}')
        plt.legend()
    
    plt.tight_layout()
    plt.savefig(results_path / 'cluster_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Visualizations saved to {results_path}")

def save_comprehensive_results(proportions_df, chi_square_results, survival_results, results_dir):
    """Save all analysis results"""
    print("\n💾 Saving comprehensive results...")
    
    results_path = Path(results_dir)
    results_path.mkdir(exist_ok=True)
    
    # Save cluster proportions
    proportions_df.to_csv(results_path / 'cluster_proportions_by_case.csv', index=False)
    
    # Save chi-square results
    chi_square_results.to_csv(results_path / 'chi_square_analysis_results.csv', index=False)
    
    # Save survival results
    if survival_results is not None:
        survival_results.to_csv(results_path / 'survival_analysis_results.csv', index=False)
    
    # Create summary report
    summary = {
        'analysis_date': pd.Timestamp.now().isoformat(),
        'total_cases': len(proportions_df),
        'total_clusters': len([col for col in proportions_df.columns if str(col).isdigit()]),
        'diagnoses': proportions_df['diagnostic'].unique().tolist(),
        'significant_chi_square': int(chi_square_results['significant'].sum()),
        'significant_survival': int(survival_results['significant'].sum()) if survival_results is not None else 0,
        'files_generated': [
            'cluster_proportions_by_case.csv',
            'chi_square_analysis_results.csv',
            'survival_analysis_results.csv',
            'cluster_proportions_heatmap.png',
            'chi_square_results.png',
            'cluster_distributions.png'
        ]
    }
    
    import json
    with open(results_path / 'analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"   ✅ Results saved to {results_path}")
    print(f"   📊 {summary['significant_chi_square']} significant cluster-diagnosis associations")
    print(f"   📊 {summary['significant_survival']} significant survival associations")

def main():
    parser = argparse.ArgumentParser(description="Survival and Clustering Analysis")
    parser.add_argument('--clustering-results', required=True, help='Path to clustering results CSV')
    parser.add_argument('--survival-data', required=True, help='Path to survival data CSV')
    parser.add_argument('--output-dir', default='survival_analysis_results', help='Output directory')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🔬 SURVIVAL AND CLUSTERING ANALYSIS")
    print("="*70)
    print(f"Clustering results: {args.clustering_results}")
    print(f"Survival data: {args.survival_data}")
    print(f"Output directory: {args.output_dir}")
    print("="*70)
    
    # Load data
    clustering_df, survival_df, matched_cases = load_and_prepare_data(
        args.clustering_results, args.survival_data)
    
    # Calculate cluster proportions
    proportions_df = calculate_cluster_proportions(clustering_df)
    
    # Perform chi-square analysis
    chi_square_results = perform_chi_square_analysis(proportions_df)
    
    # Perform survival analysis
    survival_results = None
    if len(matched_cases) > 0:
        survival_results, survival_merged = perform_survival_analysis(
            proportions_df, survival_df, args.output_dir)
    else:
        print("⚠️ No matched cases for survival analysis")
    
    # Create visualizations
    create_comprehensive_visualizations(proportions_df, chi_square_results, args.output_dir)
    
    # Save results
    save_comprehensive_results(proportions_df, chi_square_results, survival_results, args.output_dir)
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*70)

if __name__ == "__main__":
    main() 