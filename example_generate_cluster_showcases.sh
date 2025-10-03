#!/bin/bash
# Example: Generate cluster showcases for top diagnostically-associated clusters
#
# Prerequisites:
# 1. Run script 11 to sample tiles: 
#    python 11_diversified_cluster_sampling.py \
#        --projected-tiles tile_projection_results/projected_tiles.csv \
#        --tiles-base-dir output \
#        --output-dir cluster_samples \
#        --samples-per-cluster 50
#
# 2. Then run this analysis with cluster showcases

python 08_diagnosis_stats.py \
    --clustering-results global_clustering_results/final_clusters.csv \
    --output-dir diagnosis_stats_with_showcases \
    --univariate \
    --min-cluster-size-univariate 100 \
    --fisher-threshold 500 \
    --tiles-dir cluster_samples \
    --top-n-showcases 10

echo ""
echo "✅ Analysis complete!"
echo "📊 Check diagnosis_stats_with_showcases/cluster_showcases/ for A4 showcase images"
echo ""
echo "Statistical approach:"
echo "  • Fisher's exact test: clusters <500 tiles (exact, numerically stable)"
echo "  • Chi² test: clusters ≥500 tiles (robust for large samples)"
echo "  • Multiple testing correction: FDR (Benjamini-Hochberg)"
echo ""
echo "Each showcase includes:"
echo "  • Cluster ID and statistics"
echo "  • Diagnostic association (cancer/no_cancer enrichment)"
echo "  • Odds ratio and FDR p-value"
echo "  • Grid of representative tile images"
echo "  • High-resolution (300 DPI) A4 format for publication"

