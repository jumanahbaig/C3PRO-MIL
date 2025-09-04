#!/bin/bash

# Grid Search for Optimal Clustering Parameters
# Searches over K neighbors and resolution values to maximize diagnostic separation
# CSS (Composite Significance Score) is now normalized by the number of clusters

PHASE1_DIR="$1"
OUTPUT_BASE_DIR="./output/grid_search_results"

if [ -z "$PHASE1_DIR" ]; then
    echo "Usage: $0 <phase1_dir>"
    echo "Example: $0 phase1_results"
    exit 1
fi

echo "Starting grid search for optimal clustering parameters..."
echo "Phase 1 directory: $PHASE1_DIR"
echo "Results will be saved in: $OUTPUT_BASE_DIR"
echo ""

# Create results directory
mkdir -p "$OUTPUT_BASE_DIR"

# Grid search parameters
K_VALUES=(25 35 40)
RESOLUTION_VALUES=(0.6 0.65 0.7)

# Results tracking
RESULTS_FILE="$OUTPUT_BASE_DIR/grid_search_results.csv"
echo "k_neighbors,resolution,composite_significance_score_normalized,max_odds_ratio_score,n_clusters,processing_time" > "$RESULTS_FILE"

BEST_CSS=0
BEST_MOR=1
BEST_K=40
BEST_RES=0.3

total_combinations=$((${#K_VALUES[@]} * ${#RESOLUTION_VALUES[@]}))
current_combo=0

echo "Testing $total_combinations parameter combinations..."
echo ""

for K in "${K_VALUES[@]}"; do
    for RES in "${RESOLUTION_VALUES[@]}"; do
        current_combo=$((current_combo + 1))
        
        echo "[$current_combo/$total_combinations] Testing K=$K, Resolution=$RES"
        
        # Create output directory for this combination
        OUTPUT_DIR="$OUTPUT_BASE_DIR/k${K}_res${RES}"
        
        # Create output directory first
        mkdir -p "$OUTPUT_DIR"
        
        # Run clustering
        python 06_KNNLeiden_clustering_global.py \
            --phase1-dir "$PHASE1_DIR" \
            --k-neighbors "$K" \
            --resolution "$RES" \
            --harmony \
            --output-dir "$OUTPUT_DIR" \
            --gpu-mode > "$OUTPUT_DIR/run.log" 2>&1
        
        # Check if command succeeded
        if [ $? -eq 0 ] && [ -f "$OUTPUT_DIR/run.log" ]; then
            # Extract optimization metrics from the log
            METRICS_LINE=$(grep "Optimization metrics:" "$OUTPUT_DIR/run.log" | tail -1)
            if [ ! -z "$METRICS_LINE" ]; then
                CSS=$(echo "$METRICS_LINE" | sed -n 's/.*CSS=\([0-9.]*\).*/\1/p')
                MOR=$(echo "$METRICS_LINE" | sed -n 's/.*MOR=\([0-9.]*\).*/\1/p')
                
                # Extract number of clusters and processing time
                N_CLUSTERS=$(grep "Global clusters found:" "$OUTPUT_DIR/run.log" | sed -n 's/.*found: \([0-9,]*\).*/\1/p' | tr -d ',')
                PROC_TIME=$(grep "Processing time:" "$OUTPUT_DIR/run.log" | sed -n 's/.*time: \([0-9.]*\).*/\1/p')
                
                # Validate extracted values
                if [ ! -z "$CSS" ] && [ ! -z "$MOR" ]; then
                    # Append to results file
                    echo "$K,$RES,$CSS,$MOR,$N_CLUSTERS,$PROC_TIME" >> "$RESULTS_FILE"
                    
                    # Track best results
                    if (( $(echo "$CSS > $BEST_CSS" | bc -l) )); then
                        BEST_CSS=$CSS
                        BEST_K=$K
                        BEST_RES=$RES
                        echo "  → New best CSS: $CSS (K=$K, Res=$RES)"
                    fi
                    
                    echo "  CSS=$CSS (normalized), MOR=$MOR, Clusters=$N_CLUSTERS, Time=${PROC_TIME}min"
                else
                    echo "  ERROR: Invalid metrics extracted"
                    echo "  Log excerpt: $(tail -5 "$OUTPUT_DIR/run.log")"
                    echo "$K,$RES,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR,PARSE_ERROR" >> "$RESULTS_FILE"
                fi
            else
                echo "  ERROR: Could not find metrics line in log"
                echo "  Log excerpt: $(tail -5 "$OUTPUT_DIR/run.log")"
                echo "$K,$RES,NO_METRICS,NO_METRICS,NO_METRICS,NO_METRICS" >> "$RESULTS_FILE"
            fi
        else
            echo "  ERROR: Command failed or no log file"
            if [ -f "$OUTPUT_DIR/run.log" ]; then
                echo "  Error details: $(tail -3 "$OUTPUT_DIR/run.log")"
            fi
            echo "$K,$RES,CMD_FAILED,CMD_FAILED,CMD_FAILED,CMD_FAILED" >> "$RESULTS_FILE"
        fi
        
        echo ""
    done
done

echo "Grid search completed!"
echo ""
echo "Best parameters found:"
echo "  K neighbors: $BEST_K"
echo "  Resolution: $BEST_RES"
echo "  Best CSS score: $BEST_CSS (normalized)"
echo ""
echo "Full results saved in: $RESULTS_FILE"
echo ""
echo "To run with optimal parameters:"
echo "python 06_KNNLeiden_clustering_global.py \\"
echo "    --phase1-dir $PHASE1_DIR \\"
echo "    --k-neighbors $BEST_K \\"
echo "    --resolution $BEST_RES \\"
echo "    --gpu-mode"
