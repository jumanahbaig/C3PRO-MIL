#!/bin/bash

echo "🔧 Setting up Survival Analysis Environment"
echo "============================================="

# Install Python dependencies
echo "📦 Installing Python dependencies..."
pip install -r requirements_survival_analysis.txt

# Create output directory
echo "📁 Creating output directory..."
mkdir -p survival_analysis_results

# Check if clustering results exist
if [ -f "clustering_results.csv" ]; then
    echo "✅ Found clustering_results.csv"
else
    echo "⚠️  clustering_results.csv not found - you'll need to download from Lambda Labs"
fi

# Check if survival data exists
if [ -f "survival_data.csv" ]; then
    echo "✅ Found survival_data.csv"
else
    echo "⚠️  survival_data.csv not found - see example_survival_data.csv for format"
fi

echo ""
echo "📋 Next steps:"
echo "1. Download clustering results: scp -r -C -i ./output/clustering_results_phase1/trinsrv2_key ubuntu@150.136.38.66:~/clustering_results ./output/lambda_clustering_results/"
echo "2. Prepare your survival data in CSV format (see example_survival_data.csv)"
echo "3. Run analysis: python survival_clustering_analysis.py --clustering-results clustering_results.csv --survival-data survival_data.csv"
echo ""
echo "✅ Setup completed!" 