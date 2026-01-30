#!/bin/bash
# C3PRO-MIL Quick Start Script
# Run a complete example pipeline with test data

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_header() {
    echo -e "\n${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}\n"
}

print_success() { echo -e "${GREEN}✓${NC} $1"; }
print_warning() { echo -e "${YELLOW}⚠${NC} $1"; }
print_error() { echo -e "${RED}✗${NC} $1"; }
print_info() { echo -e "${BLUE}ℹ${NC} $1"; }

# Check if C3PRO-MIL is installed
check_installation() {
    print_header "Checking Installation"
    
    if python3 -c "import c3pro_mil" 2>/dev/null; then
        VERSION=$(python3 -c "import c3pro_mil; print(c3pro_mil.__version__)")
        print_success "C3PRO-MIL $VERSION installed"
    else
        print_error "C3PRO-MIL not installed"
        print_info "Run: scripts/install.sh"
        exit 1
    fi
}

# Create example project structure
create_example_project() {
    print_header "Creating Example Project"
    
    PROJECT_DIR="example_project"
    
    if [ -d "$PROJECT_DIR" ]; then
        print_warning "Project directory exists: $PROJECT_DIR"
        read -p "Remove and recreate? [y/N]: " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            rm -rf "$PROJECT_DIR"
        else
            print_info "Using existing project directory"
            return 0
        fi
    fi
    
    print_info "Creating project structure..."
    mkdir -p "$PROJECT_DIR"/{data/slides,output/{tiles,features,clusters,analysis,visualizations},configs,logs}
    
    print_success "Project structure created: $PROJECT_DIR"
}

# Create example configuration
create_example_config() {
    print_header "Creating Configuration"
    
    CONFIG_FILE="example_project/configs/quick_start_config.yaml"
    
    cat > "$CONFIG_FILE" << EOF
# C3PRO-MIL Quick Start Configuration
# This is an example configuration for testing the pipeline

project:
  name: "QuickStart_Example"
  root_dir: "$(pwd)/example_project"
  qupath_project: "$(pwd)/example_project/output/qupath_project/project.qpproj"

preprocessing:
  enabled: false  # Requires QuPath and WSI files
  qupath_path: "/Applications/QuPath.app"
  qupath_version: "0.5.1"

features:
  enabled: false  # Requires tile images
  model: "uni2"
  batch_size: 64
  device: "cpu"  # Use CPU for quick start

clustering:
  enabled: true   # Will use example features if available
  method: "kmeans"  # Fastest method for demo
  kmeans:
    n_clusters: 10
    n_components_umap: 3
    random_state: 42

analysis:
  enabled: true
  diagnostic_stats:
    enabled: true
  spatial_scoring:
    enabled: false  # Requires coordinate data
  survival_analysis:
    enabled: false  # Requires clinical data

visualization:
  enabled: false  # Requires WSI files

logging:
  level: "INFO"
  log_file: "$(pwd)/example_project/logs/quick_start.log"
EOF
    
    print_success "Configuration created: $CONFIG_FILE"
}

# Generate example data
generate_example_data() {
    print_header "Generating Example Data"
    
    print_info "Creating synthetic feature data for demonstration..."
    
    python3 << 'PYTHON_SCRIPT'
import numpy as np
import pandas as pd
from pathlib import Path

# Create output directories
output_dir = Path("example_project/output")
features_dir = output_dir / "features"
features_dir.mkdir(parents=True, exist_ok=True)

# Generate synthetic features (1000 cells, 1536 dimensions like UNI2)
print("Generating synthetic features (1000 cells x 1536 dims)...")
n_cells = 1000
n_features = 1536

# Create 3 clusters with different characteristics
cluster_1 = np.random.randn(300, n_features) * 0.5
cluster_2 = np.random.randn(400, n_features) * 0.5 + 2.0
cluster_3 = np.random.randn(300, n_features) * 0.5 - 1.5

features = np.vstack([cluster_1, cluster_2, cluster_3]).astype(np.float32)

# Add some noise
features += np.random.randn(*features.shape) * 0.1

# Create file paths
file_paths = [f"cell_{i:05d}.jpg" for i in range(n_cells)]

# Create metadata
metadata = {
    'n_cells': n_cells,
    'n_features': n_features,
    'model': 'synthetic',
    'description': 'Synthetic data for quick start demo'
}

# Save as NPZ file
output_file = features_dir / "example_features.npz"
np.savez(
    output_file,
    features=features,
    file_paths=np.array(file_paths),
    metadata=metadata
)

print(f"✓ Features saved: {output_file}")
print(f"  Shape: {features.shape}")
print(f"  Size: {output_file.stat().st_size / 1024:.1f} KB")

# Create example metadata CSV
metadata_file = features_dir / "example_metadata.csv"
metadata_df = pd.DataFrame({
    'cell_id': [f"cell_{i:05d}" for i in range(n_cells)],
    'slide_id': np.random.choice(['slide_A', 'slide_B', 'slide_C'], n_cells),
    'diagnosis': np.random.choice(['PDAC', 'Normal'], n_cells, p=[0.7, 0.3]),
    'x': np.random.randint(0, 50000, n_cells),
    'y': np.random.randint(0, 50000, n_cells)
})
metadata_df.to_csv(metadata_file, index=False)
print(f"✓ Metadata saved: {metadata_file}")

print("\nExample data generation complete!")
PYTHON_SCRIPT
    
    print_success "Example data generated"
}

# Run example pipeline
run_example_pipeline() {
    print_header "Running Example Pipeline"
    
    CONFIG_FILE="example_project/configs/quick_start_config.yaml"
    
    print_info "Starting pipeline..."
    echo ""
    
    # Run clustering on example data
    python3 << PYTHON_SCRIPT
import sys
sys.path.insert(0, 'src')

from c3pro_mil.pipeline.clustering import KMeansClustering
import numpy as np
from pathlib import Path

print("Loading example features...")
features_file = Path("example_project/output/features/example_features.npz")
data = np.load(features_file, allow_pickle=True)
features = data['features']
print(f"  Features shape: {features.shape}")

print("\nRunning K-means clustering (k=10)...")
clustering = KMeansClustering(
    n_clusters=10,
    n_components_umap=3,
    random_state=42
)

output_dir = Path("example_project/output/clusters")
output_dir.mkdir(parents=True, exist_ok=True)

try:
    results = clustering.fit_predict(
        features=str(features_file),
        output_dir=str(output_dir)
    )
    
    print("\n✓ Clustering complete!")
    print(f"  Cluster labels shape: {results['cluster_labels'].shape}")
    print(f"  Number of clusters: {len(set(results['cluster_labels']))}")
    print(f"  Output directory: {output_dir}")
    
    # List output files
    print("\nOutput files:")
    for f in sorted(output_dir.glob("*")):
        print(f"  - {f.name}")
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    sys.exit(1)
PYTHON_SCRIPT
    
    if [ $? -eq 0 ]; then
        print_success "Pipeline completed successfully!"
    else
        print_error "Pipeline failed"
        exit 1
    fi
}

# Show results
show_results() {
    print_header "Results"
    
    OUTPUT_DIR="example_project/output/clusters"
    
    if [ -d "$OUTPUT_DIR" ]; then
        echo "Output files created:"
        ls -lh "$OUTPUT_DIR" | tail -n +2 | awk '{print "  " $9 " (" $5 ")"}'
        echo ""
        
        # Check for CSV files
        if ls "$OUTPUT_DIR"/*.csv >/dev/null 2>&1; then
            print_info "Cluster results:"
            CSV_FILE=$(ls "$OUTPUT_DIR"/*.csv | head -1)
            echo "  First few lines of $CSV_FILE:"
            head -5 "$CSV_FILE" | sed 's/^/    /'
        fi
        
        # Check for plots
        if ls "$OUTPUT_DIR"/*.png >/dev/null 2>&1 || ls "$OUTPUT_DIR"/*.html >/dev/null 2>&1; then
            echo ""
            print_info "Visualizations created:"
            ls "$OUTPUT_DIR"/*.png "$OUTPUT_DIR"/*.html 2>/dev/null | sed 's/^/    /'
        fi
    fi
}

# Cleanup
cleanup() {
    print_header "Cleanup"
    
    read -p "Remove example project? [y/N]: " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf example_project
        print_success "Example project removed"
    else
        print_info "Example project kept: example_project/"
    fi
}

# Main
main() {
    print_header "C3PRO-MIL Quick Start"
    echo "This script will:"
    echo "  1. Check installation"
    echo "  2. Create example project"
    echo "  3. Generate synthetic data"
    echo "  4. Run clustering pipeline"
    echo "  5. Show results"
    echo ""
    
    read -p "Continue? [Y/n]: " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Nn]$ ]]; then
        exit 0
    fi
    
    # Run steps
    check_installation
    create_example_project
    create_example_config
    generate_example_data
    run_example_pipeline
    show_results
    
    # Success message
    print_header "Quick Start Complete!"
    print_success "Example pipeline executed successfully"
    echo ""
    echo "Next steps:"
    echo "  1. Explore output files in: example_project/output/clusters/"
    echo "  2. Review the configuration: example_project/configs/quick_start_config.yaml"
    echo "  3. Read the user guide: docs/USER_GUIDE.md"
    echo "  4. Try with your own data!"
    echo ""
    
    cleanup
}

main
