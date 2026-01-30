#!/bin/bash
# C3PRO-MIL Installation Script
# Automated installation with dependency checking and environment setup

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Functions
print_header() {
    echo -e "\n${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}\n"
}

print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_info() {
    echo -e "${BLUE}ℹ${NC} $1"
}

# Check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Detect OS
detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        echo "linux"
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        echo "macos"
    elif [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "cygwin" ]]; then
        echo "windows"
    else
        echo "unknown"
    fi
}

# Check Python version
check_python() {
    print_header "Checking Python"
    
    if command_exists python3; then
        PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
        PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
        PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)
        
        if [ "$PYTHON_MAJOR" -ge 3 ] && [ "$PYTHON_MINOR" -ge 8 ]; then
            print_success "Python $PYTHON_VERSION found"
            PYTHON_CMD="python3"
            return 0
        else
            print_warning "Python $PYTHON_VERSION found, but 3.8+ required"
        fi
    fi
    
    if command_exists python; then
        PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}')
        PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
        PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)
        
        if [ "$PYTHON_MAJOR" -ge 3 ] && [ "$PYTHON_MINOR" -ge 8 ]; then
            print_success "Python $PYTHON_VERSION found"
            PYTHON_CMD="python"
            return 0
        fi
    fi
    
    print_error "Python 3.8+ not found. Please install Python first."
    return 1
}

# Check pip
check_pip() {
    print_header "Checking pip"
    
    if command_exists pip3; then
        PIP_CMD="pip3"
        print_success "pip3 found"
        return 0
    elif command_exists pip; then
        PIP_CMD="pip"
        print_success "pip found"
        return 0
    else
        print_error "pip not found"
        return 1
    fi
}

# Check git
check_git() {
    print_header "Checking git"
    
    if command_exists git; then
        GIT_VERSION=$(git --version | awk '{print $3}')
        print_success "git $GIT_VERSION found"
        return 0
    else
        print_warning "git not found (optional)"
        return 1
    fi
}

# Check GPU/CUDA
check_gpu() {
    print_header "Checking GPU/CUDA"
    
    if command_exists nvidia-smi; then
        GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)
        print_success "GPU detected: $GPU_INFO"
        
        if command_exists nvcc; then
            CUDA_VERSION=$(nvcc --version | grep release | awk '{print $5}' | cut -d, -f1)
            print_success "CUDA $CUDA_VERSION found"
        else
            print_warning "CUDA compiler (nvcc) not found"
        fi
    else
        print_info "No GPU detected (will use CPU)"
    fi
}

# Install C3PRO-MIL
install_c3pro() {
    print_header "Installing C3PRO-MIL"
    
    # Detect installation type
    echo "Select installation type:"
    echo "1) Minimal (core dependencies only)"
    echo "2) Complete (all features)"
    echo "3) Development (all + dev tools)"
    echo "4) Custom (choose features)"
    read -p "Enter choice [1-4]: " INSTALL_TYPE
    
    case $INSTALL_TYPE in
        1)
            print_info "Installing minimal configuration..."
            $PIP_CMD install -e .
            ;;
        2)
            print_info "Installing complete configuration..."
            $PIP_CMD install -e .[all]
            ;;
        3)
            print_info "Installing development configuration..."
            $PIP_CMD install -e .[dev]
            ;;
        4)
            echo "Available features:"
            echo "  - features (UNI2 feature extraction)"
            echo "  - clustering (KNN-Leiden, UMAP, HDBSCAN)"
            echo "  - analysis (statistical analysis, survival)"
            echo "  - visualization (heatmaps, plotting)"
            echo "  - gpu (GPU acceleration)"
            read -p "Enter features (comma-separated): " FEATURES
            print_info "Installing with features: $FEATURES"
            $PIP_CMD install -e .[$FEATURES]
            ;;
        *)
            print_error "Invalid choice"
            return 1
            ;;
    esac
    
    print_success "C3PRO-MIL installed successfully"
}

# Install GPU support
install_gpu_support() {
    print_header "GPU Acceleration Setup"
    
    if ! command_exists nvidia-smi; then
        print_info "No GPU detected, skipping GPU setup"
        return 0
    fi
    
    read -p "Install GPU acceleration packages? [y/N]: " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        print_info "Skipping GPU setup"
        return 0
    fi
    
    OS=$(detect_os)
    
    if [ "$OS" = "linux" ] || [ "$OS" = "macos" ]; then
        print_info "For GPU support, we recommend using conda:"
        echo "  conda create -n c3pro python=3.10"
        echo "  conda activate c3pro"
        echo "  conda install -c rapidsai -c conda-forge cuml=23.12 python=3.10 cudatoolkit=11.8"
        echo "  pip install -e ."
    fi
    
    print_info "For PyTorch CUDA support:"
    echo "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118"
}

# Verify installation
verify_installation() {
    print_header "Verifying Installation"
    
    # Test import
    if $PYTHON_CMD -c "import c3pro_mil; print(c3pro_mil.__version__)" >/dev/null 2>&1; then
        VERSION=$($PYTHON_CMD -c "import c3pro_mil; print(c3pro_mil.__version__)")
        print_success "C3PRO-MIL $VERSION imported successfully"
    else
        print_error "Failed to import C3PRO-MIL"
        return 1
    fi
    
    # Test CLI
    if command_exists c3pro-mil; then
        print_success "CLI command 'c3pro-mil' available"
    else
        print_warning "CLI command not found (may need to restart shell)"
    fi
    
    # Run dependency check
    if [ -f "scripts/check_dependencies.py" ]; then
        print_info "Running dependency check..."
        $PYTHON_CMD scripts/check_dependencies.py
    fi
}

# Setup QuPath
setup_qupath() {
    print_header "QuPath Setup"
    
    print_info "QuPath is required for preprocessing (cell detection, tiling)"
    
    if command_exists qupath; then
        QUPATH_PATH=$(which qupath)
        print_success "QuPath found at: $QUPATH_PATH"
        return 0
    fi
    
    OS=$(detect_os)
    
    case $OS in
        macos)
            if [ -d "/Applications/QuPath.app" ]; then
                print_success "QuPath found at: /Applications/QuPath.app"
            else
                print_warning "QuPath not found"
                print_info "Download from: https://qupath.github.io/"
                print_info "Install to: /Applications/QuPath.app"
            fi
            ;;
        linux)
            print_warning "QuPath not found"
            print_info "Download from: https://qupath.github.io/"
            print_info "Install to: /usr/local/QuPath"
            ;;
        windows)
            print_warning "QuPath not found"
            print_info "Download from: https://qupath.github.io/"
            print_info "Install to: C:\\QuPath"
            ;;
    esac
}

# Create example config
create_example_config() {
    print_header "Creating Example Configuration"
    
    read -p "Create example configuration file? [y/N]: " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        return 0
    fi
    
    read -p "Enter project name: " PROJECT_NAME
    read -p "Enter project root directory: " PROJECT_ROOT
    
    CONFIG_DIR="configs"
    mkdir -p "$CONFIG_DIR"
    
    CONFIG_FILE="$CONFIG_DIR/${PROJECT_NAME}_config.yaml"
    
    cat > "$CONFIG_FILE" << EOF
# C3PRO-MIL Configuration
# Generated: $(date +%Y-%m-%d)

project:
  name: "$PROJECT_NAME"
  root_dir: "$PROJECT_ROOT"
  qupath_project: "$PROJECT_ROOT/qupath_project/project.qpproj"

preprocessing:
  enabled: true
  qupath_path: "/Applications/QuPath.app"  # Adjust for your system
  qupath_version: "0.5.1"
  cell_detection:
    method: "stardist"
    model: "dsb2018_heavy_augment"
  tile_export:
    size: 224
    format: "jpg"

features:
  enabled: true
  model: "uni2"
  batch_size: 128
  device: "cuda"  # or "cpu"
  num_workers: 4

clustering:
  enabled: true
  method: "knn_leiden"
  knn_leiden:
    k_neighbors: 30
    resolution: 1.0
    mode: "global"

analysis:
  enabled: true
  diagnostic_stats:
    enabled: true
  spatial_scoring:
    enabled: true
  survival_analysis:
    enabled: false

visualization:
  enabled: true
  heatmaps:
    enabled: true
  cluster_sampling:
    enabled: true

logging:
  level: "INFO"
  log_file: "$PROJECT_ROOT/pipeline.log"
EOF
    
    print_success "Configuration created: $CONFIG_FILE"
}

# Main installation flow
main() {
    print_header "C3PRO-MIL Installation"
    echo "Computational Pathology Pipeline for Multiple Instance Learning"
    echo "Version: 1.0.0"
    echo ""
    
    OS=$(detect_os)
    print_info "Detected OS: $OS"
    echo ""
    
    # Step 1: Check prerequisites
    check_python || exit 1
    check_pip || exit 1
    check_git
    check_gpu
    
    # Step 2: Install C3PRO-MIL
    install_c3pro || exit 1
    
    # Step 3: GPU support (optional)
    install_gpu_support
    
    # Step 4: Verify installation
    verify_installation || exit 1
    
    # Step 5: QuPath setup
    setup_qupath
    
    # Step 6: Create example config
    create_example_config
    
    # Success message
    print_header "Installation Complete!"
    echo ""
    print_success "C3PRO-MIL is now installed and ready to use"
    echo ""
    echo "Next steps:"
    echo "  1. Review the configuration file in configs/"
    echo "  2. Read the user guide: docs/USER_GUIDE.md"
    echo "  3. Run the quick start: scripts/quick_start.sh"
    echo ""
    echo "Usage:"
    echo "  c3pro-mil --help"
    echo "  python3 main.py --config configs/your_config.yaml"
    echo ""
}

# Run main
main
