#!/bin/bash
# C3PRO-MIL Environment Setup Script
# Configure environment variables and system settings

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

# Detect shell
detect_shell() {
    if [ -n "$BASH_VERSION" ]; then
        echo "bash"
    elif [ -n "$ZSH_VERSION" ]; then
        echo "zsh"
    else
        echo "unknown"
    fi
}

# Setup environment variables
setup_env_vars() {
    print_header "Setting up Environment Variables"
    
    SHELL_TYPE=$(detect_shell)
    
    if [ "$SHELL_TYPE" = "bash" ]; then
        RC_FILE="$HOME/.bashrc"
    elif [ "$SHELL_TYPE" = "zsh" ]; then
        RC_FILE="$HOME/.zshrc"
    else
        print_error "Unknown shell type"
        return 1
    fi
    
    print_info "Detected shell: $SHELL_TYPE"
    print_info "RC file: $RC_FILE"
    
    # Backup RC file
    if [ -f "$RC_FILE" ]; then
        cp "$RC_FILE" "${RC_FILE}.backup_$(date +%Y%m%d_%H%M%S)"
        print_success "Backed up $RC_FILE"
    fi
    
    # Add C3PRO-MIL environment variables
    cat >> "$RC_FILE" << 'EOF'

# C3PRO-MIL Environment Variables
export C3PRO_ROOT="$(pwd)"
export PYTHONPATH="${C3PRO_ROOT}/src:${PYTHONPATH}"

# GPU settings (optional)
export CUDA_VISIBLE_DEVICES=0  # Use first GPU
# export CUDA_VISIBLE_DEVICES=0,1  # Use multiple GPUs

# PyTorch settings
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# QuPath path (adjust for your system)
export QUPATH_PATH="/Applications/QuPath.app"  # macOS
# export QUPATH_PATH="/usr/local/QuPath"  # Linux

# Logging
export C3PRO_LOG_LEVEL="INFO"

EOF
    
    print_success "Environment variables added to $RC_FILE"
    print_warning "Run 'source $RC_FILE' to apply changes in current shell"
}

# Setup Python virtual environment
setup_venv() {
    print_header "Python Virtual Environment Setup"
    
    read -p "Create Python virtual environment? [y/N]: " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        return 0
    fi
    
    VENV_NAME="venv_c3pro"
    
    if [ -d "$VENV_NAME" ]; then
        print_warning "Virtual environment '$VENV_NAME' already exists"
        read -p "Recreate? [y/N]: " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            rm -rf "$VENV_NAME"
        else
            return 0
        fi
    fi
    
    print_info "Creating virtual environment: $VENV_NAME"
    python3 -m venv "$VENV_NAME"
    
    print_success "Virtual environment created"
    echo ""
    echo "To activate:"
    echo "  source $VENV_NAME/bin/activate"
    echo ""
    echo "To deactivate:"
    echo "  deactivate"
}

# Setup conda environment
setup_conda() {
    print_header "Conda Environment Setup"
    
    if ! command -v conda >/dev/null 2>&1; then
        print_warning "conda not found, skipping conda setup"
        return 0
    fi
    
    read -p "Create conda environment? [y/N]: " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        return 0
    fi
    
    CONDA_ENV="c3pro"
    
    if conda env list | grep -q "^$CONDA_ENV "; then
        print_warning "Conda environment '$CONDA_ENV' already exists"
        read -p "Recreate? [y/N]: " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            conda env remove -n "$CONDA_ENV"
        else
            return 0
        fi
    fi
    
    print_info "Creating conda environment: $CONDA_ENV"
    conda create -n "$CONDA_ENV" python=3.10 -y
    
    print_success "Conda environment created"
    echo ""
    echo "To activate:"
    echo "  conda activate $CONDA_ENV"
    echo ""
    echo "To install C3PRO-MIL:"
    echo "  pip install -e .[all]"
    echo ""
    echo "For GPU support (RAPIDS cuML):"
    echo "  conda install -c rapidsai -c conda-forge cuml=23.12 python=3.10 cudatoolkit=11.8"
}

# Setup directories
setup_directories() {
    print_header "Setting up Directory Structure"
    
    read -p "Enter project root directory [./my_project]: " PROJECT_ROOT
    PROJECT_ROOT=${PROJECT_ROOT:-./my_project}
    
    print_info "Creating directories in: $PROJECT_ROOT"
    
    mkdir -p "$PROJECT_ROOT"/{data/slides,output/{qupath_project,tiles,features,clusters,analysis,visualizations},configs,logs}
    
    print_success "Directory structure created:"
    tree -L 2 "$PROJECT_ROOT" 2>/dev/null || find "$PROJECT_ROOT" -maxdepth 2 -type d
}

# Setup GPU
setup_gpu() {
    print_header "GPU Configuration"
    
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        print_info "No GPU detected, skipping GPU setup"
        return 0
    fi
    
    print_info "GPU Information:"
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
    
    echo ""
    read -p "Configure GPU settings? [y/N]: " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        return 0
    fi
    
    echo "Select GPU configuration:"
    echo "1) Use first GPU (CUDA_VISIBLE_DEVICES=0)"
    echo "2) Use all GPUs"
    echo "3) Custom"
    read -p "Enter choice [1-3]: " GPU_CHOICE
    
    case $GPU_CHOICE in
        1)
            export CUDA_VISIBLE_DEVICES=0
            print_success "Configured to use GPU 0"
            ;;
        2)
            unset CUDA_VISIBLE_DEVICES
            print_success "Configured to use all GPUs"
            ;;
        3)
            read -p "Enter GPU indices (comma-separated, e.g., 0,1): " GPU_INDICES
            export CUDA_VISIBLE_DEVICES=$GPU_INDICES
            print_success "Configured to use GPUs: $GPU_INDICES"
            ;;
    esac
    
    # Test GPU
    print_info "Testing GPU access..."
    python3 -c "import torch; print(f'PyTorch CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')" 2>/dev/null || print_warning "PyTorch not installed"
}

# Setup logging
setup_logging() {
    print_header "Logging Configuration"
    
    LOG_DIR="logs"
    mkdir -p "$LOG_DIR"
    
    cat > "$LOG_DIR/logging_config.yaml" << 'EOF'
version: 1
disable_existing_loggers: false

formatters:
  standard:
    format: '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    datefmt: '%Y-%m-%d %H:%M:%S'
  detailed:
    format: '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'

handlers:
  console:
    class: logging.StreamHandler
    level: INFO
    formatter: standard
    stream: ext://sys.stdout
  
  file:
    class: logging.handlers.RotatingFileHandler
    level: DEBUG
    formatter: detailed
    filename: logs/c3pro_mil.log
    maxBytes: 10485760  # 10MB
    backupCount: 5

loggers:
  c3pro_mil:
    level: DEBUG
    handlers: [console, file]
    propagate: false

root:
  level: INFO
  handlers: [console, file]
EOF
    
    print_success "Logging configuration created: $LOG_DIR/logging_config.yaml"
}

# Print environment info
print_env_info() {
    print_header "Environment Information"
    
    echo "System:"
    echo "  OS: $(uname -s)"
    echo "  Kernel: $(uname -r)"
    echo "  Architecture: $(uname -m)"
    echo ""
    
    echo "Python:"
    python3 --version 2>/dev/null || echo "  Not found"
    echo "  Location: $(which python3 2>/dev/null || echo 'Not found')"
    echo ""
    
    echo "pip:"
    pip3 --version 2>/dev/null || echo "  Not found"
    echo ""
    
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "GPU:"
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1
        echo ""
    fi
    
    if [ -n "$CONDA_DEFAULT_ENV" ]; then
        echo "Conda Environment: $CONDA_DEFAULT_ENV"
        echo ""
    fi
    
    if [ -n "$VIRTUAL_ENV" ]; then
        echo "Virtual Environment: $VIRTUAL_ENV"
        echo ""
    fi
}

# Main setup flow
main() {
    print_header "C3PRO-MIL Environment Setup"
    
    # Print current environment
    print_env_info
    
    # Setup options
    echo "Select setup options:"
    echo "1) Complete setup (all options)"
    echo "2) Environment variables only"
    echo "3) Virtual environment only"
    echo "4) Directories only"
    echo "5) Custom"
    read -p "Enter choice [1-5]: " SETUP_CHOICE
    
    case $SETUP_CHOICE in
        1)
            setup_env_vars
            setup_venv
            setup_conda
            setup_directories
            setup_gpu
            setup_logging
            ;;
        2)
            setup_env_vars
            ;;
        3)
            setup_venv
            setup_conda
            ;;
        4)
            setup_directories
            ;;
        5)
            read -p "Setup environment variables? [y/N]: " -n 1 -r && echo && [[ $REPLY =~ ^[Yy]$ ]] && setup_env_vars
            read -p "Setup virtual environment? [y/N]: " -n 1 -r && echo && [[ $REPLY =~ ^[Yy]$ ]] && setup_venv
            read -p "Setup conda environment? [y/N]: " -n 1 -r && echo && [[ $REPLY =~ ^[Yy]$ ]] && setup_conda
            read -p "Setup directories? [y/N]: " -n 1 -r && echo && [[ $REPLY =~ ^[Yy]$ ]] && setup_directories
            read -p "Setup GPU? [y/N]: " -n 1 -r && echo && [[ $REPLY =~ ^[Yy]$ ]] && setup_gpu
            read -p "Setup logging? [y/N]: " -n 1 -r && echo && [[ $REPLY =~ ^[Yy]$ ]] && setup_logging
            ;;
    esac
    
    print_header "Setup Complete!"
    print_success "Environment configured successfully"
    echo ""
    echo "Next steps:"
    echo "  1. Restart your terminal or run: source ~/.bashrc (or ~/.zshrc)"
    echo "  2. Activate your environment (venv or conda)"
    echo "  3. Install C3PRO-MIL: pip install -e .[all]"
    echo "  4. Verify installation: c3pro-mil --version"
}

main
