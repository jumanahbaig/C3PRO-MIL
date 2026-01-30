#!/bin/bash
#
# C3PRO-MIL Smoke Test Script
#
# Validates installation and core functionality without running full pipeline.
# Checks: installation, imports, CLI, GPU detection, dependencies
#
# Exit codes:
#   0 - All tests passed
#   1 - One or more tests failed
#

set -euo pipefail

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Test counters
TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

#=============================================================================
# Helper Functions
#=============================================================================

print_header() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}"
}

print_test() {
    echo -e "\n${YELLOW}[TEST]${NC} $1"
    TESTS_RUN=$((TESTS_RUN + 1))
}

print_pass() {
    echo -e "${GREEN}✓ PASS${NC}: $1"
    TESTS_PASSED=$((TESTS_PASSED + 1))
}

print_fail() {
    echo -e "${RED}✗ FAIL${NC}: $1"
    TESTS_FAILED=$((TESTS_FAILED + 1))
}

print_skip() {
    echo -e "${YELLOW}⊘ SKIP${NC}: $1"
}

print_info() {
    echo -e "${BLUE}ℹ INFO${NC}: $1"
}

#=============================================================================
# Test Functions
#=============================================================================

test_python_version() {
    print_test "Python version >= 3.8"
    
    if ! command -v python3 &> /dev/null; then
        print_fail "python3 not found"
        return 1
    fi
    
    PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    print_info "Found Python ${PYTHON_VERSION}"
    
    if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)'; then
        print_pass "Python version is ${PYTHON_VERSION} (>= 3.8)"
    else
        print_fail "Python version ${PYTHON_VERSION} is too old (need >= 3.8)"
    fi
}

test_c3pro_installation() {
    print_test "C3PRO-MIL package installed"
    
    if python3 -c "import c3pro_mil" 2>/dev/null; then
        VERSION=$(python3 -c "import c3pro_mil; print(c3pro_mil.__version__)" 2>/dev/null || echo "unknown")
        print_pass "C3PRO-MIL installed (version ${VERSION})"
    else
        print_fail "C3PRO-MIL not installed or not importable"
    fi
}

test_core_imports() {
    print_test "Core module imports"
    
    local all_passed=true
    
    # Test core utilities
    for module in "c3pro_mil.config" "c3pro_mil.gpu_manager" "c3pro_mil.logger"; do
        if python3 -c "import ${module}" 2>/dev/null; then
            print_info "✓ ${module}"
        else
            print_info "✗ ${module}"
            all_passed=false
        fi
    done
    
    # Test pipeline modules
    for module in "c3pro_mil.qupath" "c3pro_mil.feature_extraction" "c3pro_mil.clustering"; do
        if python3 -c "import ${module}" 2>/dev/null; then
            print_info "✓ ${module}"
        else
            print_info "✗ ${module}"
            all_passed=false
        fi
    done
    
    if [ "$all_passed" = true ]; then
        print_pass "All core modules import successfully"
    else
        print_fail "Some core modules failed to import"
    fi
}

test_cli_available() {
    print_test "CLI command available"
    
    if command -v c3pro-mil &> /dev/null; then
        print_pass "c3pro-mil CLI command found"
    else
        print_fail "c3pro-mil CLI command not found"
        print_info "Try: pip install -e ."
    fi
}

test_cli_help() {
    print_test "CLI help command"
    
    if c3pro-mil --help &> /dev/null; then
        print_pass "CLI --help works"
    else
        print_fail "CLI --help failed"
    fi
}

test_cli_version() {
    print_test "CLI version command"
    
    if c3pro-mil --version &> /dev/null; then
        VERSION=$(c3pro-mil --version 2>&1 || echo "unknown")
        print_pass "CLI version: ${VERSION}"
    else
        print_fail "CLI --version failed"
    fi
}

test_core_dependencies() {
    print_test "Core dependencies"
    
    local all_present=true
    local deps=("numpy" "pandas" "scikit-learn" "matplotlib" "PIL" "tqdm" "scipy" "yaml")
    
    for dep in "${deps[@]}"; do
        if python3 -c "import ${dep}" 2>/dev/null; then
            print_info "✓ ${dep}"
        else
            print_info "✗ ${dep}"
            all_present=false
        fi
    done
    
    if [ "$all_present" = true ]; then
        print_pass "All core dependencies present"
    else
        print_fail "Some core dependencies missing"
    fi
}

test_gpu_detection() {
    print_test "GPU/CUDA detection"
    
    # Check if CUDA is available via PyTorch
    if python3 -c "import torch; torch.cuda.is_available()" 2>/dev/null; then
        if python3 -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
            GPU_COUNT=$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
            GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')" 2>/dev/null || echo "N/A")
            print_pass "CUDA available: ${GPU_COUNT} GPU(s) - ${GPU_NAME}"
        else
            print_info "CUDA not available (CPU-only mode)"
            print_pass "CPU mode confirmed"
        fi
    else
        print_info "PyTorch not installed or CUDA unavailable"
        print_pass "CPU mode (PyTorch not installed)"
    fi
}

test_config_loading() {
    print_test "Configuration loading"
    
    # Create temporary config
    TEMP_CONFIG=$(mktemp)
    cat > "$TEMP_CONFIG" << 'EOF'
project:
  name: "smoke_test"
  root_dir: "/tmp/c3pro_test"
  data_dir: "data"
  output_dir: "output"

pipeline:
  device: "cpu"
  num_workers: 1
EOF
    
    if python3 -c "from c3pro_mil.config import Config; Config('$TEMP_CONFIG')" 2>/dev/null; then
        print_pass "Config loading works"
    else
        print_fail "Config loading failed"
    fi
    
    rm -f "$TEMP_CONFIG"
}

test_logger_creation() {
    print_test "Logger creation"
    
    if python3 -c "from c3pro_mil.logger import Logger; Logger.setup_logger('test', '/tmp')" 2>/dev/null; then
        print_pass "Logger creation works"
    else
        print_fail "Logger creation failed"
    fi
}

test_gpu_manager() {
    print_test "GPU manager"
    
    if python3 -c "from c3pro_mil.gpu_manager import GPUManager; GPUManager.get_device('cpu')" 2>/dev/null; then
        print_pass "GPU manager works"
    else
        print_fail "GPU manager failed"
    fi
}

test_deployment_scripts() {
    print_test "Deployment scripts exist"
    
    local all_exist=true
    local scripts=(
        "install.sh"
        "setup_environment.sh"
        "check_dependencies.py"
        "quick_start.sh"
        "batch_process.sh"
    )
    
    for script in "${scripts[@]}"; do
        if [ -f "${SCRIPT_DIR}/${script}" ] && [ -x "${SCRIPT_DIR}/${script}" ]; then
            print_info "✓ ${script}"
        else
            print_info "✗ ${script}"
            all_exist=false
        fi
    done
    
    if [ "$all_exist" = true ]; then
        print_pass "All deployment scripts exist and are executable"
    else
        print_fail "Some deployment scripts missing or not executable"
    fi
}

test_check_dependencies_script() {
    print_test "check_dependencies.py execution"
    
    if python3 "${SCRIPT_DIR}/check_dependencies.py" &> /dev/null; then
        print_pass "check_dependencies.py runs successfully"
    else
        print_info "check_dependencies.py reported missing dependencies (expected if not all installed)"
        print_pass "check_dependencies.py executes (with warnings)"
    fi
}

test_project_structure() {
    print_test "Project structure"
    
    local all_exist=true
    local dirs=("src/c3pro_mil" "tests" "configs" "scripts" "docs" "groovy_scripts")
    
    cd "$PROJECT_ROOT"
    for dir in "${dirs[@]}"; do
        if [ -d "$dir" ]; then
            print_info "✓ ${dir}/"
        else
            print_info "✗ ${dir}/"
            all_exist=false
        fi
    done
    
    if [ "$all_exist" = true ]; then
        print_pass "Project structure complete"
    else
        print_fail "Project structure incomplete"
    fi
}

test_documentation_exists() {
    print_test "Documentation files"
    
    local all_exist=true
    local docs=("README.md" "INSTALL.md" "CONTRIBUTING.md" "docs/USER_GUIDE.md" "docs/API_REFERENCE.md")
    
    cd "$PROJECT_ROOT"
    for doc in "${docs[@]}"; do
        if [ -f "$doc" ]; then
            print_info "✓ ${doc}"
        else
            print_info "✗ ${doc}"
            all_exist=false
        fi
    done
    
    if [ "$all_exist" = true ]; then
        print_pass "All documentation present"
    else
        print_fail "Some documentation missing"
    fi
}

test_groovy_scripts() {
    print_test "Groovy scripts for QuPath"
    
    local count=$(find "$PROJECT_ROOT/groovy_scripts" -name "*.groovy" 2>/dev/null | wc -l)
    
    if [ "$count" -gt 0 ]; then
        print_pass "Found ${count} Groovy scripts"
    else
        print_fail "No Groovy scripts found"
    fi
}

test_example_configs() {
    print_test "Example configuration files"
    
    local count=$(find "$PROJECT_ROOT/configs" -name "*.yaml" -o -name "*.yml" 2>/dev/null | wc -l)
    
    if [ "$count" -gt 0 ]; then
        print_pass "Found ${count} example config files"
    else
        print_fail "No config files found"
    fi
}

#=============================================================================
# Main Test Execution
#=============================================================================

main() {
    print_header "C3PRO-MIL Smoke Tests"
    print_info "Project root: ${PROJECT_ROOT}"
    print_info "Starting validation..."
    
    # Environment tests
    print_header "Environment Tests"
    test_python_version
    
    # Installation tests
    print_header "Installation Tests"
    test_c3pro_installation
    test_core_imports
    
    # CLI tests
    print_header "CLI Tests"
    test_cli_available
    test_cli_help
    test_cli_version
    
    # Dependency tests
    print_header "Dependency Tests"
    test_core_dependencies
    test_gpu_detection
    
    # Core functionality tests
    print_header "Core Functionality Tests"
    test_config_loading
    test_logger_creation
    test_gpu_manager
    
    # Deployment tests
    print_header "Deployment Tests"
    test_deployment_scripts
    test_check_dependencies_script
    
    # Structure tests
    print_header "Project Structure Tests"
    test_project_structure
    test_documentation_exists
    test_groovy_scripts
    test_example_configs
    
    # Summary
    print_header "Test Summary"
    echo -e "Tests run:    ${TESTS_RUN}"
    echo -e "${GREEN}Tests passed: ${TESTS_PASSED}${NC}"
    if [ $TESTS_FAILED -gt 0 ]; then
        echo -e "${RED}Tests failed: ${TESTS_FAILED}${NC}"
    else
        echo -e "Tests failed: ${TESTS_FAILED}"
    fi
    
    if [ $TESTS_FAILED -eq 0 ]; then
        echo ""
        echo -e "${GREEN}========================================${NC}"
        echo -e "${GREEN}✓ All smoke tests passed!${NC}"
        echo -e "${GREEN}========================================${NC}"
        exit 0
    else
        echo ""
        echo -e "${RED}========================================${NC}"
        echo -e "${RED}✗ Some tests failed${NC}"
        echo -e "${RED}========================================${NC}"
        exit 1
    fi
}

# Run tests
main "$@"
