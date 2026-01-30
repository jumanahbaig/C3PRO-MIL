#!/bin/bash
# C3PRO-MIL Batch Processing Script
# Process multiple projects in sequence or parallel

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

# Default settings
PARALLEL=false
MAX_PARALLEL=4
DRY_RUN=false
LOG_DIR="logs/batch_processing"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Parse arguments
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -c|--config-dir)
                CONFIG_DIR="$2"
                shift 2
                ;;
            -p|--parallel)
                PARALLEL=true
                shift
                ;;
            -j|--jobs)
                MAX_PARALLEL="$2"
                shift 2
                ;;
            -d|--dry-run)
                DRY_RUN=true
                shift
                ;;
            -l|--log-dir)
                LOG_DIR="$2"
                shift 2
                ;;
            -h|--help)
                show_usage
                exit 0
                ;;
            *)
                print_error "Unknown option: $1"
                show_usage
                exit 1
                ;;
        esac
    done
}

# Show usage
show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Batch process multiple C3PRO-MIL projects.

OPTIONS:
    -c, --config-dir DIR     Directory containing config files (default: configs/)
    -p, --parallel           Process projects in parallel
    -j, --jobs N             Maximum parallel jobs (default: 4)
    -d, --dry-run            Show what would be done without executing
    -l, --log-dir DIR        Log directory (default: logs/batch_processing)
    -h, --help               Show this help message

EXAMPLES:
    # Process all projects sequentially
    $0 --config-dir configs/

    # Process in parallel with 4 jobs
    $0 --config-dir configs/ --parallel --jobs 4

    # Dry run to see what would be executed
    $0 --config-dir configs/ --dry-run

CONFIG FILE NAMING:
    Place configuration files in the config directory.
    Files should end with .yaml or .yml
EOF
}

# Find config files
find_config_files() {
    local config_dir="${1:-configs}"
    
    if [ ! -d "$config_dir" ]; then
        print_error "Config directory not found: $config_dir"
        exit 1
    fi
    
    # Find all YAML files
    CONFIG_FILES=($(find "$config_dir" -maxdepth 1 -name "*.yaml" -o -name "*.yml" 2>/dev/null))
    
    if [ ${#CONFIG_FILES[@]} -eq 0 ]; then
        print_error "No configuration files found in: $config_dir"
        exit 1
    fi
    
    print_info "Found ${#CONFIG_FILES[@]} configuration file(s)"
}

# Process single project
process_project() {
    local config_file="$1"
    local project_name=$(basename "$config_file" .yaml | basename .yml)
    local log_file="$LOG_DIR/${project_name}_${TIMESTAMP}.log"
    
    mkdir -p "$LOG_DIR"
    
    print_header "Processing: $project_name"
    print_info "Config: $config_file"
    print_info "Log: $log_file"
    
    if [ "$DRY_RUN" = true ]; then
        print_warning "DRY RUN - Would execute:"
        echo "  python3 main.py --config $config_file"
        return 0
    fi
    
    # Record start time
    local start_time=$(date +%s)
    
    # Run pipeline
    {
        echo "=================================================="
        echo "Project: $project_name"
        echo "Config: $config_file"
        echo "Started: $(date)"
        echo "=================================================="
        echo ""
        
        python3 main.py --config "$config_file" --mode full
        
        local exit_code=$?
        
        echo ""
        echo "=================================================="
        echo "Finished: $(date)"
        echo "Exit code: $exit_code"
        echo "=================================================="
        
        return $exit_code
    } 2>&1 | tee "$log_file"
    
    local exit_code=${PIPESTATUS[0]}
    local end_time=$(date +%s)
    local duration=$((end_time - start_time))
    
    if [ $exit_code -eq 0 ]; then
        print_success "$project_name completed in ${duration}s"
        echo "$project_name,SUCCESS,$duration,$log_file" >> "$LOG_DIR/batch_summary_${TIMESTAMP}.csv"
    else
        print_error "$project_name failed (exit code: $exit_code)"
        echo "$project_name,FAILED,$duration,$log_file" >> "$LOG_DIR/batch_summary_${TIMESTAMP}.csv"
    fi
    
    return $exit_code
}

# Process projects sequentially
process_sequential() {
    print_header "Sequential Processing"
    
    local success_count=0
    local failure_count=0
    
    for config_file in "${CONFIG_FILES[@]}"; do
        if process_project "$config_file"; then
            ((success_count++))
        else
            ((failure_count++))
        fi
        echo ""
    done
    
    print_header "Sequential Processing Complete"
    print_success "Successful: $success_count"
    if [ $failure_count -gt 0 ]; then
        print_error "Failed: $failure_count"
    fi
}

# Process projects in parallel
process_parallel() {
    print_header "Parallel Processing (max $MAX_PARALLEL jobs)"
    
    # Create summary file
    echo "project,status,duration,log_file" > "$LOG_DIR/batch_summary_${TIMESTAMP}.csv"
    
    # Process in parallel using GNU parallel or xargs
    if command -v parallel >/dev/null 2>&1; then
        print_info "Using GNU parallel"
        export -f process_project print_header print_info print_success print_error
        export LOG_DIR TIMESTAMP DRY_RUN
        
        printf '%s\n' "${CONFIG_FILES[@]}" | \
            parallel -j "$MAX_PARALLEL" --line-buffer process_project {}
    else
        print_warning "GNU parallel not found, using xargs"
        printf '%s\n' "${CONFIG_FILES[@]}" | \
            xargs -n 1 -P "$MAX_PARALLEL" -I {} bash -c "$(declare -f process_project); process_project '{}'"
    fi
    
    print_header "Parallel Processing Complete"
    
    # Show summary
    if [ -f "$LOG_DIR/batch_summary_${TIMESTAMP}.csv" ]; then
        success_count=$(grep -c ",SUCCESS," "$LOG_DIR/batch_summary_${TIMESTAMP}.csv" || echo 0)
        failure_count=$(grep -c ",FAILED," "$LOG_DIR/batch_summary_${TIMESTAMP}.csv" || echo 0)
        
        print_success "Successful: $success_count"
        if [ $failure_count -gt 0 ]; then
            print_error "Failed: $failure_count"
        fi
    fi
}

# Generate report
generate_report() {
    print_header "Generating Report"
    
    local summary_file="$LOG_DIR/batch_summary_${TIMESTAMP}.csv"
    
    if [ ! -f "$summary_file" ]; then
        print_warning "No summary file found"
        return
    fi
    
    print_info "Summary: $summary_file"
    echo ""
    
    # Print summary table
    echo "Project Status Summary:"
    echo "========================================"
    column -t -s ',' "$summary_file"
    echo ""
    
    # Calculate total duration
    if command -v awk >/dev/null 2>&1; then
        total_duration=$(awk -F',' 'NR>1 {sum+=$3} END {print sum}' "$summary_file")
        print_info "Total processing time: ${total_duration}s"
    fi
    
    # List failed projects
    if grep -q ",FAILED," "$summary_file"; then
        echo ""
        print_warning "Failed projects:"
        grep ",FAILED," "$summary_file" | cut -d',' -f1 | sed 's/^/  - /'
        echo ""
        print_info "Check log files for details"
    fi
}

# Main
main() {
    print_header "C3PRO-MIL Batch Processing"
    
    # Parse command line arguments
    CONFIG_DIR="configs"
    parse_args "$@"
    
    # Find configuration files
    find_config_files "$CONFIG_DIR"
    
    # Show configuration files
    echo "Configuration files to process:"
    printf '  - %s\n' "${CONFIG_FILES[@]}"
    echo ""
    
    if [ "$DRY_RUN" = false ]; then
        read -p "Continue? [Y/n]: " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Nn]$ ]]; then
            exit 0
        fi
    fi
    
    # Create log directory
    mkdir -p "$LOG_DIR"
    
    # Initialize summary file
    echo "project,status,duration,log_file" > "$LOG_DIR/batch_summary_${TIMESTAMP}.csv"
    
    # Process projects
    local start_time=$(date +%s)
    
    if [ "$PARALLEL" = true ]; then
        process_parallel
    else
        process_sequential
    fi
    
    local end_time=$(date +%s)
    local total_duration=$((end_time - start_time))
    
    # Generate report
    generate_report
    
    # Final summary
    print_header "Batch Processing Complete"
    print_info "Total time: ${total_duration}s"
    print_info "Logs: $LOG_DIR"
    print_success "Done!"
}

# Run main
main "$@"
