#!/bin/bash

# =============================================================================
# StarDist Completion Marker Cleanup Script
# Copyright (c) 2024 Maxence PELLOUX
# All rights reserved.
#
# This script removes .stardist_completed and .stardist_running marker files
# to allow re-running cell segmentation on projects.
# =============================================================================

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Help function
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Remove StarDist completion markers to allow re-running cell segmentation"
    echo ""
    echo "Options:"
    echo "  -a            Remove markers from ALL QuPath projects"
    echo "  -p PROJECT    Remove markers from specific project directory"
    echo "  -l            List projects with completion markers"
    echo "  -f            Force removal without confirmation"
    echo "  -h            Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 -l                           # List projects with markers"
    echo "  $0 -p QuPath_MP_PDAC100         # Clean specific project"
    echo "  $0 -a                           # Clean all projects (with confirmation)"
    echo "  $0 -a -f                        # Clean all projects (no confirmation)"
    exit 0
}

# Logging functions
log() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

# Find all QuPath projects
find_qupath_projects() {
    find . -maxdepth 2 -name "project.qpproj" -type f 2>/dev/null | while read project_file; do
        dirname "$project_file"
    done
}

# List projects with completion markers
list_projects_with_markers() {
    local found_any=false
    
    echo "Scanning for QuPath projects with StarDist completion markers..."
    echo ""
    
    find_qupath_projects | while read project_dir; do
        local completion_marker="$project_dir/.stardist_completed"
        local running_marker="$project_dir/.stardist_running"
        local project_name=$(basename "$project_dir")
        
        if [ -f "$completion_marker" ] || [ -f "$running_marker" ]; then
            found_any=true
            echo -e "${YELLOW}$project_name${NC}"
            [ -f "$completion_marker" ] && echo "  ✓ .stardist_completed"
            [ -f "$running_marker" ] && echo "  ⚠ .stardist_running (may be stale)"
            echo ""
        fi
    done
    
    if [ "$found_any" = false ]; then
        echo "No StarDist completion markers found."
    fi
}

# Clean markers from specific project
clean_project_markers() {
    local project_dir="$1"
    local project_name=$(basename "$project_dir")
    
    if [ ! -d "$project_dir" ]; then
        error "Project directory not found: $project_dir"
        return 1
    fi
    
    if [ ! -f "$project_dir/project.qpproj" ]; then
        error "Not a valid QuPath project: $project_dir"
        return 1
    fi
    
    local completion_marker="$project_dir/.stardist_completed"
    local running_marker="$project_dir/.stardist_running"
    local removed_any=false
    
    if [ -f "$completion_marker" ]; then
        rm -f "$completion_marker"
        log "Removed completion marker from $project_name"
        removed_any=true
    fi
    
    if [ -f "$running_marker" ]; then
        rm -f "$running_marker"
        log "Removed running marker from $project_name"
        removed_any=true
    fi
    
    if [ "$removed_any" = true ]; then
        success "Project $project_name ready for re-segmentation"
    else
        warn "No markers found in $project_name"
    fi
}

# Clean markers from all projects
clean_all_markers() {
    local force="$1"
    local project_dirs=($(find_qupath_projects))
    
    if [ ${#project_dirs[@]} -eq 0 ]; then
        warn "No QuPath projects found"
        return 0
    fi
    
    echo "Found ${#project_dirs[@]} QuPath project(s)"
    
    if [ "$force" != "true" ]; then
        echo ""
        echo "This will remove StarDist completion markers from ALL projects:"
        for project_dir in "${project_dirs[@]}"; do
            echo "  - $(basename "$project_dir")"
        done
        echo ""
        read -p "Continue? [y/N] " -n 1 -r
        echo ""
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            log "Operation cancelled"
            return 0
        fi
    fi
    
    local cleaned_count=0
    for project_dir in "${project_dirs[@]}"; do
        if clean_project_markers "$project_dir"; then
            ((cleaned_count++))
        fi
    done
    
    success "Cleaned markers from $cleaned_count project(s)"
}

# Parse command line arguments
LIST_ONLY=false
CLEAN_ALL=false
PROJECT_DIR=""
FORCE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        -a|--all)
            CLEAN_ALL=true
            shift
            ;;
        -p|--project)
            PROJECT_DIR="$2"
            shift 2
            ;;
        -l|--list)
            LIST_ONLY=true
            shift
            ;;
        -f|--force)
            FORCE=true
            shift
            ;;
        -h|--help)
            show_help
            ;;
        *)
            error "Unknown option: $1"
            show_help
            ;;
    esac
done

# Validate arguments
mode_count=0
[ "$LIST_ONLY" = true ] && ((mode_count++))
[ "$CLEAN_ALL" = true ] && ((mode_count++))
[ -n "$PROJECT_DIR" ] && ((mode_count++))

if [ "$mode_count" -ne 1 ]; then
    error "Please specify exactly one operation: -l, -a, or -p"
    show_help
fi

# Execute requested operation
echo -e "${BLUE}===============================================${NC}"
echo -e "${BLUE}     StarDist Completion Marker Cleanup       ${NC}"
echo -e "${BLUE}===============================================${NC}"
echo ""

if [ "$LIST_ONLY" = true ]; then
    list_projects_with_markers
elif [ "$CLEAN_ALL" = true ]; then
    clean_all_markers "$FORCE"
elif [ -n "$PROJECT_DIR" ]; then
    clean_project_markers "$PROJECT_DIR"
fi

echo ""
log "Operation complete" 