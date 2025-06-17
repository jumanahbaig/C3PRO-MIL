#!/bin/bash

# =============================================================================
# Cross-Contamination Fix Workflow Script
# =============================================================================

echo -e "\033[1;35m================================================================\033[0m"
echo -e "\033[1;35m          CROSS-CONTAMINATION FIX WORKFLOW SCRIPT              \033[0m"
echo -e "\033[1;35m================================================================\033[0m"
echo
echo "This script helps fix the feature extraction cross-contamination issue:"
echo "• Step 1: Reorganize existing misplaced feature files"
echo "• Step 2: Process remaining projects with FIXED logic"
echo
echo -e "\033[1;33mDIAGNOSTIC SUMMARY FROM YOUR OUTPUT:\033[0m"
echo "  • QuPath_MP_PDAC100: 84 feature files (should be 78) - 6 EXTRA FILES!"
echo "  • QuPath_MP_PDAC200: 0 feature files (should be 73)"
echo "  • QuPath_MP_PDAC300: 0 feature files (should be 75)"
echo "  • QuPath_MP_PDAC400: 0 feature files (should be 78)"
echo "  • QuPath_MP_PDAC500: 0 feature files (should be 76)"
echo "  • QuPath_MP_PDAC600: 0 feature files (slides not tiled yet)"
echo

show_help() {
    echo "Usage: $0 [OPTION]"
    echo
    echo "Options:"
    echo "  --step1        Run Step 1: Reorganize misplaced feature files"
    echo "  --step2        Run Step 2: Process remaining projects with FIXED script"
    echo "  --all          Run both steps sequentially"
    echo "  --help         Show this help message"
    echo
    echo "Recommended workflow:"
    echo "  1. First run: $0 --step1"
    echo "  2. Then run:  $0 --step2"
    echo "  3. Or simply: $0 --all"
}

run_step1() {
    echo -e "\033[1;32m=== STEP 1: REORGANIZING FEATURE FILES ===\033[0m"
    echo
    echo "This step will:"
    echo "• Extract correct slide-to-project mapping from QuPath projects"
    echo "• Identify which feature files are misplaced"
    echo "• Move them to their correct project directories"
    echo "• Create backup of current organization"
    echo
    
    if [ ! -f "fix_feature_organization.py" ]; then
        echo -e "\033[1;31mERROR: fix_feature_organization.py not found!\033[0m"
        echo "Please make sure the reorganization script is in the current directory."
        exit 1
    fi
    
    echo "Running feature file reorganization..."
    python fix_feature_organization.py
    
    if [ $? -eq 0 ]; then
        echo -e "\033[1;32m✅ Step 1 completed successfully!\033[0m"
        echo
        echo "Feature files have been reorganized. Each project should now have:"
        echo "• QuPath_MP_PDAC100: ~78 feature files"
        echo "• QuPath_MP_PDAC200: ~73 feature files" 
        echo "• QuPath_MP_PDAC300: ~75 feature files"
        echo "• QuPath_MP_PDAC400: ~78 feature files"
        echo "• QuPath_MP_PDAC500: ~76 feature files"
        echo
    else
        echo -e "\033[1;31m❌ Step 1 failed!\033[0m"
        exit 1
    fi
}

run_step2() {
    echo -e "\033[1;32m=== STEP 2: PROCESSING REMAINING PROJECTS ===\033[0m"
    echo
    echo "This step will process any remaining slides using the FIXED script"
    echo "with perfect project isolation to prevent future cross-contamination."
    echo
    
    if [ ! -f "run_pipeline_03_FIXED.sh" ]; then
        echo -e "\033[1;31mERROR: run_pipeline_03_FIXED.sh not found!\033[0m"
        echo "Please make sure the fixed pipeline script is in the current directory."
        exit 1
    fi
    
    # Make the script executable
    chmod +x run_pipeline_03_FIXED.sh
    
    # Check for HuggingFace token
    if [ -z "$HUGGING_FACE_TOKEN" ]; then
        echo -e "\033[1;33mPlease set your HuggingFace token:\033[0m"
        echo "export HUGGING_FACE_TOKEN=\"your_token_here\""
        echo
        read -p "Enter your HuggingFace token: " HUGGING_FACE_TOKEN
        if [ -z "$HUGGING_FACE_TOKEN" ]; then
            echo -e "\033[1;31mERROR: HuggingFace token is required!\033[0m"
            exit 1
        fi
    fi
    
    # Find QuPath projects
    projects=(../QuPath_MP_PDAC100 ../QuPath_MP_PDAC200 ../QuPath_MP_PDAC300 ../QuPath_MP_PDAC400 ../QuPath_MP_PDAC500)
    
    echo "Processing projects with FIXED logic..."
    echo
    
    for project in "${projects[@]}"; do
        if [ -d "$project" ]; then
            project_name=$(basename "$project")
            echo -e "\033[1;34m--- Processing $project_name ---\033[0m"
            
            ./run_pipeline_03_FIXED.sh \
                -p "$project" \
                -t "$HUGGING_FACE_TOKEN" \
                --optimized
            
            if [ $? -eq 0 ]; then
                echo -e "\033[1;32m✅ $project_name completed successfully!\033[0m"
            else
                echo -e "\033[1;31m❌ $project_name failed!\033[0m"
            fi
            echo
        else
            echo -e "\033[1;33m⚠️  Project not found: $project\033[0m"
        fi
    done
    
    echo -e "\033[1;32m✅ Step 2 completed!\033[0m"
}

show_final_summary() {
    echo
    echo -e "\033[1;35m================================================================\033[0m"
    echo -e "\033[1;35m                        WORKFLOW COMPLETE                      \033[0m"
    echo -e "\033[1;35m================================================================\033[0m"
    echo
    echo "Cross-contamination fix workflow completed!"
    echo
    echo -e "\033[1;32mWhat was fixed:\033[0m"
    echo "  ✅ Misplaced feature files moved to correct project directories"
    echo "  ✅ Remaining slides processed with perfect project isolation"
    echo "  ✅ Future feature extractions will use EXACT matching logic"
    echo
    echo -e "\033[1;36mNext steps:\033[0m"
    echo "  • Verify feature file counts match expected numbers"
    echo "  • Use run_pipeline_03_FIXED.sh for future feature extractions"
    echo "  • The original run_pipeline_03.sh has flawed matching logic"
    echo
    echo -e "\033[1;33mBackup location:\033[0m"
    echo "  • Original feature organization: output/features_backup/"
    echo
}

# Parse command line arguments
case "${1:-}" in
    --step1)
        run_step1
        ;;
    --step2)
        run_step2
        ;;
    --all)
        run_step1
        echo
        run_step2
        show_final_summary
        ;;
    --help)
        show_help
        ;;
    "")
        echo -e "\033[1;33mNo option specified. Use --help for usage information.\033[0m"
        echo
        show_help
        ;;
    *)
        echo -e "\033[1;31mUnknown option: $1\033[0m"
        echo
        show_help
        exit 1
        ;;
esac 