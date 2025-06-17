#!/usr/bin/env python3
"""
Upload Outlier QC Thumbnails to Google Drive

This script uploads the QC thumbnails for the 20 outlier slides to Google Drive
for easy visual inspection and analysis.
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

# Add the parent directory to the path so we can import the upload module
sys.path.append(str(Path(__file__).parent))

try:
    from upload_qc_thumbnails_to_drive import upload_qc_thumbnails_to_drive
except ImportError:
    print("ERROR: Could not import upload_qc_thumbnails_to_drive module")
    print("Make sure upload_qc_thumbnails_to_drive.py exists in the same directory")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description='Upload outlier QC thumbnails to Google Drive')
    parser.add_argument('--qc_dir', default='qc_outlier_thumbnails', 
                       help='Directory containing outlier QC thumbnails (default: qc_outlier_thumbnails)')
    parser.add_argument('--token_file', required=True,
                       help='Path to Google Drive token file (required)')
    parser.add_argument('--credentials_file', 
                       help='Path to Google Drive credentials file (default: same as token_file)')
    parser.add_argument('--folder_name',
                       help='Custom folder name for Google Drive (default: auto-generated)')
    
    args = parser.parse_args()
    
    # Validate QC directory
    if not os.path.exists(args.qc_dir):
        print(f"ERROR: QC directory not found: {args.qc_dir}")
        print("Please run export_outlier_qc.py first to generate the thumbnails")
        return 1
    
    # Validate token file
    if not os.path.exists(args.token_file):
        print(f"ERROR: Token file not found: {args.token_file}")
        print("Please run generate_drive_token.py first to create the token file")
        return 1
    
    # Use token file as credentials file if not specified
    credentials_file = args.credentials_file or args.token_file
    
    # Generate folder name if not specified
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = args.folder_name or f"Outlier_QC_Thumbnails_{timestamp}"
    
    print("================================================================================")
    print("UPLOAD OUTLIER QC THUMBNAILS TO GOOGLE DRIVE")
    print("================================================================================")
    print(f"QC Directory: {args.qc_dir}")
    print(f"Token File: {args.token_file}")
    print(f"Credentials File: {credentials_file}")
    print(f"Drive Folder: {folder_name}")
    print()
    
    # Count QC files
    total_files = 0
    project_counts = {}
    
    for project_dir in os.listdir(args.qc_dir):
        project_path = os.path.join(args.qc_dir, project_dir)
        if os.path.isdir(project_path):
            qc_files = [f for f in os.listdir(project_path) if f.endswith('_outlier_qc.jpg')]
            summary_files = [f for f in os.listdir(project_path) if f.endswith('_summary.txt')]
            project_file_count = len(qc_files) + len(summary_files)
            
            if project_file_count > 0:
                project_counts[project_dir] = {
                    'thumbnails': len(qc_files),
                    'summaries': len(summary_files),
                    'total': project_file_count
                }
                total_files += project_file_count
    
    if total_files == 0:
        print("ERROR: No QC files found to upload")
        print("Please run export_outlier_qc.py first to generate the thumbnails")
        return 1
    
    print(f"Found {total_files} files to upload:")
    for project, counts in project_counts.items():
        print(f"  - {project}: {counts['thumbnails']} thumbnails, {counts['summaries']} summaries")
    print()
    
    # Upload to Google Drive
    try:
        print("Starting upload to Google Drive...")
        success = upload_qc_thumbnails_to_drive(
            qc_thumbnails_dir=args.qc_dir,
            folder_name=folder_name,
            credentials_file=credentials_file,
            token_file=args.token_file
        )
        
        if success:
            print("✅ Upload completed successfully!")
            print(f"QC thumbnails are now available in Google Drive folder: {folder_name}")
            print()
            print("The uploaded files include:")
            print("  - High-resolution thumbnails showing tissue annotations and cell detections")
            print("  - Summary text files with detailed statistics for each slide")
            print("  - Color legend: GREEN = TRIDENT annotations, RED/CYAN = Cell detections")
            return 0
        else:
            print("❌ Upload failed")
            return 1
            
    except Exception as e:
        print(f"❌ Upload error: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 