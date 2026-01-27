#!/usr/bin/env python3
"""
C3PRO-MIL Main Entry Point

Unified command-line interface for the complete C3PRO-MIL analysis pipeline.

Usage:
    # Run complete pipeline
    python main.py run-all --base-dir /path/to/project
    
    # Run individual stages
    python main.py preprocess --project-path slides.qpproj
    python main.py extract-features --tiles-dir output
    python main.py cluster --features-dir features --mode per-slide
    python main.py analyze --clustering-file results.csv --type diagnostic
    python main.py visualize --type heatmap --scores-csv scores.csv
    
    # Check pipeline status
    python main.py status --base-dir /path/to/project
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from c3pro_mil.orchestrator import PipelineOrchestrator


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser with all subcommands"""
    parser = argparse.ArgumentParser(
        description='C3PRO-MIL: Computational Pathology Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Complete pipeline
  python main.py run-all --base-dir /data/project
  
  # Individual stages
  python main.py preprocess --project-path slides.qpproj --gpu
  python main.py extract-features --tiles-dir output --batch-size 64
  python main.py cluster --features-dir features --mode global
  python main.py analyze --clustering-file results.csv --type diagnostic
  python main.py visualize --type heatmap --scores-csv scores.csv

For more information, see: https://github.com/your-repo/C3PRO-MIL
        """
    )
    
    parser.add_argument('--version', action='version', version='C3PRO-MIL 1.0.0')
    
    subparsers = parser.add_subparsers(dest='command', help='Pipeline commands')
    
    # Run-all command
    run_all = subparsers.add_parser('run-all', help='Run complete pipeline')
    run_all.add_argument('--base-dir', required=True, help='Base directory for pipeline')
    run_all.add_argument('--config', help='Configuration file (YAML/JSON)')
    run_all.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Preprocess command
    preprocess = subparsers.add_parser('preprocess', help='Run preprocessing (QuPath cell detection)')
    preprocess.add_argument('--base-dir', required=True, help='Base directory')
    preprocess.add_argument('--project-path', help='QuPath project path (.qpproj)')
    preprocess.add_argument('--slides-dir', help='Directory containing WSI slides')
    preprocess.add_argument('--method', default='stardist', choices=['stardist'], help='Detection method')
    preprocess.add_argument('--gpu', action='store_true', help='Use GPU acceleration')
    preprocess.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Extract features command
    extract = subparsers.add_parser('extract-features', help='Run feature extraction (UNI2)')
    extract.add_argument('--base-dir', required=True, help='Base directory')
    extract.add_argument('--tiles-dir', required=True, help='Directory containing tiles')
    extract.add_argument('--output-dir', help='Output directory for features')
    extract.add_argument('--model', default='uni2', help='Model to use')
    extract.add_argument('--batch-size', type=int, default=32, help='Batch size')
    extract.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Cluster command
    cluster = subparsers.add_parser('cluster', help='Run clustering (KNN-Leiden)')
    cluster.add_argument('--base-dir', required=True, help='Base directory')
    cluster.add_argument('--features-dir', required=True, help='Directory containing features')
    cluster.add_argument('--mode', required=True, choices=['per-slide', 'global'], 
                        help='Clustering mode')
    cluster.add_argument('--k-neighbors', type=int, default=30, help='Number of nearest neighbors')
    cluster.add_argument('--resolution', type=float, default=0.6, help='Leiden resolution')
    cluster.add_argument('--gpu', action='store_true', help='Use GPU acceleration')
    cluster.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Analyze command
    analyze = subparsers.add_parser('analyze', help='Run analysis')
    analyze.add_argument('--base-dir', required=True, help='Base directory')
    analyze.add_argument('--clustering-file', required=True, help='Clustering results CSV')
    analyze.add_argument('--type', required=True, choices=['diagnostic', 'spatial', 'survival'],
                        help='Analysis type')
    analyze.add_argument('--output-dir', help='Output directory')
    analyze.add_argument('--model-file', help='Model file (for spatial scoring)')
    analyze.add_argument('--survival-file', help='Survival data file (for survival analysis)')
    analyze.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Visualize command
    visualize = subparsers.add_parser('visualize', help='Run visualization')
    visualize.add_argument('--base-dir', required=True, help='Base directory')
    visualize.add_argument('--type', required=True, choices=['heatmap', 'sampling', 'shap'],
                          help='Visualization type')
    visualize.add_argument('--scores-csv', help='Tile scores CSV (for heatmap)')
    visualize.add_argument('--slide-name', help='Slide name (for heatmap)')
    visualize.add_argument('--wsi-path', help='WSI file path (for heatmap)')
    visualize.add_argument('--output-file', help='Output file path')
    visualize.add_argument('--projected-tiles', help='Projected tiles CSV (for sampling)')
    visualize.add_argument('--output-dir', help='Output directory')
    visualize.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Status command
    status = subparsers.add_parser('status', help='Check pipeline status')
    status.add_argument('--base-dir', required=True, help='Base directory')
    
    return parser


def cmd_run_all(args):
    """Run complete pipeline"""
    orchestrator = PipelineOrchestrator(
        base_dir=args.base_dir,
        verbose=args.verbose
    )
    
    print("🚀 Starting complete pipeline...")
    
    # This is a placeholder - full implementation would run all stages
    print("⚠️  Note: Complete pipeline execution requires all stages to be configured")
    print("   Use individual stage commands for now")
    
    orchestrator.save_status()
    
    return 0


def cmd_preprocess(args):
    """Run preprocessing stage"""
    orchestrator = PipelineOrchestrator(
        base_dir=args.base_dir,
        verbose=args.verbose
    )
    
    results = orchestrator.run_preprocessing(
        project_path=args.project_path,
        slides_dir=args.slides_dir,
        method=args.method,
        gpu=args.gpu
    )
    
    orchestrator.save_status()
    
    return 0 if results.get('status') != 'error' else 1


def cmd_extract_features(args):
    """Run feature extraction stage"""
    orchestrator = PipelineOrchestrator(
        base_dir=args.base_dir,
        verbose=args.verbose
    )
    
    results = orchestrator.run_feature_extraction(
        tiles_dir=args.tiles_dir,
        output_dir=args.output_dir,
        model=args.model,
        batch_size=args.batch_size
    )
    
    orchestrator.save_status()
    
    return 0 if results.get('status') != 'error' else 1


def cmd_cluster(args):
    """Run clustering stage"""
    orchestrator = PipelineOrchestrator(
        base_dir=args.base_dir,
        verbose=args.verbose
    )
    
    results = orchestrator.run_clustering(
        features_dir=args.features_dir,
        mode=args.mode,
        k_neighbors=args.k_neighbors,
        resolution=args.resolution,
        use_gpu=args.gpu
    )
    
    orchestrator.save_status()
    
    return 0 if results.get('status') != 'error' else 1


def cmd_analyze(args):
    """Run analysis stage"""
    orchestrator = PipelineOrchestrator(
        base_dir=args.base_dir,
        verbose=args.verbose
    )
    
    kwargs = {
        'output_dir': args.output_dir,
        'model_file': args.model_file,
        'survival_file': args.survival_file
    }
    # Remove None values
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    
    results = orchestrator.run_analysis(
        clustering_file=args.clustering_file,
        analysis_type=args.type,
        **kwargs
    )
    
    orchestrator.save_status()
    
    return 0 if results.get('status') != 'error' else 1


def cmd_visualize(args):
    """Run visualization stage"""
    orchestrator = PipelineOrchestrator(
        base_dir=args.base_dir,
        verbose=args.verbose
    )
    
    kwargs = {}
    
    if args.type == 'heatmap':
        kwargs = {
            'scores_csv': args.scores_csv,
            'slide_name': args.slide_name,
            'wsi_path': args.wsi_path,
            'output_file': args.output_file
        }
    elif args.type == 'sampling':
        kwargs = {
            'projected_tiles': args.projected_tiles,
            'output_dir': args.output_dir
        }
    elif args.type == 'shap':
        kwargs = {
            'spatial_scores': args.scores_csv,
            'output_dir': args.output_dir
        }
    
    # Remove None values
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    
    results = orchestrator.run_visualization(
        viz_type=args.type,
        **kwargs
    )
    
    orchestrator.save_status()
    
    return 0 if results.get('status') != 'error' else 1


def cmd_status(args):
    """Check pipeline status"""
    orchestrator = PipelineOrchestrator(
        base_dir=args.base_dir,
        verbose=False
    )
    
    status = orchestrator.get_status()
    
    print(f"\n📊 Pipeline Status")
    print(f"{'='*60}")
    print(f"Base directory: {status['base_dir']}")
    print(f"Completed stages: {status['completed_stages']}/{status['total_stages']}")
    print(f"\nStage Status:")
    
    for stage_name, stage_info in status['stages'].items():
        status_icon = "✅" if stage_info['completed'] else "⏳"
        timestamp = stage_info['timestamp'] or "Not started"
        print(f"  {status_icon} {stage_name.value:20s} - {timestamp}")
    
    print()
    
    return 0


def main():
    """Main entry point"""
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # Route to appropriate command handler
    command_handlers = {
        'run-all': cmd_run_all,
        'preprocess': cmd_preprocess,
        'extract-features': cmd_extract_features,
        'cluster': cmd_cluster,
        'analyze': cmd_analyze,
        'visualize': cmd_visualize,
        'status': cmd_status
    }
    
    handler = command_handlers.get(args.command)
    if handler:
        try:
            return handler(args)
        except KeyboardInterrupt:
            print("\n\n⚠️  Pipeline interrupted by user")
            return 130
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            return 1
    else:
        parser.print_help()
        return 1


if __name__ == '__main__':
    sys.exit(main())
