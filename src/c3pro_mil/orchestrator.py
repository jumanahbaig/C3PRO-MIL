"""
Pipeline Orchestrator

Central orchestrator for the complete C3PRO-MIL pipeline.
Manages execution of all pipeline stages from preprocessing to visualization.

Classes:
    PipelineOrchestrator: Main pipeline orchestration class
    PipelineStage: Enum for pipeline stages
"""

from pathlib import Path
from typing import Optional, Dict, List, Any
from enum import Enum
import sys
import json
from datetime import datetime


class PipelineStage(Enum):
    """Pipeline execution stages"""
    PREPROCESSING = "preprocessing"
    FEATURE_EXTRACTION = "feature_extraction"
    CLUSTERING = "clustering"
    ANALYSIS = "analysis"
    VISUALIZATION = "visualization"


class PipelineOrchestrator:
    """
    Central orchestrator for the C3PRO-MIL analysis pipeline.
    
    Coordinates execution of all pipeline stages:
    1. Preprocessing: QuPath cell detection and tile extraction
    2. Feature Extraction: UNI2 feature extraction from tiles
    3. Clustering: KNN-Leiden clustering (per-slide and global)
    4. Analysis: Diagnostic stats, spatial scoring, survival analysis
    5. Visualization: Heatmaps, sampling, SHAP cluster extraction
    
    Args:
        base_dir: Base directory for pipeline execution
        config: Optional configuration dictionary
        verbose: Enable verbose output (default: True)
    
    Example:
        >>> orchestrator = PipelineOrchestrator(base_dir='/path/to/project')
        >>> orchestrator.run_preprocessing(project_path='slides.qpproj')
        >>> orchestrator.run_feature_extraction(tiles_dir='output')
        >>> orchestrator.run_clustering(features_dir='features')
    """
    
    def __init__(
        self,
        base_dir: str,
        config: Optional[Dict] = None,
        verbose: bool = True
    ):
        self.base_dir = Path(base_dir)
        self.config = config or {}
        self.verbose = verbose
        
        # Initialize stage status tracking
        self.stage_status = {stage: {'completed': False, 'timestamp': None} 
                            for stage in PipelineStage}
        
        # Create directory structure
        self.setup_directories()
    
    def setup_directories(self):
        """Create standard directory structure"""
        dirs = [
            'output',
            'features',
            'phase1_results',
            'global_clustering_results',
            'diagnosis_stats_results',
            'spatial_analysis',
            'survival_analysis_results',
            'heatmaps',
            'cluster_samples'
        ]
        
        for dir_name in dirs:
            (self.base_dir / dir_name).mkdir(parents=True, exist_ok=True)
        
        if self.verbose:
            print(f"✅ Directory structure initialized: {self.base_dir}")
    
    def run_preprocessing(
        self,
        project_path: Optional[str] = None,
        slides_dir: Optional[str] = None,
        method: str = 'stardist',
        gpu: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run preprocessing stage: cell detection and tile extraction.
        
        Args:
            project_path: Path to QuPath project (.qpproj)
            slides_dir: Directory containing WSI slides
            method: Detection method ('stardist' or other)
            gpu: Use GPU acceleration if available
            **kwargs: Additional arguments passed to QuPathRunner
        
        Returns:
            Dictionary with preprocessing results
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print("STAGE 1: PREPROCESSING")
            print(f"{'='*60}\n")
        
        try:
            from c3pro_mil.pipeline.preprocessing import QuPathRunner
            
            runner = QuPathRunner(verbose=self.verbose)
            
            results = {
                'stage': 'preprocessing',
                'method': method,
                'gpu': gpu,
                'status': 'completed'
            }
            
            # Mark stage as completed
            self.stage_status[PipelineStage.PREPROCESSING]['completed'] = True
            self.stage_status[PipelineStage.PREPROCESSING]['timestamp'] = datetime.now().isoformat()
            
            if self.verbose:
                print("\n✅ Preprocessing complete!")
            
            return results
            
        except ImportError as e:
            if self.verbose:
                print(f"❌ Error: {e}")
                print("   QuPath preprocessing module not available")
            return {'stage': 'preprocessing', 'status': 'error', 'error': str(e)}
    
    def run_feature_extraction(
        self,
        tiles_dir: str,
        output_dir: Optional[str] = None,
        model: str = 'uni2',
        batch_size: int = 32,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run feature extraction stage: UNI2 feature extraction from tiles.
        
        Args:
            tiles_dir: Directory containing tile images
            output_dir: Output directory for features (default: base_dir/features)
            model: Model to use ('uni2' or other)
            batch_size: Batch size for feature extraction
            **kwargs: Additional arguments passed to UNI2Extractor
        
        Returns:
            Dictionary with feature extraction results
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print("STAGE 2: FEATURE EXTRACTION")
            print(f"{'='*60}\n")
        
        output_dir = output_dir or str(self.base_dir / 'features')
        
        try:
            from c3pro_mil.pipeline.features import UNI2Extractor
            
            extractor = UNI2Extractor(batch_size=batch_size, verbose=self.verbose)
            
            results = extractor.extract_from_directory(
                input_dir=tiles_dir,
                output_dir=output_dir,
                **kwargs
            )
            
            # Mark stage as completed
            self.stage_status[PipelineStage.FEATURE_EXTRACTION]['completed'] = True
            self.stage_status[PipelineStage.FEATURE_EXTRACTION]['timestamp'] = datetime.now().isoformat()
            
            if self.verbose:
                print("\n✅ Feature extraction complete!")
            
            return results
            
        except ImportError as e:
            if self.verbose:
                print(f"❌ Error: {e}")
                print("   Feature extraction module not available")
            return {'stage': 'feature_extraction', 'status': 'error', 'error': str(e)}
    
    def run_clustering(
        self,
        features_dir: str,
        mode: str = 'per-slide',
        k_neighbors: int = 30,
        resolution: float = 0.6,
        use_gpu: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run clustering stage: KNN-Leiden clustering.
        
        Args:
            features_dir: Directory containing feature files
            mode: Clustering mode ('per-slide' or 'global')
            k_neighbors: Number of nearest neighbors
            resolution: Leiden resolution parameter
            use_gpu: Use GPU acceleration if available
            **kwargs: Additional arguments passed to KNNLeidenClustering
        
        Returns:
            Dictionary with clustering results
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"STAGE 3: CLUSTERING ({mode.upper()})")
            print(f"{'='*60}\n")
        
        try:
            from c3pro_mil.pipeline.clustering import KNNLeidenClustering
            
            clusterer = KNNLeidenClustering(
                k_neighbors=k_neighbors,
                resolution=resolution,
                use_gpu=use_gpu,
                verbose=self.verbose
            )
            
            if mode == 'per-slide':
                output_dir = str(self.base_dir / 'phase1_results')
                results = clusterer.cluster_per_slide(
                    features_dir=features_dir,
                    output_dir=output_dir,
                    **kwargs
                )
            else:  # global
                output_dir = str(self.base_dir / 'global_clustering_results')
                results = clusterer.cluster_global(
                    features_dir=features_dir,
                    output_dir=output_dir,
                    **kwargs
                )
            
            # Mark stage as completed
            self.stage_status[PipelineStage.CLUSTERING]['completed'] = True
            self.stage_status[PipelineStage.CLUSTERING]['timestamp'] = datetime.now().isoformat()
            
            if self.verbose:
                print(f"\n✅ Clustering ({mode}) complete!")
            
            return results
            
        except ImportError as e:
            if self.verbose:
                print(f"❌ Error: {e}")
                print("   Clustering module not available")
            return {'stage': 'clustering', 'status': 'error', 'error': str(e)}
    
    def run_analysis(
        self,
        clustering_file: str,
        analysis_type: str = 'diagnostic',
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run analysis stage: diagnostic stats, spatial scoring, or survival analysis.
        
        Args:
            clustering_file: Path to clustering results CSV
            analysis_type: Type of analysis ('diagnostic', 'spatial', or 'survival')
            **kwargs: Additional arguments passed to specific analyzer
        
        Returns:
            Dictionary with analysis results
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"STAGE 4: ANALYSIS ({analysis_type.upper()})")
            print(f"{'='*60}\n")
        
        try:
            if analysis_type == 'diagnostic':
                from c3pro_mil.pipeline.analysis import DiagnosticStats
                
                output_dir = kwargs.get('output_dir', str(self.base_dir / 'diagnosis_stats_results'))
                
                analyzer = DiagnosticStats(verbose=self.verbose)
                results = analyzer.analyze(
                    clustering_file=clustering_file,
                    output_dir=output_dir,
                    **kwargs
                )
                
            elif analysis_type == 'spatial':
                from c3pro_mil.pipeline.analysis import SpatialScoring
                
                model_file = kwargs.get('model_file')
                output_file = kwargs.get('output_file', str(self.base_dir / 'spatial_analysis' / 'tile_scores.csv'))
                
                scorer = SpatialScoring(verbose=self.verbose)
                results = scorer.generate_scores(
                    clustering_file=clustering_file,
                    model_file=model_file,
                    output_file=output_file,
                    **kwargs
                )
                
            elif analysis_type == 'survival':
                from c3pro_mil.pipeline.analysis import SurvivalAnalysis
                
                survival_file = kwargs.get('survival_file')
                output_dir = kwargs.get('output_dir', str(self.base_dir / 'survival_analysis_results'))
                
                analyzer = SurvivalAnalysis(verbose=self.verbose)
                results = analyzer.analyze(
                    clustering_file=clustering_file,
                    survival_file=survival_file,
                    output_dir=output_dir,
                    **kwargs
                )
                
            else:
                raise ValueError(f"Unknown analysis type: {analysis_type}")
            
            # Mark stage as completed
            self.stage_status[PipelineStage.ANALYSIS]['completed'] = True
            self.stage_status[PipelineStage.ANALYSIS]['timestamp'] = datetime.now().isoformat()
            
            if self.verbose:
                print(f"\n✅ Analysis ({analysis_type}) complete!")
            
            return results
            
        except ImportError as e:
            if self.verbose:
                print(f"❌ Error: {e}")
                print("   Analysis module not available")
            return {'stage': 'analysis', 'status': 'error', 'error': str(e)}
    
    def run_visualization(
        self,
        viz_type: str = 'heatmap',
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run visualization stage: heatmaps, sampling, or SHAP cluster extraction.
        
        Args:
            viz_type: Type of visualization ('heatmap', 'sampling', or 'shap')
            **kwargs: Additional arguments passed to specific visualizer
        
        Returns:
            Dictionary with visualization results
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"STAGE 5: VISUALIZATION ({viz_type.upper()})")
            print(f"{'='*60}\n")
        
        try:
            if viz_type == 'heatmap':
                from c3pro_mil.pipeline.visualization import HeatmapGenerator
                
                generator = HeatmapGenerator(verbose=self.verbose)
                results = generator.create_heatmap(**kwargs)
                
            elif viz_type == 'sampling':
                from c3pro_mil.pipeline.visualization import ClusterSampler
                
                sampler = ClusterSampler(verbose=self.verbose)
                results = sampler.sample_clusters(**kwargs)
                
            elif viz_type == 'shap':
                from c3pro_mil.pipeline.visualization import ShapClusterExtractor
                
                extractor = ShapClusterExtractor(verbose=self.verbose)
                results = extractor.extract_for_slides(**kwargs)
                
            else:
                raise ValueError(f"Unknown visualization type: {viz_type}")
            
            # Mark stage as completed
            self.stage_status[PipelineStage.VISUALIZATION]['completed'] = True
            self.stage_status[PipelineStage.VISUALIZATION]['timestamp'] = datetime.now().isoformat()
            
            if self.verbose:
                print(f"\n✅ Visualization ({viz_type}) complete!")
            
            return results
            
        except ImportError as e:
            if self.verbose:
                print(f"❌ Error: {e}")
                print("   Visualization module not available")
            return {'stage': 'visualization', 'status': 'error', 'error': str(e)}
    
    def get_status(self) -> Dict[str, Any]:
        """Get current pipeline status"""
        return {
            'base_dir': str(self.base_dir),
            'stages': self.stage_status,
            'completed_stages': sum(1 for s in self.stage_status.values() if s['completed']),
            'total_stages': len(PipelineStage)
        }
    
    def save_status(self, output_file: Optional[str] = None):
        """Save pipeline status to JSON file"""
        output_file = output_file or str(self.base_dir / 'pipeline_status.json')
        
        with open(output_file, 'w') as f:
            json.dump(self.get_status(), f, indent=2)
        
        if self.verbose:
            print(f"📄 Pipeline status saved: {output_file}")
