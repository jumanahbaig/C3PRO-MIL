"""
Integration Tests for C3PRO-MIL Pipeline

Tests end-to-end pipeline integration and module communication.
"""

import unittest
import sys
from pathlib import Path
import tempfile
import shutil
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


class TestPipelineIntegration(unittest.TestCase):
    """Test complete pipeline integration"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test environment"""
        cls.test_dir = Path(tempfile.mkdtemp(prefix='c3pro_integration_'))
        cls.test_data_dir = cls.test_dir / 'data'
        cls.test_output_dir = cls.test_dir / 'output'
        cls.test_data_dir.mkdir(parents=True)
        cls.test_output_dir.mkdir(parents=True)
    
    @classmethod
    def tearDownClass(cls):
        """Clean up test environment"""
        if cls.test_dir.exists():
            shutil.rmtree(cls.test_dir)
    
    def test_import_orchestrator(self):
        """Test that orchestrator can be imported"""
        try:
            from c3pro_mil.orchestrator import PipelineOrchestrator, PipelineStage
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import orchestrator: {e}")
    
    def test_orchestrator_initialization(self):
        """Test orchestrator initialization"""
        from c3pro_mil.orchestrator import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(
            base_dir=str(self.test_output_dir),
            verbose=False
        )
        
        self.assertIsNotNone(orchestrator)
        self.assertEqual(orchestrator.base_dir, Path(self.test_output_dir))
    
    def test_orchestrator_setup_directories(self):
        """Test directory structure creation"""
        from c3pro_mil.orchestrator import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(
            base_dir=str(self.test_output_dir),
            verbose=False
        )
        
        orchestrator.setup_directories()
        
        # Check expected directories exist
        expected_dirs = [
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
        
        for dirname in expected_dirs:
            dir_path = self.test_output_dir / dirname
            self.assertTrue(dir_path.exists(), f"Directory not created: {dirname}")
    
    def test_orchestrator_status_tracking(self):
        """Test pipeline status tracking"""
        from c3pro_mil.orchestrator import PipelineOrchestrator
        
        orchestrator = PipelineOrchestrator(
            base_dir=str(self.test_output_dir),
            verbose=False
        )
        
        status = orchestrator.get_status()
        
        self.assertIn('base_dir', status)
        self.assertIn('stages', status)
        self.assertIn('completed_stages', status)
        self.assertIn('total_stages', status)
        
        # All stages should be incomplete initially
        for stage_name, stage_info in status['stages'].items():
            self.assertFalse(stage_info['completed'])
            self.assertIsNone(stage_info['timestamp'])


class TestModuleIntegration(unittest.TestCase):
    """Test integration between pipeline modules"""
    
    def test_core_utilities_available(self):
        """Test core utilities can be imported"""
        try:
            from c3pro_mil.utils import config_loader
            from c3pro_mil.utils.logger import setup_logger
            from c3pro_mil.utils.gpu_manager import GPUManager
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Core utilities import failed: {e}")
    
    def test_preprocessing_module_available(self):
        """Test preprocessing module can be imported"""
        try:
            from c3pro_mil.pipeline.preprocessing.qupath_runner import QuPathRunner
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Preprocessing module import failed: {e}")
    
    def test_features_module_available(self):
        """Test features module can be imported"""
        try:
            from c3pro_mil.pipeline.features.uni2_extractor import UNI2Extractor
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Features module import failed: {e}")
    
    def test_clustering_module_available(self):
        """Test clustering module can be imported"""
        try:
            from c3pro_mil.pipeline.clustering import KNNLeidenClustering
            self.assertTrue(True)
        except ImportError:
            # Expected if dependencies not installed
            self.skipTest("Clustering dependencies not available")
    
    def test_analysis_module_available(self):
        """Test analysis module can be imported"""
        try:
            from c3pro_mil.pipeline.analysis import DiagnosticStats
            self.assertTrue(True)
        except ImportError:
            # Expected if dependencies not installed
            self.skipTest("Analysis dependencies not available")
    
    def test_visualization_module_available(self):
        """Test visualization module can be imported"""
        try:
            from c3pro_mil.pipeline.visualization import HeatmapGenerator
            self.assertTrue(True)
        except ImportError:
            # Expected if dependencies not installed
            self.skipTest("Visualization dependencies not available")
    
    def test_main_cli_available(self):
        """Test main.py CLI is importable"""
        import importlib.util
        
        main_path = Path(__file__).parent.parent.parent / 'main.py'
        if not main_path.exists():
            self.skipTest("main.py not found")
        
        spec = importlib.util.spec_from_file_location("main", main_path)
        main_module = importlib.util.module_from_spec(spec)
        
        try:
            spec.loader.exec_module(main_module)
            self.assertTrue(hasattr(main_module, 'main'))
        except Exception as e:
            self.fail(f"Failed to load main.py: {e}")


class TestBackwardCompatibility(unittest.TestCase):
    """Test backward compatibility with original scripts"""
    
    def test_original_scripts_exist(self):
        """Verify original scripts are preserved"""
        root_dir = Path(__file__).parent.parent.parent
        
        # Check some key original scripts still exist
        expected_scripts = [
            '03_uni2_feature_extraction.py',
            '06_KNNLeiden_clustering_per_slide.py',
            '06_KNNLeiden_clustering_global.py',
            '08_diagnosis_stats.py',
            '10_create_heatmap.py'
        ]
        
        for script in expected_scripts:
            script_path = root_dir / script
            self.assertTrue(
                script_path.exists(),
                f"Original script missing: {script}"
            )
    
    def test_config_py_exists(self):
        """Verify config.py is preserved for backward compatibility"""
        root_dir = Path(__file__).parent.parent.parent
        config_path = root_dir / 'config.py'
        
        self.assertTrue(
            config_path.exists(),
            "config.py missing - required for backward compatibility"
        )
    
    def test_groovy_scripts_exist(self):
        """Verify QuPath Groovy scripts are preserved"""
        root_dir = Path(__file__).parent.parent.parent
        
        # Check for key Groovy scripts
        groovy_files = list(root_dir.glob('*.groovy'))
        self.assertGreater(
            len(groovy_files),
            0,
            "No Groovy scripts found - QuPath scripts missing"
        )


class TestPerformance(unittest.TestCase):
    """Performance benchmarking tests"""
    
    def test_orchestrator_overhead(self):
        """Test orchestrator has minimal overhead"""
        import time
        from c3pro_mil.orchestrator import PipelineOrchestrator
        
        with tempfile.TemporaryDirectory() as tmpdir:
            start = time.time()
            
            orchestrator = PipelineOrchestrator(
                base_dir=tmpdir,
                verbose=False
            )
            orchestrator.setup_directories()
            _ = orchestrator.get_status()
            
            elapsed = time.time() - start
            
            # Orchestrator setup should be very fast (< 1 second)
            self.assertLess(
                elapsed,
                1.0,
                f"Orchestrator overhead too high: {elapsed:.3f}s"
            )
    
    def test_module_import_time(self):
        """Test module imports are reasonably fast"""
        import time
        
        modules_to_test = [
            'c3pro_mil.utils.config_loader',
            'c3pro_mil.utils.logger',
            'c3pro_mil.orchestrator'
        ]
        
        for module_name in modules_to_test:
            start = time.time()
            
            try:
                __import__(module_name)
                elapsed = time.time() - start
                
                # Imports should be fast (< 2 seconds each)
                self.assertLess(
                    elapsed,
                    2.0,
                    f"Module import too slow: {module_name} took {elapsed:.3f}s"
                )
            except ImportError:
                self.skipTest(f"Module not available: {module_name}")


class TestConfiguration(unittest.TestCase):
    """Test configuration handling"""
    
    def test_config_loader_import(self):
        """Test ConfigLoader can be imported"""
        try:
            from c3pro_mil.utils import config_loader
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"ConfigLoader import failed: {e}")
    
    def test_example_config_exists(self):
        """Test example configuration file exists"""
        root_dir = Path(__file__).parent.parent.parent
        config_path = root_dir / 'configs' / 'example_config.yaml'
        
        self.assertTrue(
            config_path.exists(),
            "Example configuration file missing"
        )
    
    def test_example_config_valid_yaml(self):
        """Test example config is valid YAML"""
        root_dir = Path(__file__).parent.parent.parent
        config_path = root_dir / 'configs' / 'example_config.yaml'
        
        if not config_path.exists():
            self.skipTest("Example config not found")
        
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")
        
        with open(config_path) as f:
            try:
                config = yaml.safe_load(f)
                self.assertIsInstance(config, dict)
                
                # Check for expected top-level keys
                expected_keys = [
                    'base',
                    'preprocessing',
                    'feature_extraction',
                    'clustering',
                    'analysis',
                    'visualization'
                ]
                
                for key in expected_keys:
                    self.assertIn(
                        key,
                        config,
                        f"Missing configuration section: {key}"
                    )
                    
            except yaml.YAMLError as e:
                self.fail(f"Invalid YAML in example config: {e}")


class TestPackageStructure(unittest.TestCase):
    """Test package structure integrity"""
    
    def test_src_structure(self):
        """Test src/ directory structure"""
        root_dir = Path(__file__).parent.parent.parent
        src_dir = root_dir / 'src' / 'c3pro_mil'
        
        self.assertTrue(src_dir.exists(), "src/c3pro_mil directory missing")
        
        # Check expected subdirectories
        expected_dirs = [
            'utils',
            'pipeline',
            'pipeline/preprocessing',
            'pipeline/features',
            'pipeline/clustering',
            'pipeline/analysis',
            'pipeline/visualization'
        ]
        
        for dirname in expected_dirs:
            dir_path = src_dir / dirname
            self.assertTrue(
                dir_path.exists(),
                f"Missing package directory: {dirname}"
            )
            
            # Check __init__.py exists
            init_file = dir_path / '__init__.py'
            self.assertTrue(
                init_file.exists(),
                f"Missing __init__.py in {dirname}"
            )
    
    def test_tests_structure(self):
        """Test tests/ directory structure"""
        root_dir = Path(__file__).parent.parent.parent
        tests_dir = root_dir / 'tests'
        
        self.assertTrue(tests_dir.exists(), "tests/ directory missing")
        
        # Check integration tests directory
        integration_dir = tests_dir / 'integration'
        self.assertTrue(
            integration_dir.exists(),
            "tests/integration directory missing"
        )


def run_integration_tests(verbose=True):
    """
    Run all integration tests
    
    Args:
        verbose: Enable verbose output
    
    Returns:
        TestResult object
    """
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestPipelineIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestModuleIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestBackwardCompatibility))
    suite.addTests(loader.loadTestsFromTestCase(TestPerformance))
    suite.addTests(loader.loadTestsFromTestCase(TestConfiguration))
    suite.addTests(loader.loadTestsFromTestCase(TestPackageStructure))
    
    runner = unittest.TextTestRunner(verbosity=2 if verbose else 1)
    result = runner.run(suite)
    
    return result


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run C3PRO-MIL integration tests')
    parser.add_argument('--quiet', action='store_true', help='Reduce output verbosity')
    parser.add_argument('--specific', help='Run specific test class (e.g., TestPipelineIntegration)')
    
    args = parser.parse_args()
    
    if args.specific:
        # Run specific test class
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromName(f'__main__.{args.specific}')
        runner = unittest.TextTestRunner(verbosity=1 if args.quiet else 2)
        result = runner.run(suite)
    else:
        # Run all tests
        result = run_integration_tests(verbose=not args.quiet)
    
    # Exit with appropriate code
    sys.exit(0 if result.wasSuccessful() else 1)
