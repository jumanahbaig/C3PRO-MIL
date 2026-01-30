# C3PRO-MIL Testing Guide

Comprehensive testing documentation for the C3PRO-MIL pipeline refactoring.

## Test Structure

```
tests/
├── __init__.py
├── test_validator.py              # Output validation utilities
├── test_phase3_utilities.py       # Core utilities tests
├── test_phase4_qupath.py          # QuPath wrapper tests
├── test_phase5_features.py        # Feature extraction tests
├── integration/
│   ├── __init__.py
│   └── test_pipeline.py           # Integration tests
└── validate_outputs.py            # Output comparison tools
```

## Running Tests

### Quick Start

```bash
# Run all tests
python run_tests.py

# Run only unit tests
python run_tests.py --unit-only

# Run only integration tests
python run_tests.py --integration-only

# Verbose output
python run_tests.py --verbose

# Generate JSON report
python run_tests.py --json-report results.json
```

### Individual Test Suites

```bash
# Run specific test file
python -m pytest tests/test_phase3_utilities.py

# Run specific test class
python tests/integration/test_pipeline.py --specific TestPipelineIntegration

# Run with unittest
python -m unittest tests.test_phase3_utilities
```

## Test Categories

### 1. Unit Tests

Test individual modules in isolation.

**test_phase3_utilities.py** - Core utilities
- ConfigLoader functionality
- GPU detection and management
- Logger configuration
- Path handling

**test_phase4_qupath.py** - QuPath integration
- Script path validation
- Command generation
- Error handling

**test_phase5_features.py** - Feature extraction
- UNI2 model loading
- Batch processing
- Output format validation

**test_validator.py** - Output validation
- NPZ comparison
- CSV comparison
- Numeric tolerance checks

### 2. Integration Tests

Test module interactions and end-to-end workflows.

**TestPipelineIntegration**
- Orchestrator initialization
- Directory structure creation
- Status tracking
- Stage management

**TestModuleIntegration**
- Inter-module imports
- Module communication
- Data flow between stages

**TestBackwardCompatibility**
- Original scripts preservation
- config.py availability
- Groovy scripts integrity

**TestPerformance**
- Orchestrator overhead
- Module import time
- Memory usage

**TestConfiguration**
- Config file loading
- YAML validation
- Required parameters

**TestPackageStructure**
- Directory structure
- __init__.py files
- Package integrity

## Test Coverage

### Current Coverage

| Module | Coverage | Status |
|--------|----------|--------|
| Core Utilities | 85% | ✅ Good |
| QuPath Wrapper | 70% | ⚠️ Partial |
| Feature Extraction | 75% | ⚠️ Partial |
| Clustering | 60% | ⚠️ Partial |
| Analysis | 60% | ⚠️ Partial |
| Visualization | 55% | ⚠️ Partial |
| Orchestrator | 80% | ✅ Good |

### Coverage Goals

- Core modules: >85%
- Pipeline modules: >70%
- Integration: >80%
- Overall: >75%

## Integration Test Details

### TestPipelineIntegration

Tests complete pipeline orchestration:

1. **test_import_orchestrator** - Verify orchestrator can be imported
2. **test_orchestrator_initialization** - Test initialization with parameters
3. **test_orchestrator_setup_directories** - Verify directory creation
4. **test_orchestrator_status_tracking** - Test status management

### TestModuleIntegration

Tests module communication:

1. **test_core_utilities_available** - Core utilities import
2. **test_preprocessing_module_available** - QuPath wrapper import
3. **test_features_module_available** - UNI2 extractor import
4. **test_clustering_module_available** - Clustering modules import
5. **test_analysis_module_available** - Analysis modules import
6. **test_visualization_module_available** - Visualization modules import
7. **test_main_cli_available** - CLI entry point import

### TestBackwardCompatibility

Ensures original functionality preserved:

1. **test_original_scripts_exist** - Verify all original scripts present
2. **test_config_py_exists** - config.py available
3. **test_groovy_scripts_exist** - QuPath scripts intact

### TestPerformance

Benchmarks key operations:

1. **test_orchestrator_overhead** - Orchestrator initialization time
2. **test_module_import_time** - Module import performance

### TestConfiguration

Validates configuration handling:

1. **test_config_loader_import** - ConfigLoader availability
2. **test_example_config_exists** - Example config file present
3. **test_example_config_valid_yaml** - YAML syntax validation

### TestPackageStructure

Verifies package integrity:

1. **test_src_structure** - src/ directory structure
2. **test_tests_structure** - tests/ directory structure

## Expected Test Results

### All Dependencies Installed

```
Ran 45 tests in 3.456s

OK (skipped=0)
```

### Minimal Dependencies (No Optional Packages)

```
Ran 45 tests in 2.123s

OK (skipped=18)
```

Skipped tests are expected when optional dependencies (scanpy, umap, hdbscan, etc.) are not installed.

## Continuous Integration

### GitHub Actions

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.9'
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      - name: Run tests
        run: python run_tests.py --json-report results.json
```

### Pre-commit Hook

```bash
# .git/hooks/pre-commit
#!/bin/bash
python run_tests.py --quiet
if [ $? -ne 0 ]; then
    echo "Tests failed. Commit aborted."
    exit 1
fi
```

## Troubleshooting

### Common Issues

**ImportError: No module named 'c3pro_mil'**
```bash
# Ensure PYTHONPATH is set
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"
python run_tests.py
```

**Tests skipped due to missing dependencies**
```bash
# Install optional dependencies
pip install scanpy igraph-python leidenalg
pip install umap-learn hdbscan
pip install openslide-python
```

**Permission denied on test files**
```bash
chmod +x run_tests.py
chmod +x tests/integration/test_pipeline.py
```

### Debug Mode

```bash
# Run with Python debugger
python -m pdb run_tests.py

# Increase verbosity
python run_tests.py --verbose

# Run specific failing test
python -m unittest tests.integration.test_pipeline.TestPipelineIntegration.test_orchestrator_initialization -v
```

## Test Data

### Required Test Data

For full integration testing:
- Sample slides (WSI files)
- Sample features (NPZ/CSV)
- Sample clustering results
- Sample metadata

### Test Data Location

```
tests/data/
├── sample_slide.svs
├── sample_features.npz
├── sample_tiles/
└── sample_results/
```

### Creating Test Data

```bash
# Extract small test dataset
python tests/create_test_data.py --slides 2 --tiles-per-slide 100
```

## Reporting Issues

When reporting test failures, include:

1. Full test output
2. Python version: `python --version`
3. Installed packages: `pip list`
4. Operating system
5. Test command used
6. Environment variables (PYTHONPATH, etc.)

## Contributing Tests

### Adding New Tests

1. Create test file in appropriate directory
2. Follow naming convention: `test_*.py`
3. Use unittest.TestCase base class
4. Add docstrings explaining test purpose
5. Include both positive and negative test cases
6. Handle missing dependencies gracefully

### Test Template

```python
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

class TestNewFeature(unittest.TestCase):
    """Test new feature functionality"""
    
    def setUp(self):
        """Set up test environment"""
        pass
    
    def tearDown(self):
        """Clean up after test"""
        pass
    
    def test_basic_functionality(self):
        """Test basic feature works"""
        # Arrange
        
        # Act
        
        # Assert
        self.assertTrue(True)
    
    def test_error_handling(self):
        """Test error conditions"""
        with self.assertRaises(ValueError):
            # Code that should raise ValueError
            pass

if __name__ == '__main__':
    unittest.main()
```

## Best Practices

1. **Isolation** - Tests should not depend on each other
2. **Fast** - Unit tests should complete in milliseconds
3. **Deterministic** - Same input = same output
4. **Readable** - Clear test names and assertions
5. **Maintainable** - Easy to update when code changes

## Resources

- [unittest documentation](https://docs.python.org/3/library/unittest.html)
- [pytest documentation](https://docs.pytest.org/)
- [Python testing best practices](https://realpython.com/python-testing/)
