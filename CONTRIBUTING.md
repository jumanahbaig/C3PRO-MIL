# Contributing to C3PRO-MIL

Thank you for your interest in contributing to C3PRO-MIL! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Development Workflow](#development-workflow)
- [Code Style](#code-style)
- [Testing](#testing)
- [Documentation](#documentation)
- [Submitting Changes](#submitting-changes)
- [Release Process](#release-process)

---

## Code of Conduct

### Our Pledge

We are committed to providing a welcoming and inclusive environment for all contributors.

### Expected Behavior

- Be respectful and considerate
- Welcome newcomers and help them get started
- Focus on what is best for the project and community
- Accept constructive criticism gracefully

### Unacceptable Behavior

- Harassment, discrimination, or offensive comments
- Personal attacks or trolling
- Publishing others' private information
- Any conduct that would be inappropriate in a professional setting

---

## Getting Started

### Prerequisites

Before contributing, ensure you have:

- **Python 3.8+** installed
- **Git** for version control
- **GitHub account** for submitting pull requests
- Familiarity with computational pathology concepts (helpful but not required)

### Finding Issues to Work On

1. **Good First Issues**: Look for issues tagged `good-first-issue`
2. **Help Wanted**: Issues tagged `help-wanted` need contributors
3. **Feature Requests**: Issues tagged `enhancement` are feature proposals
4. **Bug Reports**: Issues tagged `bug` are confirmed bugs

Browse issues: https://github.com/your-repo/C3PRO-MIL/issues

### Reporting Bugs

**Before reporting a bug**:
1. Search existing issues to avoid duplicates
2. Verify the bug exists in the latest version
3. Collect information about your environment

**Bug report should include**:
- Clear, descriptive title
- Steps to reproduce
- Expected vs. actual behavior
- Error messages and stack traces
- System information (OS, Python version, GPU)
- Minimal reproducible example

**Template**:
```markdown
**Description**
Brief description of the bug

**To Reproduce**
Steps to reproduce:
1. Run command: `c3pro-mil ...`
2. Error occurs at step...

**Expected Behavior**
What should have happened

**Actual Behavior**
What actually happened

**Environment**
- OS: macOS 13.0
- Python: 3.10.8
- C3PRO-MIL: 1.0.0
- GPU: NVIDIA RTX 3090

**Error Message**
```
Paste error message here
```

**Additional Context**
Any other relevant information
```

### Requesting Features

**Feature request should include**:
- Clear description of the feature
- Use case explaining why it's needed
- Proposed implementation (optional)
- Examples of usage

---

## Development Setup

### 1. Fork and Clone

```bash
# Fork the repository on GitHub, then clone your fork
git clone https://github.com/YOUR_USERNAME/C3PRO-MIL.git
cd C3PRO-MIL

# Add upstream remote
git remote add upstream https://github.com/original-repo/C3PRO-MIL.git
```

### 2. Create Development Environment

**Using conda** (recommended):
```bash
# Create environment
conda create -n c3pro-dev python=3.10
conda activate c3pro-dev

# Install dependencies
pip install -e .[dev]
```

**Using venv**:
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -e .[dev]
```

### 3. Verify Installation

```bash
# Run tests
python run_tests.py

# Check imports
python -c "import c3pro_mil; print(c3pro_mil.__version__)"

# Verify CLI
c3pro-mil --version
```

### 4. Install Pre-commit Hooks (Optional)

```bash
# Install pre-commit
pip install pre-commit

# Set up hooks
pre-commit install

# Hooks will run automatically on git commit
```

---

## Development Workflow

### 1. Create a Branch

```bash
# Update main branch
git checkout main
git pull upstream main

# Create feature branch
git checkout -b feature/your-feature-name

# Or bug fix branch
git checkout -b fix/issue-123-description
```

**Branch naming conventions**:
- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation updates
- `refactor/` - Code refactoring
- `test/` - Test additions/updates

### 2. Make Changes

Follow these guidelines:
- Write clear, self-documenting code
- Add docstrings to new functions/classes
- Include type hints where appropriate
- Update tests for new functionality
- Update documentation as needed

### 3. Test Your Changes

```bash
# Run all tests
python run_tests.py

# Run specific test file
pytest tests/unit/test_config.py

# Run with coverage
pytest --cov=src/c3pro_mil tests/

# Run integration tests
python run_tests.py --integration-only
```

### 4. Format Code

```bash
# Format with black
black src/ tests/

# Sort imports
isort src/ tests/

# Check formatting
black --check src/ tests/

# Lint with flake8
flake8 src/ tests/

# Type check with mypy
mypy src/
```

### 5. Commit Changes

```bash
# Stage changes
git add src/file.py tests/test_file.py

# Commit with descriptive message
git commit -m "Add feature: description of what was added

- Detailed point 1
- Detailed point 2
- Closes #123"
```

**Commit message format**:
```
<type>: <subject>

<body>

<footer>
```

**Types**:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code formatting (no logic change)
- `refactor`: Code refactoring
- `test`: Adding/updating tests
- `chore`: Maintenance tasks

**Example**:
```
feat: Add HDBSCAN clustering support

- Implement HDBSCANClustering class with GPU support
- Add automatic CPU fallback when cuML unavailable
- Include tests for both GPU and CPU modes
- Update documentation with usage examples

Closes #45
```

### 6. Push Changes

```bash
# Push to your fork
git push origin feature/your-feature-name
```

---

## Code Style

### Python Style Guide

Follow [PEP 8](https://pep8.org/) with these specifics:

**Formatting**:
- Line length: 100 characters (configured in pyproject.toml)
- Indentation: 4 spaces
- Use double quotes for strings
- Trailing commas in multi-line structures

**Naming Conventions**:
```python
# Classes: PascalCase
class MyClass:
    pass

# Functions/methods: snake_case
def my_function():
    pass

# Constants: UPPER_SNAKE_CASE
MAX_ITERATIONS = 100

# Private: prefix with underscore
def _internal_function():
    pass

# Module variables: snake_case
module_variable = "value"
```

**Type Hints**:
```python
from typing import List, Dict, Optional, Union
import numpy as np

def process_features(
    features: np.ndarray,
    labels: Optional[List[int]] = None,
    output_dir: str = "."
) -> Dict[str, np.ndarray]:
    """Process feature array and return results.
    
    Args:
        features: Feature array (N x D)
        labels: Optional cluster labels
        output_dir: Output directory path
        
    Returns:
        Dictionary with processed results
    """
    pass
```

**Docstrings**:
Use Google-style docstrings:

```python
def extract_features(
    image_dir: str,
    batch_size: int = 32,
    device: str = "cuda"
) -> np.ndarray:
    """Extract features from images using UNI2 model.
    
    Loads images from directory, preprocesses them, and extracts
    1536-dimensional feature embeddings using the UNI2 vision
    transformer model.
    
    Args:
        image_dir: Directory containing images
        batch_size: Number of images to process at once
        device: Device for computation ("cuda" or "cpu")
        
    Returns:
        Feature array of shape (N, 1536)
        
    Raises:
        FileNotFoundError: If image_dir doesn't exist
        ValueError: If batch_size < 1
        
    Example:
        >>> extractor = UNI2Extractor()
        >>> features = extractor.extract_features("/path/to/images")
        >>> print(features.shape)
        (1000, 1536)
    """
    pass
```

### Code Organization

**Import Order**:
```python
# Standard library
import os
import sys
from pathlib import Path

# Third-party
import numpy as np
import pandas as pd
import torch

# Local
from c3pro_mil.utils import Config
from c3pro_mil.pipeline.features import UNI2Extractor
```

**Class Structure**:
```python
class MyClass:
    """Class docstring."""
    
    # Class variables
    CLASS_CONSTANT = "value"
    
    def __init__(self, param: str):
        """Initialize instance."""
        self.param = param
        self._private_attr = None
    
    # Public methods
    def public_method(self) -> None:
        """Public method docstring."""
        pass
    
    # Private methods
    def _private_method(self) -> None:
        """Private method docstring."""
        pass
    
    # Properties
    @property
    def computed_value(self) -> int:
        """Computed property."""
        return len(self.param)
    
    # Special methods
    def __repr__(self) -> str:
        return f"MyClass(param='{self.param}')"
```

---

## Testing

### Test Structure

```
tests/
├── unit/                    # Unit tests
│   ├── test_config.py
│   ├── test_gpu_manager.py
│   └── test_logger.py
├── integration/             # Integration tests
│   └── test_pipeline.py
└── fixtures/                # Test data
    └── sample_config.yaml
```

### Writing Tests

**Unit Test Example**:
```python
import pytest
from c3pro_mil.utils import Config

class TestConfig:
    """Test Config class."""
    
    def test_load_config(self, tmp_path):
        """Test loading valid configuration."""
        # Create test config
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
        project:
          name: "TestProject"
          root_dir: "/tmp/test"
        """)
        
        # Load config
        config = Config(str(config_file))
        
        # Assert
        assert config.get("project.name") == "TestProject"
        assert config.get("project.root_dir") == "/tmp/test"
    
    def test_missing_file(self):
        """Test error handling for missing file."""
        with pytest.raises(FileNotFoundError):
            Config("/nonexistent/config.yaml")
    
    def test_invalid_yaml(self, tmp_path):
        """Test error handling for invalid YAML."""
        config_file = tmp_path / "invalid.yaml"
        config_file.write_text("invalid: yaml: content:")
        
        with pytest.raises(ValueError):
            Config(str(config_file))
```

**Integration Test Example**:
```python
from c3pro_mil.pipeline.orchestrator import PipelineOrchestrator

class TestPipelineOrchestrator:
    """Test pipeline orchestration."""
    
    def test_full_pipeline(self, sample_config, tmp_path):
        """Test running full pipeline."""
        pipeline = PipelineOrchestrator(sample_config)
        
        # Mock expensive operations
        with patch('c3pro_mil.pipeline.features.UNI2Extractor'):
            result = pipeline.run_full_pipeline()
        
        assert result['status'] == 'success'
```

### Running Tests

```bash
# All tests
python run_tests.py

# Specific test file
pytest tests/unit/test_config.py

# Specific test function
pytest tests/unit/test_config.py::TestConfig::test_load_config

# With coverage
pytest --cov=src/c3pro_mil --cov-report=html tests/

# Integration tests only
python run_tests.py --integration-only

# Verbose output
pytest -v tests/

# Stop on first failure
pytest -x tests/
```

### Test Coverage

Aim for:
- **Core utilities**: 90%+ coverage
- **Pipeline modules**: 80%+ coverage
- **Integration tests**: Key workflows covered

Check coverage:
```bash
pytest --cov=src/c3pro_mil --cov-report=term-missing tests/
```

---

## Documentation

### Updating Documentation

When making changes, update:

1. **Docstrings**: Function/class documentation
2. **API Reference**: docs/API_REFERENCE.md
3. **User Guide**: docs/USER_GUIDE.md if usage changes
4. **README**: README.md if user-facing features added
5. **CHANGELOG**: Record your changes

### Documentation Style

**Module docstrings**:
```python
"""
Feature extraction module.

This module provides classes and functions for extracting deep learning
features from histopathology images using pre-trained models.

Classes:
    UNI2Extractor: Extract features using UNI2 model
    PatchDataset: Dataset for loading image patches

Functions:
    extract_features_simple: Simple feature extraction function
"""
```

**Function docstrings**:
See [Code Style](#code-style) section for examples.

### Building Documentation

```bash
# Install sphinx (included in dev dependencies)
pip install -e .[dev]

# Build HTML documentation
cd docs
make html

# View documentation
open _build/html/index.html
```

---

## Submitting Changes

### Pull Request Process

1. **Ensure tests pass**:
   ```bash
   python run_tests.py
   black --check src/ tests/
   flake8 src/ tests/
   ```

2. **Update documentation**

3. **Create pull request** on GitHub:
   - Clear title describing the change
   - Description of what was changed and why
   - Link to related issues
   - Screenshots for UI changes

4. **PR Review**:
   - Maintainers will review your code
   - Address feedback and update PR
   - CI tests must pass

5. **Merge**:
   - Once approved, maintainers will merge
   - Your contribution will be in the next release!

### Pull Request Template

```markdown
## Description
Brief description of changes

## Motivation and Context
Why is this change needed? What problem does it solve?

## Type of Change
- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] New feature (non-breaking change adding functionality)
- [ ] Breaking change (fix or feature causing existing functionality to change)
- [ ] Documentation update

## How Has This Been Tested?
Describe tests you ran to verify changes

## Checklist
- [ ] My code follows the code style of this project
- [ ] I have updated the documentation
- [ ] I have added tests to cover my changes
- [ ] All new and existing tests pass
- [ ] I have updated the CHANGELOG

## Related Issues
Closes #123
Related to #456
```

### Code Review Guidelines

**For Authors**:
- Keep PRs focused and reasonably sized
- Respond to feedback constructively
- Update your PR based on review comments

**For Reviewers**:
- Be respectful and constructive
- Explain reasoning for requested changes
- Approve when satisfied with changes

---

## Release Process

### Version Numbering

We follow [Semantic Versioning](https://semver.org/):

- **MAJOR.MINOR.PATCH** (e.g., 1.2.3)
- **MAJOR**: Breaking changes
- **MINOR**: New features (backward compatible)
- **PATCH**: Bug fixes

### Release Checklist

1. **Update version**:
   ```python
   # src/c3pro_mil/__version__.py
   __version__ = "1.1.0"
   ```

2. **Update CHANGELOG.md**:
   ```markdown
   ## [1.1.0] - 2026-01-30
   
   ### Added
   - New HDBSCAN clustering method
   - GPU acceleration for clustering
   
   ### Changed
   - Improved feature extraction speed
   
   ### Fixed
   - Memory leak in GPU cleanup
   ```

3. **Create release branch**:
   ```bash
   git checkout -b release/1.1.0
   ```

4. **Run full test suite**:
   ```bash
   python run_tests.py
   ```

5. **Create git tag**:
   ```bash
   git tag -a v1.1.0 -m "Release version 1.1.0"
   git push origin v1.1.0
   ```

6. **Create GitHub release**:
   - Go to GitHub releases page
   - Create new release from tag
   - Add release notes from CHANGELOG

7. **Announce release**:
   - Update documentation
   - Notify users

---

## Development Tools

### Useful Commands

```bash
# Format code
black src/ tests/
isort src/ tests/

# Lint
flake8 src/ tests/

# Type check
mypy src/

# Run tests
pytest tests/

# Coverage
pytest --cov=src/c3pro_mil tests/

# Build package
python -m build

# Install locally
pip install -e .

# Uninstall
pip uninstall c3pro-mil
```

### IDE Setup

**VS Code** (recommended):
```json
// .vscode/settings.json
{
    "python.formatting.provider": "black",
    "python.linting.enabled": true,
    "python.linting.flake8Enabled": true,
    "python.testing.pytestEnabled": true,
    "editor.formatOnSave": true
}
```

**PyCharm**:
- Settings > Tools > External Tools > Add Black
- Settings > Editor > Code Style > Line length: 100
- Settings > Tools > Python Integrated Tools > Testing: pytest

---

## Getting Help

- **Documentation**: Check docs/ directory
- **Issues**: Search existing issues
- **Discussions**: GitHub Discussions for questions
- **Email**: maintainer@example.com

---

## Recognition

Contributors will be:
- Listed in CONTRIBUTORS.md
- Acknowledged in release notes
- Credited in publications (for significant contributions)

Thank you for contributing to C3PRO-MIL! 🎉
