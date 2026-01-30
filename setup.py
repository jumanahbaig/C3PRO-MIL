#!/usr/bin/env python3
"""
C3PRO-MIL Setup Script

Installation:
    pip install -e .                    # Development install
    pip install -e .[all]                # With all optional dependencies
    pip install -e .[dev]                # With development tools
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read long description from README
readme_file = Path(__file__).parent / "README.md"
long_description = ""
if readme_file.exists():
    with open(readme_file, encoding='utf-8') as f:
        long_description = f.read()

# Core dependencies - minimal requirements for basic functionality
CORE_REQUIREMENTS = [
    'numpy>=1.20.0',
    'pandas>=1.3.0',
    'scikit-learn>=1.0.0',
    'matplotlib>=3.4.0',
    'Pillow>=9.0.0',
    'tqdm>=4.60.0',
    'scipy>=1.7.0',
]

# Feature extraction dependencies
FEATURES_REQUIREMENTS = [
    'torch>=2.0.0',
    'torchvision>=0.15.0',
    'timm>=0.9.0',
    'huggingface-hub>=0.16.0',
]

# Clustering dependencies
CLUSTERING_REQUIREMENTS = [
    'scanpy>=1.9.0',
    'igraph>=0.10.0',
    'leidenalg>=0.9.0',
    'umap-learn>=0.5.0',
    'hdbscan>=0.8.0',
]

# Analysis dependencies
ANALYSIS_REQUIREMENTS = [
    'seaborn>=0.11.0',
    'statsmodels>=0.13.0',
    'xgboost>=1.6.0',
    'shap>=0.41.0',
    'lifelines>=0.27.0',
    'plotly>=5.0.0',
    'optuna>=3.0.0',
]

# Visualization dependencies
VISUALIZATION_REQUIREMENTS = [
    'openslide-python>=1.2.0',
    'opencv-python>=4.5.0',
]

# GPU acceleration (optional)
GPU_REQUIREMENTS = [
    'cupy>=10.0.0',
    'cuml>=22.0.0',
    'cudf>=22.0.0',
]

# Development and testing
DEV_REQUIREMENTS = [
    'pytest>=7.0.0',
    'pytest-cov>=3.0.0',
    'black>=22.0.0',
    'flake8>=4.0.0',
    'mypy>=0.950',
    'isort>=5.10.0',
    'sphinx>=4.5.0',
    'sphinx-rtd-theme>=1.0.0',
]

# Configuration file support
CONFIG_REQUIREMENTS = [
    'pyyaml>=6.0',
]

setup(
    name='c3pro-mil',
    version='1.0.0',
    author='C3PRO-MIL Team',
    author_email='your.email@example.com',
    description='Computational Pathology Pipeline for Multiple Instance Learning',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/your-repo/C3PRO-MIL',
    
    # Package discovery
    package_dir={'': 'src'},
    packages=find_packages(where='src'),
    
    # Include non-Python files
    include_package_data=True,
    package_data={
        'c3pro_mil': [
            'pipeline/preprocessing/groovy/*.groovy',
        ],
    },
    
    # Python version requirement
    python_requires='>=3.8',
    
    # Core dependencies (always installed)
    install_requires=CORE_REQUIREMENTS + CONFIG_REQUIREMENTS,
    
    # Optional dependencies
    extras_require={
        # Individual feature groups
        'features': FEATURES_REQUIREMENTS,
        'clustering': CLUSTERING_REQUIREMENTS,
        'analysis': ANALYSIS_REQUIREMENTS,
        'visualization': VISUALIZATION_REQUIREMENTS,
        'gpu': GPU_REQUIREMENTS,
        'dev': DEV_REQUIREMENTS,
        
        # Convenient bundles
        'all': (
            FEATURES_REQUIREMENTS +
            CLUSTERING_REQUIREMENTS +
            ANALYSIS_REQUIREMENTS +
            VISUALIZATION_REQUIREMENTS +
            CONFIG_REQUIREMENTS
        ),
        'pipeline': (
            FEATURES_REQUIREMENTS +
            CLUSTERING_REQUIREMENTS
        ),
    },
    
    # Entry points for command-line scripts
    entry_points={
        'console_scripts': [
            'c3pro-mil=main:main',
        ],
    },
    
    # Classifiers for PyPI
    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Bio-Informatics',
        'Topic :: Scientific/Engineering :: Image Processing',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Operating System :: OS Independent',
    ],
    
    # Keywords for discovery
    keywords=[
        'computational-pathology',
        'multiple-instance-learning',
        'histopathology',
        'deep-learning',
        'pancreatic-cancer',
        'digital-pathology',
    ],
    
    # Project URLs
    project_urls={
        'Documentation': 'https://c3pro-mil.readthedocs.io/',
        'Source': 'https://github.com/your-repo/C3PRO-MIL',
        'Bug Reports': 'https://github.com/your-repo/C3PRO-MIL/issues',
    },
)
