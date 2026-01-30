#!/usr/bin/env python3
"""
C3PRO-MIL Dependency Checker

Verifies all required and optional dependencies are installed
and provides recommendations for missing packages.
"""

import sys
import importlib
from typing import Dict, List, Tuple
from collections import defaultdict

# ANSI colors
RED = "\033[0;31m"
GREEN = "\033[0;32m"
YELLOW = "\033[1;33m"
BLUE = "\033[0;34m"
NC = "\033[0m"  # No Color


def print_header(text: str) -> None:
    """Print section header."""
    print(f"\n{BLUE}{'=' * 60}{NC}")
    print(f"{BLUE}{text}{NC}")
    print(f"{BLUE}{'=' * 60}{NC}\n")


def print_success(text: str) -> None:
    """Print success message."""
    print(f"{GREEN}✓{NC} {text}")


def print_warning(text: str) -> None:
    """Print warning message."""
    print(f"{YELLOW}⚠{NC} {text}")


def print_error(text: str) -> None:
    """Print error message."""
    print(f"{RED}✗{NC} {text}")


def print_info(text: str) -> None:
    """Print info message."""
    print(f"{BLUE}ℹ{NC} {text}")


def check_package(package_name: str, import_name: str = None) -> Tuple[bool, str]:
    """
    Check if a package is installed.
    
    Args:
        package_name: Package name for pip
        import_name: Import name (if different from package_name)
    
    Returns:
        (installed, version) tuple
    """
    if import_name is None:
        import_name = package_name
    
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, "__version__", "unknown")
        return True, version
    except ImportError:
        return False, None


def check_core_dependencies() -> Dict[str, Tuple[bool, str]]:
    """Check core dependencies."""
    print_header("Core Dependencies")
    
    core_packages = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit-learn": "sklearn",
        "matplotlib": "matplotlib",
        "pillow": "PIL",
        "tqdm": "tqdm",
        "scipy": "scipy",
        "pyyaml": "yaml",
    }
    
    results = {}
    all_installed = True
    
    for pkg_name, import_name in core_packages.items():
        installed, version = check_package(pkg_name, import_name)
        results[pkg_name] = (installed, version)
        
        if installed:
            print_success(f"{pkg_name:20s} {version}")
        else:
            print_error(f"{pkg_name:20s} NOT INSTALLED")
            all_installed = False
    
    if not all_installed:
        print_warning("\nInstall core dependencies with:")
        print_info("  pip install -e .")
    
    return results


def check_feature_dependencies() -> Dict[str, Tuple[bool, str]]:
    """Check feature extraction dependencies."""
    print_header("Feature Extraction Dependencies")
    
    feature_packages = {
        "torch": "torch",
        "torchvision": "torchvision",
        "timm": "timm",
        "huggingface-hub": "huggingface_hub",
    }
    
    results = {}
    all_installed = True
    
    for pkg_name, import_name in feature_packages.items():
        installed, version = check_package(pkg_name, import_name)
        results[pkg_name] = (installed, version)
        
        if installed:
            print_success(f"{pkg_name:20s} {version}")
        else:
            print_warning(f"{pkg_name:20s} NOT INSTALLED")
            all_installed = False
    
    if not all_installed:
        print_warning("\nInstall feature extraction dependencies with:")
        print_info("  pip install -e .[features]")
    
    return results


def check_clustering_dependencies() -> Dict[str, Tuple[bool, str]]:
    """Check clustering dependencies."""
    print_header("Clustering Dependencies")
    
    clustering_packages = {
        "scanpy": "scanpy",
        "igraph": "igraph",
        "leidenalg": "leidenalg",
        "umap-learn": "umap",
        "hdbscan": "hdbscan",
    }
    
    results = {}
    all_installed = True
    
    for pkg_name, import_name in clustering_packages.items():
        installed, version = check_package(pkg_name, import_name)
        results[pkg_name] = (installed, version)
        
        if installed:
            print_success(f"{pkg_name:20s} {version}")
        else:
            print_warning(f"{pkg_name:20s} NOT INSTALLED")
            all_installed = False
    
    if not all_installed:
        print_warning("\nInstall clustering dependencies with:")
        print_info("  pip install -e .[clustering]")
    
    return results


def check_analysis_dependencies() -> Dict[str, Tuple[bool, str]]:
    """Check analysis dependencies."""
    print_header("Analysis Dependencies")
    
    analysis_packages = {
        "seaborn": "seaborn",
        "xgboost": "xgboost",
        "shap": "shap",
        "lifelines": "lifelines",
        "plotly": "plotly",
        "optuna": "optuna",
    }
    
    results = {}
    all_installed = True
    
    for pkg_name, import_name in analysis_packages.items():
        installed, version = check_package(pkg_name, import_name)
        results[pkg_name] = (installed, version)
        
        if installed:
            print_success(f"{pkg_name:20s} {version}")
        else:
            print_warning(f"{pkg_name:20s} NOT INSTALLED")
            all_installed = False
    
    if not all_installed:
        print_warning("\nInstall analysis dependencies with:")
        print_info("  pip install -e .[analysis]")
    
    return results


def check_visualization_dependencies() -> Dict[str, Tuple[bool, str]]:
    """Check visualization dependencies."""
    print_header("Visualization Dependencies")
    
    viz_packages = {
        "openslide-python": "openslide",
        "opencv-python": "cv2",
    }
    
    results = {}
    all_installed = True
    
    for pkg_name, import_name in viz_packages.items():
        installed, version = check_package(pkg_name, import_name)
        results[pkg_name] = (installed, version)
        
        if installed:
            print_success(f"{pkg_name:20s} {version}")
        else:
            print_warning(f"{pkg_name:20s} NOT INSTALLED")
            all_installed = False
    
    if not all_installed:
        print_warning("\nInstall visualization dependencies with:")
        print_info("  pip install -e .[visualization]")
    
    return results


def check_gpu_dependencies() -> Dict[str, Tuple[bool, str]]:
    """Check GPU acceleration dependencies."""
    print_header("GPU Acceleration Dependencies (Optional)")
    
    gpu_packages = {
        "cupy": "cupy",
        "cuml": "cuml",
        "cudf": "cudf",
    }
    
    results = {}
    
    for pkg_name, import_name in gpu_packages.items():
        installed, version = check_package(pkg_name, import_name)
        results[pkg_name] = (installed, version)
        
        if installed:
            print_success(f"{pkg_name:20s} {version}")
        else:
            print_info(f"{pkg_name:20s} NOT INSTALLED (optional)")
    
    # Check CUDA availability
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            cuda_version = torch.version.cuda
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0) if device_count > 0 else "N/A"
            print_success(f"PyTorch CUDA:        Available (CUDA {cuda_version})")
            print_success(f"GPU Device:          {device_name}")
            print_success(f"GPU Count:           {device_count}")
        else:
            print_info("PyTorch CUDA:        Not available")
    except ImportError:
        print_info("PyTorch:             Not installed")
    
    return results


def check_dev_dependencies() -> Dict[str, Tuple[bool, str]]:
    """Check development dependencies."""
    print_header("Development Dependencies (Optional)")
    
    dev_packages = {
        "pytest": "pytest",
        "black": "black",
        "flake8": "flake8",
        "mypy": "mypy",
        "sphinx": "sphinx",
        "isort": "isort",
    }
    
    results = {}
    
    for pkg_name, import_name in dev_packages.items():
        installed, version = check_package(pkg_name, import_name)
        results[pkg_name] = (installed, version)
        
        if installed:
            print_success(f"{pkg_name:20s} {version}")
        else:
            print_info(f"{pkg_name:20s} NOT INSTALLED (optional)")
    
    return results


def check_c3pro_mil() -> bool:
    """Check if C3PRO-MIL is installed."""
    print_header("C3PRO-MIL Installation")
    
    try:
        import c3pro_mil
        version = c3pro_mil.__version__
        print_success(f"C3PRO-MIL installed: v{version}")
        
        # Check package structure
        from c3pro_mil import utils, pipeline
        print_success("Package structure: OK")
        
        return True
    except ImportError as e:
        print_error(f"C3PRO-MIL not installed: {e}")
        print_warning("\nInstall with:")
        print_info("  pip install -e .")
        return False


def print_summary(all_results: Dict[str, Dict[str, Tuple[bool, str]]]) -> None:
    """Print dependency summary."""
    print_header("Summary")
    
    total_packages = 0
    installed_packages = 0
    
    for category, results in all_results.items():
        total = len(results)
        installed = sum(1 for installed, _ in results.values() if installed)
        total_packages += total
        installed_packages += installed
        
        if installed == total:
            print_success(f"{category:30s} {installed}/{total} ✓")
        else:
            print_warning(f"{category:30s} {installed}/{total}")
    
    print("\n" + "=" * 60)
    coverage = (installed_packages / total_packages * 100) if total_packages > 0 else 0
    print(f"Total: {installed_packages}/{total_packages} ({coverage:.1f}%)")
    
    if coverage == 100:
        print_success("\n✓ All dependencies installed!")
    elif coverage >= 80:
        print_success("\n✓ Core dependencies installed")
        print_info("Optional packages missing (not required)")
    else:
        print_warning("\n⚠ Missing required dependencies")
        print_info("\nInstall all dependencies with:")
        print_info("  pip install -e .[all]")


def main():
    """Main dependency check."""
    print(f"\n{BLUE}C3PRO-MIL Dependency Checker{NC}")
    print(f"{BLUE}Version: 1.0.0{NC}\n")
    
    # Check C3PRO-MIL installation
    c3pro_installed = check_c3pro_mil()
    
    # Check all dependencies
    all_results = {
        "Core": check_core_dependencies(),
        "Feature Extraction": check_feature_dependencies(),
        "Clustering": check_clustering_dependencies(),
        "Analysis": check_analysis_dependencies(),
        "Visualization": check_visualization_dependencies(),
        "GPU Acceleration": check_gpu_dependencies(),
        "Development": check_dev_dependencies(),
    }
    
    # Print summary
    print_summary(all_results)
    
    # Exit code
    if not c3pro_installed:
        sys.exit(1)
    
    # Check if core dependencies are installed
    core_missing = sum(1 for installed, _ in all_results["Core"].values() if not installed)
    if core_missing > 0:
        sys.exit(1)
    
    sys.exit(0)


if __name__ == "__main__":
    main()
