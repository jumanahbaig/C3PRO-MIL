"""
QuPath script execution wrapper

Provides Python interface to execute QuPath Groovy scripts.
Maintains backward compatibility with existing shell scripts.
"""

import subprocess
import shutil
from pathlib import Path
from typing import Optional, List, Dict, Union
import warnings


class QuPathRunner:
    """
    Execute QuPath Groovy scripts from Python
    
    Wraps QuPath command-line execution with:
    - Script validation
    - Version detection (0.5.1 GPU vs 0.6.0 CPU)
    - Subprocess management
    - Error handling and logging
    
    Example:
        runner = QuPathRunner()
        
        # Create project
        runner.create_project('/path/to/images')
        
        # Run cell detection
        runner.detect_cells(
            project_path='/path/to/project.qpproj',
            model_path='models/stardist.pb',
            use_gpu=True
        )
    """
    
    def __init__(
        self,
        qupath_path: Optional[Path] = None,
        script_dir: Optional[Path] = None,
        verbose: bool = False
    ):
        """
        Initialize QuPath runner
        
        Args:
            qupath_path: Path to QuPath executable (auto-detect if None)
            script_dir: Directory containing Groovy scripts (defaults to package scripts)
            verbose: Enable verbose output
        """
        self.verbose = verbose
        
        # Set script directory (package scripts by default)
        if script_dir is None:
            # Get package directory
            package_dir = Path(__file__).parent.parent.parent
            self.script_dir = package_dir / 'qupath_scripts'
        else:
            self.script_dir = Path(script_dir)
        
        if not self.script_dir.exists():
            raise FileNotFoundError(f"Script directory not found: {self.script_dir}")
        
        # Detect or set QuPath path
        self.qupath_path = self._find_qupath(qupath_path)
        self.qupath_version = self._detect_version() if self.qupath_path else None
        
        if self.verbose and self.qupath_path:
            print(f"QuPath found: {self.qupath_path}")
            print(f"QuPath version: {self.qupath_version}")
    
    def _find_qupath(self, custom_path: Optional[Path] = None) -> Optional[Path]:
        """
        Find QuPath executable
        
        Searches:
        1. Custom path if provided
        2. Environment variable QUPATH_PATH
        3. Common installation locations
        
        Args:
            custom_path: User-specified QuPath path
        
        Returns:
            Path to QuPath executable or None if not found
        """
        import os
        
        # Check custom path
        if custom_path is not None:
            path = Path(custom_path)
            if path.exists():
                return path
            else:
                warnings.warn(f"Custom QuPath path not found: {custom_path}")
        
        # Check environment variable
        env_path = os.environ.get('QUPATH_PATH')
        if env_path:
            path = Path(env_path)
            if path.exists():
                return path
        
        # Check common locations (platform-specific)
        common_paths = []
        
        # macOS
        common_paths.extend([
            Path('/Applications/QuPath.app/Contents/MacOS/QuPath'),
            Path('/Applications/QuPath-0.6.0.app/Contents/MacOS/QuPath'),
            Path('/Applications/QuPath-0.5.1.app/Contents/MacOS/QuPath'),
        ])
        
        # Linux
        common_paths.extend([
            Path('/opt/QuPath/bin/QuPath'),
            Path('/usr/local/QuPath/bin/QuPath'),
            Path.home() / 'QuPath/bin/QuPath',
        ])
        
        # Windows
        common_paths.extend([
            Path('C:/Program Files/QuPath/QuPath.exe'),
            Path('C:/Program Files/QuPath-0.6.0/QuPath.exe'),
        ])
        
        for path in common_paths:
            if path.exists():
                return path
        
        # Not found
        warnings.warn(
            "QuPath not found. Install QuPath or set QUPATH_PATH environment variable. "
            "QuPathRunner will operate in dry-run mode."
        )
        return None
    
    def _detect_version(self) -> Optional[str]:
        """
        Detect QuPath version
        
        Returns:
            Version string (e.g., '0.6.0', '0.5.1') or None
        """
        if self.qupath_path is None:
            return None
        
        try:
            result = subprocess.run(
                [str(self.qupath_path), '--version'],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode == 0:
                # Parse version from output
                output = result.stdout + result.stderr
                # Look for version pattern (e.g., "QuPath 0.6.0")
                import re
                match = re.search(r'QuPath\s+v?(\d+\.\d+\.\d+)', output, re.IGNORECASE)
                if match:
                    return match.group(1)
        except:
            pass
        
        return None
    
    def run_script(
        self,
        script_name: str,
        args: Optional[List[str]] = None,
        project_path: Optional[Path] = None,
        dry_run: bool = False
    ) -> subprocess.CompletedProcess:
        """
        Execute a QuPath Groovy script
        
        Args:
            script_name: Name of script file (e.g., '00_create_project.groovy')
            args: Arguments to pass to script (via --args)
            project_path: Path to QuPath project (if script requires project)
            dry_run: Print command without executing
        
        Returns:
            CompletedProcess object with returncode, stdout, stderr
        
        Raises:
            FileNotFoundError: If script or QuPath not found
            subprocess.CalledProcessError: If script execution fails
        """
        # Resolve script path
        script_path = self.script_dir / script_name
        if not script_path.exists():
            raise FileNotFoundError(f"Script not found: {script_path}")
        
        # Build command
        if self.qupath_path is None:
            if not dry_run:
                raise RuntimeError(
                    "QuPath not found. Install QuPath or set QUPATH_PATH. "
                    "Use dry_run=True to see command without executing."
                )
            # Use placeholder for dry-run
            cmd = ['qupath']
        else:
            cmd = [str(self.qupath_path)]
        
        # Add script
        cmd.extend(['script', str(script_path)])
        
        # Add project if specified
        if project_path is not None:
            cmd.extend(['--project', str(project_path)])
        
        # Add arguments
        if args:
            cmd.append('--args')
            cmd.extend([str(arg) for arg in args])
        
        if self.verbose or dry_run:
            print(f"Command: {' '.join(cmd)}")
        
        if dry_run:
            # Return mock result
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="[DRY RUN] Command not executed",
                stderr=""
            )
        
        # Execute
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout
        )
        
        if self.verbose:
            if result.stdout:
                print("STDOUT:", result.stdout)
            if result.stderr:
                print("STDERR:", result.stderr)
        
        # Check for errors
        if result.returncode != 0:
            raise subprocess.CalledProcessError(
                result.returncode,
                cmd,
                result.stdout,
                result.stderr
            )
        
        return result
    
    def create_project(
        self,
        image_dir: Path,
        output_dir: Optional[Path] = None,
        dry_run: bool = False
    ) -> Path:
        """
        Create QuPath project from image directory
        
        Executes: 00_create_project.groovy
        
        Args:
            image_dir: Directory containing images
            output_dir: Where to create project (defaults to image_dir)
            dry_run: Print command without executing
        
        Returns:
            Path to created .qpproj file
        """
        if output_dir is None:
            output_dir = image_dir
        
        result = self.run_script(
            '00_create_project.groovy',
            args=[str(output_dir)],
            dry_run=dry_run
        )
        
        # Expected project path
        project_path = Path(output_dir) / 'QuPathProject' / 'project.qpproj'
        
        if self.verbose:
            print(f"Project created: {project_path}")
        
        return project_path
    
    def import_geojson(
        self,
        project_path: Path,
        dry_run: bool = False
    ) -> subprocess.CompletedProcess:
        """
        Import Trident GeoJSON annotations
        
        Executes: 00a_import_trident_geojson.groovy
        
        Args:
            project_path: Path to .qpproj file
            dry_run: Print command without executing
        
        Returns:
            CompletedProcess result
        """
        return self.run_script(
            '00a_import_trident_geojson.groovy',
            project_path=project_path,
            dry_run=dry_run
        )
    
    def export_qc_thumbnails(
        self,
        project_path: Path,
        annotated: bool = True,
        dry_run: bool = False
    ) -> subprocess.CompletedProcess:
        """
        Export QC thumbnails
        
        Executes: 00b_export_annotated_thumbnails_qc.groovy or
                  00c_export_cell_detection_qc_thumbnails.groovy
        
        Args:
            project_path: Path to .qpproj file
            annotated: Export annotated (True) or cell detection (False) thumbnails
            dry_run: Print command without executing
        
        Returns:
            CompletedProcess result
        """
        script = ('00b_export_annotated_thumbnails_qc.groovy' if annotated
                  else '00c_export_cell_detection_qc_thumbnails.groovy')
        
        return self.run_script(
            script,
            project_path=project_path,
            dry_run=dry_run
        )
    
    def detect_cells(
        self,
        project_path: Path,
        model_path: Path,
        use_gpu: bool = False,
        shell_compatible: bool = False,
        dry_run: bool = False
    ) -> subprocess.CompletedProcess:
        """
        Run StarDist cell detection
        
        Executes: 01_he_stardist_cell_segmentation_*.groovy
        
        Args:
            project_path: Path to .qpproj file
            model_path: Path to StarDist model (.pb file)
            use_gpu: Use GPU version (requires QuPath 0.5.1)
            shell_compatible: Use shell-compatible version
            dry_run: Print command without executing
        
        Returns:
            CompletedProcess result
        """
        # Choose script variant
        if shell_compatible:
            script = '01_he_stardist_cell_segmentation_shell_compatible.groovy'
        elif use_gpu:
            script = '01_he_stardist_cell_segmentation_gpu.groovy'
        else:
            script = '01_he_stardist_cell_segmentation_cpu.groovy'
        
        return self.run_script(
            script,
            args=[str(model_path)],
            project_path=project_path,
            dry_run=dry_run
        )
    
    def export_tiles(
        self,
        project_path: Path,
        output_dir: Path,
        tile_size: int = 224,
        shell_compatible: bool = False,
        dry_run: bool = False
    ) -> subprocess.CompletedProcess:
        """
        Export cell tiles as JPEGs
        
        Executes: 02_he_wsubfolder_jpg_cell_tile_224x224_*.groovy
        
        Args:
            project_path: Path to .qpproj file
            output_dir: Where to save tiles
            tile_size: Tile size in pixels (default: 224)
            shell_compatible: Use shell-compatible version
            dry_run: Print command without executing
        
        Returns:
            CompletedProcess result
        """
        script = ('02_he_wsubfolder_jpg_cell_tile_224x224_shell_compatible.groovy'
                  if shell_compatible
                  else '02_he_wsubfolder_jpg_cell_tile_224x224_qupath.groovy')
        
        return self.run_script(
            script,
            args=[str(output_dir), str(tile_size)],
            project_path=project_path,
            dry_run=dry_run
        )
    
    def list_scripts(self) -> List[str]:
        """
        List available Groovy scripts
        
        Returns:
            List of script names
        """
        scripts = sorted(self.script_dir.glob('*.groovy'))
        return [s.name for s in scripts]
    
    def get_script_path(self, script_name: str) -> Path:
        """
        Get full path to script
        
        Args:
            script_name: Name of script file
        
        Returns:
            Full path to script
        """
        return self.script_dir / script_name
    
    def __repr__(self):
        qupath_status = "found" if self.qupath_path else "not found"
        version = f"v{self.qupath_version}" if self.qupath_version else "unknown"
        return f"QuPathRunner(qupath={qupath_status}, version={version}, scripts={len(self.list_scripts())})"


# Convenience function for backward compatibility
def run_qupath_script(script_name: str, **kwargs):
    """
    Run QuPath script (legacy function)
    
    Args:
        script_name: Name of Groovy script
        **kwargs: Arguments passed to QuPathRunner.run_script()
    
    Returns:
        CompletedProcess result
    """
    runner = QuPathRunner()
    return runner.run_script(script_name, **kwargs)
