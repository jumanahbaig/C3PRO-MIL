"""
Centralized logging utilities

Provides consistent logging across all pipeline modules with:
- File and console handlers
- Timestamp formatting
- Per-module loggers
- Configurable log levels
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


def setup_logger(
    name: str,
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
    console: bool = True,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Setup a logger with file and/or console handlers
    
    Args:
        name: Logger name (usually __name__ or module name)
        log_file: Path to log file (optional)
        level: Logging level (default: INFO)
        console: Enable console logging (default: True)
        format_string: Custom format string (optional)
    
    Returns:
        Configured logger instance
    
    Example:
        logger = setup_logger(__name__, log_file=Path('logs/pipeline.log'))
        logger.info("Starting processing")
        logger.error("Failed to load data", exc_info=True)
    """
    
    # Get or create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Prevent duplicate handlers
    if logger.handlers:
        return logger
    
    # Default format: timestamp - name - level - message
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    formatter = logging.Formatter(format_string, datefmt='%Y-%m-%d %H:%M:%S')
    
    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get existing logger or create with defaults
    
    Args:
        name: Logger name
    
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    
    # If no handlers, setup with defaults
    if not logger.handlers:
        setup_logger(name)
    
    return logger


class LoggerContext:
    """
    Context manager for temporary logger configuration
    
    Example:
        with LoggerContext('my_module', level=logging.DEBUG):
            # Temporary debug logging
            process_data()
        # Returns to original level
    """
    
    def __init__(self, name: str, level: Optional[int] = None, log_file: Optional[Path] = None):
        self.logger = logging.getLogger(name)
        self.original_level = self.logger.level
        self.original_handlers = self.logger.handlers.copy()
        self.temp_level = level
        self.temp_file = log_file
    
    def __enter__(self):
        if self.temp_level is not None:
            self.logger.setLevel(self.temp_level)
        
        if self.temp_file is not None:
            handler = logging.FileHandler(self.temp_file)
            handler.setFormatter(
                logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            )
            self.logger.addHandler(handler)
        
        return self.logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.setLevel(self.original_level)
        
        # Remove temporary handlers
        current_handlers = self.logger.handlers.copy()
        for handler in current_handlers:
            if handler not in self.original_handlers:
                self.logger.removeHandler(handler)
                handler.close()


def create_timestamped_log(base_name: str, log_dir: Path) -> Path:
    """
    Create log file with timestamp
    
    Args:
        base_name: Base name for log file (e.g., 'pipeline')
        log_dir: Directory for log files
    
    Returns:
        Path to timestamped log file
    
    Example:
        log_path = create_timestamped_log('clustering', Path('logs'))
        # Returns: logs/clustering_2024-01-15_14-30-00.log
    """
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{base_name}_{timestamp}.log"


def log_system_info(logger: logging.Logger):
    """
    Log system information (Python version, packages, GPU, etc.)
    
    Args:
        logger: Logger instance
    """
    import sys
    import platform
    
    logger.info("=" * 60)
    logger.info("SYSTEM INFORMATION")
    logger.info("=" * 60)
    logger.info(f"Python version: {sys.version}")
    logger.info(f"Platform: {platform.platform()}")
    logger.info(f"Processor: {platform.processor()}")
    
    # GPU info
    try:
        from .gpu_manager import GPUManager
        gpu = GPUManager()
        if gpu.available:
            logger.info(f"GPU: {gpu.n_gpus} device(s), {gpu.memory_gb}GB")
            for info in gpu.gpu_info:
                logger.info(f"  - GPU {info['index']}: {info['name']}")
        else:
            logger.info("GPU: Not available")
    except:
        logger.info("GPU: Detection failed")
    
    # Key packages
    packages = ['numpy', 'pandas', 'torch', 'scanpy', 'cupy']
    logger.info("\nPackage versions:")
    for pkg in packages:
        try:
            mod = __import__(pkg)
            version = getattr(mod, '__version__', 'unknown')
            logger.info(f"  {pkg}: {version}")
        except ImportError:
            logger.info(f"  {pkg}: not installed")
    
    logger.info("=" * 60)


def log_progress(logger: logging.Logger, current: int, total: int, prefix: str = "Progress"):
    """
    Log progress with percentage
    
    Args:
        logger: Logger instance
        current: Current iteration
        total: Total iterations
        prefix: Message prefix
    
    Example:
        for i, item in enumerate(items):
            log_progress(logger, i+1, len(items), "Processing")
            process(item)
    """
    percent = (current / total) * 100
    logger.info(f"{prefix}: {current}/{total} ({percent:.1f}%)")


def log_error_with_context(logger: logging.Logger, error: Exception, context: dict):
    """
    Log error with additional context
    
    Args:
        logger: Logger instance
        error: Exception that occurred
        context: Dict with context information
    
    Example:
        try:
            process_file(path)
        except Exception as e:
            log_error_with_context(logger, e, {
                'file': path,
                'step': 'processing',
                'attempt': retry_count
            })
    """
    logger.error(f"Error: {type(error).__name__}: {error}")
    logger.error("Context:")
    for key, value in context.items():
        logger.error(f"  {key}: {value}")
    logger.error("Traceback:", exc_info=True)


# Module-level default logger
_default_logger = None

def get_default_logger() -> logging.Logger:
    """Get or create default pipeline logger"""
    global _default_logger
    if _default_logger is None:
        _default_logger = setup_logger('c3pro_mil')
    return _default_logger
