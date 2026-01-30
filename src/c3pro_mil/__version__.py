"""
C3PRO-MIL Package Version Information
"""

__version__ = '1.0.0'
__author__ = 'C3PRO-MIL Team'
__email__ = 'your.email@example.com'
__license__ = 'MIT'
__url__ = 'https://github.com/your-repo/C3PRO-MIL'

# Version components
VERSION_MAJOR = 1
VERSION_MINOR = 0
VERSION_PATCH = 0
VERSION_INFO = (VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH)

# Build metadata (can be updated by CI/CD)
__build__ = 'release'
__git_hash__ = 'unknown'
__build_date__ = '2026-01-30'

def get_version():
    """Return the version string"""
    return __version__

def get_version_info():
    """Return the version tuple"""
    return VERSION_INFO

def get_full_version():
    """Return the full version string with build metadata"""
    version = __version__
    if __build__ != 'release':
        version += f'+{__build__}'
    if __git_hash__ != 'unknown':
        version += f'.{__git_hash__[:7]}'
    return version

# Package metadata
__all__ = [
    '__version__',
    '__author__',
    '__email__',
    '__license__',
    '__url__',
    'get_version',
    'get_version_info',
    'get_full_version',
]
