"""
Enable running C3PRO-MIL as a module: python -m c3pro_mil
"""

import sys
from pathlib import Path

# Add parent directory to path so we can import main
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from main import main

if __name__ == '__main__':
    sys.exit(main())
