"""
tests/conftest.py
-----------------
Shared pytest fixtures and path setup for all tests.
"""

import sys
from pathlib import Path

# Allow tests to import from src/
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
