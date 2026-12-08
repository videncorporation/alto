"""
Pytest root config. Adds the project root to sys.path so `import alto` works
without installing the package. Robot Framework tests in Tests/ are excluded
from pytest collection via the testpaths setting in pytest.ini.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
