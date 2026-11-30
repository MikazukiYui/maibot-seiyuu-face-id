"""Run isolated unit tests; no photos, model weights or online model quota needed."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(not result.wasSuccessful())
