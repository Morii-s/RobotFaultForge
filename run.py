"""Compatibility entry point for the classifier.

Use classifier/run.py for the organized project layout.
"""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / 'classifier' / 'run.py'), run_name='__main__')
