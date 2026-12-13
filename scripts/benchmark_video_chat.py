"""Compatibility entry point for the current Groq/Luna/Piper benchmark.

Requires --live --allow-groq --allow-luna; never silently uploads speech or
uses plan allowance. Historical local-model BENCHMARK.json remains untouched.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_video_luna import main

if __name__ == '__main__':
    main()
