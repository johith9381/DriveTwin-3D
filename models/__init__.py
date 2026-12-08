"""DriveTwin-3D neural architectures, physics-informed losses, and calibrated anticipation baselines."""
from __future__ import annotations

import ctypes
from pathlib import Path

# Ensure macOS LightGBM finds scikit-learn's bundled libomp without manual DYLD_LIBRARY_PATH
_omp = Path(__file__).resolve().parent.parent / ".venv/lib/python3.9/site-packages/sklearn/.dylibs/libomp.dylib"
if _omp.exists():
    try:
        ctypes.CDLL(str(_omp))
    except OSError:
        pass
