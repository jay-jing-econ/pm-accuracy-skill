"""Import LightGBM, working around a missing OpenMP runtime on macOS.

LightGBM's macOS wheel links against libomp but does not ship it. If the
import fails and scikit-learn's bundled copy is available, re-run the current
script once with that directory on the dynamic-library path.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def get():
    try:
        import lightgbm

        return lightgbm
    except OSError:
        if os.environ.get("PMSKILL_LGB_REEXEC"):
            raise
        import sklearn

        dylibs = Path(sklearn.__file__).parent / ".dylibs"
        if not (dylibs / "libomp.dylib").exists():
            raise
        env = dict(os.environ, PMSKILL_LGB_REEXEC="1",
                   DYLD_LIBRARY_PATH=f"{dylibs}:{os.environ.get('DYLD_LIBRARY_PATH', '')}")
        os.execve(sys.executable, [sys.executable, *sys.argv], env)


LGB_BASE = dict(objective="binary", learning_rate=0.03, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=8,
                deterministic=True, force_row_wise=True)
