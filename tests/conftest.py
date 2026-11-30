import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmskill import config as C  # noqa: E402


@pytest.fixture(scope="session")
def con():
    if not (C.WORK / "snapshots.parquet").exists():
        pytest.skip("working data not built (run the pipeline first)")
    return C.duck()


@pytest.fixture(scope="session")
def frame(con):
    from pmskill.features import load_frame

    return load_frame()
