"""Shared fixtures. The working directory of the analysis modules (``CABACCESS_WORK``) is set to a temporary folder
before any test imports them; ``sample_run`` fills it by running ``scripts/run_sample.py`` once per session."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WORK = Path(tempfile.mkdtemp(prefix="cabaccess_sample_"))
os.environ["CABACCESS_WORK"] = str(WORK)


@pytest.fixture(scope="session")
def sample_run() -> dict:
    t0 = time.time()
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    subprocess.run([sys.executable, str(REPO / "scripts" / "run_sample.py"), "--sample", str(REPO / "data" / "sample"), "--work", str(WORK)],
                   check=True, cwd=REPO, env=env, capture_output=True)
    return {"work": WORK, "seconds": time.time() - t0}
