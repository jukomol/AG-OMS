"""Locations of configuration files, inputs and results.

All paths are relative to two roots:

* ``CONFIGS``: the analysis configuration (``configs/`` of the repository, or ``CABACCESS_CONFIGS``);
* ``WORK``: the working directory that holds the inputs and receives the outputs (``CABACCESS_WORK``, by default
  the current directory). Inside it, the layout is ``data/`` (perception cache, features, labels, splits) and
  ``results/`` (model outputs and reports; ``CABACCESS_RESULTS`` points elsewhere, e.g. at
  ``results/original_analysis`` to summarize the runs of the original analysis).

The command-line scripts set ``CABACCESS_WORK`` from their ``--work`` argument before importing the analysis modules.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIGS = Path(os.environ.get("CABACCESS_CONFIGS", REPO / "configs"))
WORK = Path(os.environ.get("CABACCESS_WORK", "."))
DATA = WORK / "data"
RESULTS = Path(os.environ.get("CABACCESS_RESULTS", WORK / "results"))


def data_dir(name: str) -> Path:
    """``WORK/data/<name>`` (``interim``, ``processed``, ``derived``, ...)."""
    return DATA / name


def weights_dir() -> Path:
    """Model weights for the perception pipeline (``CABACCESS_WEIGHTS``, by default ``WORK/weights``)."""
    return Path(os.environ.get("CABACCESS_WEIGHTS", WORK / "weights"))
