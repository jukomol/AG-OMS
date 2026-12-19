"""Input and output locations of the paper builders: the aggregate results (``CABACCESS_AGGREGATE``, default
``results``) and the output folder (``CABACCESS_PAPER_OUT``, default ``outputs/paper``)."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

RESULTS = Path(os.environ.get("CABACCESS_AGGREGATE", "results"))
OUT = Path(os.environ.get("CABACCESS_PAPER_OUT", "outputs/paper"))


@lru_cache(maxsize=1)
def metrics() -> dict:
    """The aggregate results behind every table and figure (``results/paper_metrics.json``)."""
    return json.loads((RESULTS / "paper_metrics.json").read_text(encoding="utf-8"))
