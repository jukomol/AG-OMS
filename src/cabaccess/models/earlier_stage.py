"""Stored predictions of the episode Transformer of the last development stage (system B1, scored as trained).

B1 enters the evaluation only through these predictions, read from ``WORK/data/earlier_stage/b1_<kind>.parquet``
(``kind`` = ``cv`` for out-of-fold scores on the development pool, ``test`` for the fixed test set; columns
``episode_id``, ``model``, ``seed``, ``p_High``, ``pred``, ``y_hand`` and the episode's metadata). The files hold one
row per unit and are not public.
"""

from __future__ import annotations

import pandas as pd

from cabaccess.paths import DATA


def load_b1(kind: str = "cv") -> pd.DataFrame:
    f = DATA / "earlier_stage" / f"b1_{kind}.parquet"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_parquet(f)
    df["y3"] = df["y_hand"].astype(int)
    df["pred3"] = df["pred"].astype(int)
    df["unit"] = "episode"
    return df
