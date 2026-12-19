"""Numbering of the supplementary tables and figures (Table S1, Figure S1, ...) in order of first citation in the
article and the supplementary text sections, read from ``results/supplement_order.json``. Generators write ``S[key]`` tokens; ``resolve`` replaces each
with the item's number."""
from __future__ import annotations

import json
import re

from cabaccess.paper.io import RESULTS

ORDER = RESULTS / "supplement_order.json"
TABLE_KEYS = ["sp1", "sp2", "hyper", "rater", "orig", "cvfull", "feat", "fam", "climbref", "pairs", "oodfull", "rule", "z", "a8", "group", "prox", "fixed", "a4", "stgcn", "facingval", "contactseg", "rulevar",
              "deffull", "subgroups", "composition", "calib", "calibsets", "pilots", "contact"]
FIG_KEYS = ["figarch", "figdiag", "figcv", "figdef", "figrob"]
SEC_KEYS = ["secamend", "seccohort", "secsel", "secfeat", "sectrain", "seccorr", "seccmp", "secshift", "secval", "secres", "secpilots", "secchk"]
KINDS = {"tables": TABLE_KEYS, "figures": FIG_KEYS, "sections": SEC_KEYS}


def load_order() -> dict[str, list[str]]:
    d = json.loads(ORDER.read_text()) if ORDER.exists() else {}
    out = {}
    for kind, keys in KINDS.items():
        cur = [k for k in d.get(kind, []) if k in keys]
        out[kind] = cur + [k for k in keys if k not in cur]
    return out


def number(key: str, order: dict[str, list[str]] | None = None) -> str:
    order = order or load_order()
    for keys in order.values():
        if key in keys:
            return f"S{keys.index(key) + 1}"
    raise KeyError(f"unknown supplementary key {key}")


def resolve(text: str, order: dict[str, list[str]] | None = None) -> str:
    """S[key] -> S<number> (tables, figures and text sections are numbered separately)."""
    order = order or load_order()
    return re.sub(r"S\[(\w+)\]", lambda m: number(m.group(1), order), text)
