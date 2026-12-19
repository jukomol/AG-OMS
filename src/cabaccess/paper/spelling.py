"""American spelling for generated text. americanize() maps the British forms that occur in the table, supplement and
figure text to American ones, keeping case."""
from __future__ import annotations

import re

_SUF = r"(?:e|es|ed|ing|ation|ations|er|ers)?"
PAIRS = [("labelled", "labeled"), ("labelling", "labeling"), ("labeller", "labeler"), ("labellers", "labelers"), ("centred", "centered"), ("centre", "center"),
         ("centres", "centers"), ("behaviour", "behavior"), ("behaviours", "behaviors"), ("modelling", "modeling"), ("modelled", "modeled"), ("colour", "color"),
         ("colours", "colors"), ("coloured", "colored"), ("favour", "favor"), ("favours", "favors"), ("grey", "gray"), ("travelled", "traveled"), ("signalled", "signaled"),
         ("judgement", "judgment"), ("artefact", "artifact"), ("artefacts", "artifacts"), ("programme", "program"), ("defence", "defense"), ("analyse", "analyze"),
         ("analysed", "analyzed"), ("unlabelled", "unlabeled"), ("relabelling", "relabeling"), ("relabelled", "relabeled"), ("analyses_verb", "")]
PAIRS = [p for p in PAIRS if p[1]]
STEMS = [("normalis", "normaliz"), ("standardis", "standardiz"), ("organis", "organiz"), ("recognis", "recogniz"), ("optimis", "optimiz"), ("minimis", "minimiz"),
         ("summaris", "summariz"), ("generalis", "generaliz"), ("characteris", "characteriz"), ("utilis", "utiliz"), ("analys", "analyz")]
_RX = re.compile(r"\b(" + "|".join(sorted((a for a, _ in PAIRS), key=len, reverse=True)) + r"|(?:" + "|".join(a for a, _ in STEMS) + r")(?:e|es|ed|ing|ation|ations)?)\b", re.IGNORECASE)
_MAP = dict(PAIRS)


def _american(w: str) -> str:
    lw = w.lower()
    if lw in _MAP:
        return _MAP[lw]
    for a, b in STEMS:
        if lw.startswith(a):
            rest = lw[len(a):]
            if a == "analys" and rest in ("is", "es"):                                       # nouns analysis/analyses stay
                return lw
            return b + rest
    return lw


def americanize(text: str, log: dict | None = None) -> str:
    def sub(m):
        w = m.group(1); r = _american(w)
        if r == w.lower():
            return w
        if log is not None:
            log[w.lower()] = log.get(w.lower(), 0) + 1
        return r.capitalize() if w[0].isupper() else r
    return _RX.sub(sub, text)


def british_left(text: str) -> list[str]:
    return sorted({m.group(1).lower() for m in _RX.finditer(text) if _american(m.group(1)) != m.group(1).lower()})
