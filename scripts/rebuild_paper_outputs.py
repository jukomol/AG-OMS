"""Rebuild the paper's tables and figures from the aggregate results and check them against the paper's numbers.

Builds, from ``results/`` only:
  * Tables 1-3 of the article and the full in-domain, held-out and deferral tables (``outputs/paper/tables/``);
  * Supplementary Tables S1-S29 (``outputs/paper/supplement/``);
  * Figures 1-3 and S1-S5 (``outputs/paper/figures/``), with panel 2b drawn on the synthetic sample geometry.
Figure 4 of the article shows two participants' skeletons and is not rebuilt.

Then two checks against the paper: every row of ``results/expected_values.csv`` (numbers quoted in the paper that the
public results cover; ``transform`` says how the quoted form relates to the stored value) must round to the quoted
value, and every rebuilt table must hold the same numbers, in the same order, as the paper's table in
``results/reference/``. Mismatches are listed; the exit code is 1 if any.

Run: ``uv run python scripts/rebuild_paper_outputs.py [--results results] [--out outputs/paper]``
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path


def number(s: str) -> float | None:
    s = s.strip().replace(",", "").replace("−", "-").replace("%", "").replace("+", "")
    try:
        return float(s)
    except ValueError:
        return None


def decimals(s: str) -> int:
    s = s.strip().replace(",", "").replace("%", "")
    return len(s.split(".")[1]) if "." in s else 0


def lookup(d, path: str):
    for k in path.strip("/").split("/"):
        if isinstance(d, dict) and k in d:
            d = d[k]
        elif isinstance(d, list) and k.isdigit() and int(k) < len(d):
            d = d[int(k)]
        else:
            return None
    return d


TRANSFORMS = {"value": lambda x: x, "absolute": abs, "percent": lambda x: 100 * x, "absolute_percent": lambda x: abs(100 * x), "millions": lambda x: x / 1e6}
NUMBER = re.compile(r"(?<![A-Za-z\d.])-?\d[\d,]*\.?\d*")


def table_numbers(text: str) -> list[str]:
    """The numbers of a LaTeX table in reading order (cross-references to supplementary items ignored)."""
    t = text.replace("$-$", "-").replace("\u2212", "-")
    t = re.sub(r"\\(ref|label)\{[^}]*\}", " ", t)
    t = re.sub(r"\bS\d+\b", " ", t)
    return NUMBER.findall(t)


def check(results: Path, out: Path) -> tuple[int, list[str]]:
    metrics = json.loads((results / "paper_metrics.json").read_text(encoding="utf-8"))
    bad, n = [], 0
    with open(results / "expected_values.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            n += 1
            q, v = number(r["quoted_value"]), lookup(metrics, r["metric_path"])
            d = decimals(r["quoted_value"])
            if not isinstance(v, (int, float)) or q is None or round(TRANSFORMS[r["transform"]](float(v)), d) != round(q, d):
                bad.append(f"{r['location']}: quoted {r['quoted_value']}, {r['metric_path']} gives {v}")
    pairs = [(f, out / "tables" / f.name) for f in sorted((results / "reference" / "tables").glob("*.tex"))]
    pairs += [(f, out / "supplement" / f.name) for f in sorted((results / "reference" / "supplement").glob("*.tex"))]
    for ref, new in pairs:
        n += 1
        if not new.exists():
            bad.append(f"{new.name}: not rebuilt"); continue
        a, b = table_numbers(ref.read_text(encoding="utf-8")), table_numbers(new.read_text(encoding="utf-8"))
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if diff or len(a) != len(b):
            i = diff[0] if diff else min(len(a), len(b))
            bad.append(f"{new.name}: {len(diff) + abs(len(a) - len(b))} number(s) differ from the paper's table, first at position {i}")
    return n, bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="outputs/paper")
    ap.add_argument("--sample", default="data/sample")
    a = ap.parse_args()
    os.environ["CABACCESS_AGGREGATE"], os.environ["CABACCESS_PAPER_OUT"], os.environ["CABACCESS_SAMPLE"] = a.results, a.out, a.sample
    from cabaccess.figures import paper as figures
    from cabaccess.paper import supplement, tables

    t0 = time.time()
    tables.main()
    supplement.main()
    figures.main()
    n, bad = check(Path(a.results), Path(a.out))
    print(f"rebuilt in {time.time() - t0:.0f} s; {n} checks against the paper (quoted values and table files): {len(bad)} mismatch(es)")
    for b in bad[:50]:
        print("  " + b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
