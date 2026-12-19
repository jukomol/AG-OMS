# Aggregate results

These files hold the results behind the article's tables and figures. They contain no unit-level rows: no
predictions, features or labels of single units, and no unit, session or recording identifiers.

| File | Content |
|---|---|
| `paper_metrics.json` | Every value the table, supplement and figure builders read: per-system metrics with intervals, fold summaries, comparisons, calibration, deferral, perception and dataset counts |
| `figure_data/fig03_fig05_auprc_per_run.csv` | Per-run (fold x seed) PR-AUC of each system, for Figure S2 |
| `supplement_order.json` | Order of the supplementary tables, figures and sections (their S numbers) |
| `expected_values.csv` | Numbers quoted in the article that these results cover, with the field they come from; `transform` says how the quoted form relates to the stored value (`value`, `absolute`, `percent`, `absolute_percent`, `millions`) |
| `reference/` | The article's own Tables 1-3, its full in-domain, held-out and deferral tables, and Supplementary Tables S1-S29, from the authors' reference copy of the article; the rebuilt tables are compared with these |

`scripts/rebuild_paper_outputs.py` builds the tables and figures from these files and runs both checks.
