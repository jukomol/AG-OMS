# cabaccess

[![License](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25080654.svg)](https://doi.org/10.5281/zenodo.25080654)

This repository holds the code for the article "A Geometric Pose-Feature Pipeline for Tractor Cab-Access Safety
Monitoring and Its Evaluation Across Cameras and Machines" (Uddin, Lowndes, Yoder). The pipeline turns pose and mask outputs into a 164-channel geometric feature layer. A rule engine and
two learned scorers, gradient boosting and a temporal model, score each unit as high or low risk. The repository also
holds the evaluation across cameras and machines, verdict deferral, and the code that builds the article's tables and
figures.

## Citation

```bibtex
@article{uddin_cabaccess,
  author  = {Uddin, Jahir and Lowndes, Bethany and Yoder, Aaron},
  title   = {A Geometric Pose-Feature Pipeline for Tractor Cab-Access Safety Monitoring and Its Evaluation Across Cameras and Machines},
  journal = {[[JOURNAL]]},
  doi     = {[[ARTICLE DOI]]}
}
```

## What is included

- The code: perception wrappers, feature layer, rule engine, scorers, evaluation, deferral, and the table and figure
  builders.
- 20 synthetic sample units (`data/sample/`), written by `scripts/make_synthetic_sample.py`: artificial skeletons
  climbing a schematic access structure, in the format of the pipeline's input. No part of them comes from the study's
  recordings. They let the pipeline run end to end; their scores say nothing about the method's accuracy.
- The aggregate results behind the article's tables and figures (`results/`). The article's numbers are rebuilt from
  these.

## What is not included, and why

The raw video recordings are not shared because participants can be identified in them. De-identified derived
features and labels are available from the corresponding author on reasonable request. The repository holds no data of
the study's participants: no frames, keypoints, masks, unit-level predictions, splits or labels. The perception models
were fine-tuned on participant frames, so their weights are not included either.

## Installation

The code needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jukomol/AG-OMS.git
cd AG-OMS
uv sync
```

The perception wrappers (YOLO11, ViTPose++, YOLO-World) are only needed to process new video. They install as an extra:
`uv sync --extra perception`.

## Quick start on the sample data

```bash
uv run python scripts/run_sample.py
```

The script runs the whole pipeline on the 20 synthetic units on the CPU in under a minute. It goes from the
perception output to the rule engine, the feature layer, the three scorers in five-fold cross-validation (temperature
calibration and a frozen threshold on inner validation) and split conformal deferral. It writes
`outputs/sample/per_unit.csv` (scores, verdicts and deferral per unit) and `outputs/sample/summary.json`. The sample is
small and artificial, so its scores say nothing about the method's accuracy. To write the sample again:
`uv run python scripts/make_synthetic_sample.py`.

`uv run pytest` checks, on the synthetic units, that the feature layer gives 164 channels in every frame, that the rule
engine's facing-away alert and Eq. (7) score separate the units drawn facing away, that the climber is chosen as the
primary track when a second person is in view, and that the generator reproduces `data/sample/` exactly. It also runs
the tests for the three defects corrected after the original analysis (described in the article's supplement).

## Rebuilding the article's tables and figures

```bash
uv run python scripts/rebuild_paper_outputs.py
```

This writes to `outputs/paper/` and then checks the result against the article. Every number in
`results/expected_values.csv` must match, and every rebuilt table must hold the same numbers as the article's table
in `results/reference/`.

Rebuilt from the public files:
- Tables 1 to 3 and the full in-domain, held-out and deferral tables;
- Supplementary Tables S1 to S29;
- Figures 1 to 3 and Supplementary Figures S1 to S5.

The tables and figures are numbered as in the authors' reference copy of the article (`results/reference/`); a journal
version may number or group them differently, but the values are the same.

Panel 2b in the article shows the study camera's predicted masks on a person-free camera frame. Here it shows the
schematic structure of the synthetic sample, because no camera frame or study mask is included.

Not rebuilt without the non-public data:
- Figure 4, which shows two participants' skeletons;
- `results/paper_metrics.json` itself, which is computed from unit-level predictions and labels;
- any model training or scoring on the study data.

The modules for those steps are included; the docstring at the top of each module says what it reads and writes.

## Repository layout

```
configs/            analysis configuration as used in the article
src/cabaccess/
  perception/       perception wrappers, perception cache, model evaluation
  features/         164-channel feature layer, Eqs. (1)-(6)
  rules/            rule engine, Eq. (7)
  models/           temporal encoders, heads, gradient boosting, comparison systems
  training/         nested cross-validation, hyper-parameter search, pretraining
  evaluation/       splits, protocols, one-time scoring, metrics, statistics, reports
  deferral/         split conformal sets
  analyses/         analyses reported in the supplement
  paper/, figures/  table and figure builders
scripts/            synthetic sample, sample run, rebuild of the article's outputs
data/sample/        20 synthetic sample units (no study data)
results/            aggregate results and reference tables
tests/
```

## Hardware

The analyses in the article ran on a laptop with an NVIDIA RTX PRO 5000 Blackwell laptop GPU (24 GB) under Ubuntu
24.04 LTS. The sample run and the rebuild need only a CPU.

## License and contact

GNU Affero General Public License v3.0 or later (AGPL-3.0), because the perception code builds on Ultralytics (AGPL-3.0); see `LICENSE`. Corresponding author: Jahir Uddin, juddin@unmc.edu.
