"""Figures 1-3 of the article and Figures S1-S5 of the supplement (.pdf, .svg, 600 dpi .png) from the aggregate
results (``results/paper_metrics.json``, ``results/figure_data/``). Panel 2b draws the masks of the synthetic
sample (``data/sample/``), not the study camera's. Figure 4 of the article shows two participants' skeletons and is not
rebuilt.

Figure text is checked before saving: no internal system or camera codes and no abbreviation of the primary metric
may appear. Figures are drawn at the width at which they are printed (7.0 in), so type sizes are real.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

from cabaccess.paper.io import OUT as PAPER_OUT  # noqa: E402
from cabaccess.paper.io import RESULTS, metrics
from cabaccess.paper.spelling import americanize as _americanize  # noqa: E402

HERE = Path(__file__).resolve().parent
FD = RESULTS / "figure_data"
SAMPLE = Path(os.environ.get("CABACCESS_SAMPLE", "data/sample"))
S = metrics()
N = S["names"]
CAM = {"door_A": "Tractor A, door camera", "door_B2": "Tractor B, door camera", "mevo_A": "Tractor A, in-cab camera", "mevo_B": "Tractor B, in-cab camera"}
METRIC = "Area under the precision–recall curve\nfor the high-risk class"

C = {"blue": "#0072B2", "green": "#009E73", "verm": "#D55E00", "orange": "#E69F00", "purple": "#CC79A7", "sky": "#56B4E9", "black": "#000000", "grey": "#7F7F7F", "light": "#BBBBBB", "olive": "#8C6D1F", "pink": "#CC79A7"}
SYS_COLOR = {"B5": C["blue"], "A1": C["green"], "A6": C["verm"], "B3": C["orange"], "B2": C["purple"], "B6": C["sky"], "B0": C["black"], "B4": C["grey"], "B5_mb_frozen": C["grey"], "B5_mb_ft": C["grey"], "A7": C["olive"]}
SYS_MARKER = {"B5": "D", "A1": "^", "A6": "v", "B3": "s", "B2": "P", "B6": "o", "B0": "o", "B4": "s", "B5_mb_frozen": "^", "B5_mb_ft": "v", "A7": "X"}
# Source Sans 3 (SIL Open Font License), shipped in figures/fonts. Fonts are registered from files, so nothing
# depends on system font configuration, and a missing font is an error rather than a silent fallback.
from matplotlib import font_manager as _fm  # noqa: E402

FAMILY, FONT_FILES, OUT = "Source Sans 3", sorted((HERE / "fonts").glob("SourceSans3-*.ttf")), PAPER_OUT / "figures"
for _f in FONT_FILES:
    _fm.fontManager.addfont(str(_f))
if FAMILY not in {_e.name for _e in _fm.fontManager.ttflist}:
    raise RuntimeError(f"{FAMILY} font files not found ({FONT_FILES})")
RC = {"font.family": "sans-serif", "font.sans-serif": [FAMILY], "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
      "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": "#333333", "axes.axisbelow": True,
      "grid.color": "#DDDDDD", "grid.linewidth": 0.4, "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
      "lines.linewidth": 1.1, "lines.markersize": 4, "savefig.bbox": "tight", "savefig.pad_inches": 0.08, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path", "mathtext.default": "regular", "mathtext.fontset": "custom", "mathtext.rm": FAMILY, "mathtext.it": f"{FAMILY}:italic", "mathtext.bf": f"{FAMILY}:bold", "mathtext.sf": FAMILY, "mathtext.cal": FAMILY}
plt.rcParams.update(RC)
FORBIDDEN = re.compile(r"(?<![\w-])(B[0-6]|A[1-7]|v[2-5]|P[1-4]|AUPRC|mevo\w*|door_[AB]\w*|holdout\w*|abl_\w+)(?![\w-])")


MAIN_FIGS = {"fig1_overview", "fig2_setup", "fig2_heldout"}
PAPER_NAMES = {"fig1_overview": "Figure_1", "fig2_setup": "Figure_2", "fig2_heldout": "Figure_3", "figS_architecture": "Figure_S1",
               "figS_in_domain": "Figure_S2", "figS_channel_groups": "Figure_S3", "fig5_robustness_and_subgroups": "Figure_S4",
               "fig4_conformal_deferral": "Figure_S5"}
MIN_FS = 6.5   # main figures: no text below 6.5 pt at print width (figures are drawn at their printed size)


def save(fig, name: str) -> None:
    for _t in fig.findobj(matplotlib.text.Text):
        if _t.get_text():
            _t.set_text(_americanize(_t.get_text()))
            if name in MAIN_FIGS and _t.get_fontsize() < MIN_FS:
                _t.set_fontsize(MIN_FS)
    bad = [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text() and FORBIDDEN.search(t.get_text())]
    if bad:
        raise ValueError(f"{name}: forbidden code in figure text: {bad[:6]}")
    name = PAPER_NAMES.get(name, name)
    fig.savefig(OUT / f"{name}.png", dpi=600, metadata={"Software": None})
    fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None, "Creator": None})
    with plt.rc_context({"svg.fonttype": "none"}):   # editable copy: text kept as text (needs the font installed to display as printed)
        fig.savefig(OUT / f"{name}_editable.svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


# ====================================================================== figure 1: architecture ======================
FS, LH = 5.6, 0.1
FRAME_H, FRAME_GAP = 0.15, 0.04  # framed row: height of its dashed rounded rectangle and the clearance above and below it


def box(ax, x, y, w, h, title, lines, fc="#F4F6F9", ec="#3A4A5C", fs=FS, tfs=6.6, title_lines=1, lh=LH, pad_top=0.045):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.04", fc=fc, ec=ec, lw=0.9))
    for _i, _t in enumerate(title.split("\n")):  # one text object per line: identical layout whatever the font's line metrics
        ax.text(x + w / 2, y + h - pad_top - 0.1 * _i, _t, ha="center", va="top", fontsize=tfs, fontweight="bold", color=ec)
    yy = y + h - pad_top - 0.13 - 0.1 * (title_lines - 1)
    pos = []
    for ln in lines:
        style = {}
        txt = ln
        if isinstance(ln, tuple):
            txt, style = ln
        kw = dict(fontsize=style.get("fs", fs), color=style.get("color", "#1A1A1A"), fontstyle=style.get("fontstyle", "normal"), fontweight=style.get("fontweight", "normal"))
        if "frame" in style:  # a row of its own, enclosed in a thin dashed rounded rectangle of the given colour (no fill)
            top = yy - FRAME_GAP
            ax.add_patch(FancyBboxPatch((x + 0.035, top - FRAME_H), w - 0.07, FRAME_H, boxstyle="round,pad=0,rounding_size=0.03", fc="white", ec=style["frame"], lw=0.7, ls="--"))
            ax.text(x + 0.08, top - FRAME_H / 2, txt, ha="left", va="center", **kw)
            pos.append(top - FRAME_H / 2)
            yy = top - FRAME_H - FRAME_GAP
            continue
        ax.text(x + 0.055, yy, txt, ha="left", va="top", **kw)
        pos.append(yy)
        yy -= lh
    return pos


def arrow(ax, x0, y0, x1, y1, color="#444444", lw=0.9, text=None, tfs=5.6, dx=0.0, dy=0.04):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=lw, color=color, shrinkA=0, shrinkB=0))
    if text:
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=tfs, color=color)


def fig1():
    M, F, P, L = S["model"], S["features"], S["perception"], S["latency"]
    pf = M["per_fold"]
    H = 4.30
    fig = plt.figure(figsize=(7.0, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 7.0); ax.set_ylim(0, H); ax.axis("off")
    gap = 0.1
    # ---- row 1 ----------------------------------------------------------------------------------------------------
    y1, h1 = H - 0.04 - 1.3, 1.3
    widths = [0.64, 1.9, 0.9, 1.3, 1.76]
    xs = [0.04]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + gap)
    xa, xb, xc, xd, xe = xs
    # input
    box(ax, xa, y1, widths[0], h1, "Input", [], fc="#FFFFFF")
    for off in (0.0, 0.06, 0.12):
        ax.add_patch(Rectangle((xa + 0.13 + off, y1 + 0.78 + off * 0.5), 0.3, 0.3, fc="#E6E6E6", ec="#555555", lw=0.7))
    for _i, _t in enumerate(["video frames,", "10 per second;", "$T$ frames per unit"]):
        ax.text(xa + widths[0] / 2, y1 + 0.68 - 0.105 * _i, _t, ha="center", va="top", fontsize=FS)
    for _i, _t in enumerate([f"clip: {S['dataset']['clip_frames']} frames ({S['dataset']['clip_seconds']} s)", f"climb: ≤ {M['max_len_frames']} frames"]):
        ax.text(xa + widths[0] / 2, y1 + 0.3 - 0.085 * _i, _t, ha="center", va="top", fontsize=4.6, color="#444444")
    arrow(ax, xa + widths[0] + 0.01, y1 + 0.65, xb - 0.01, y1 + 0.65)
    # perception
    box(ax, xb, y1, widths[1], h1, "Perception and geometric feature frontend\n(frozen before this study)", [
        "YOLO11-m person detector + ByteTrack tracking",
        "YOLO11-s segmentation of steps and railings",
        (f"   session-grouped mask average precision {P['mask_ap_grouped_mean']:.2f}", {"color": "#555555"}),
        f"ViTPose++-B pose estimator: {F['coco_keypoints']} COCO keypoints",
        (f"   session-grouped keypoint average precision {P['keypoint_ap_grouped_mean']:.2f}", {"color": "#555555"}),
        "MobileNetV3-Small door-state classifier",
        "YOLO-World hand-held-object detector",
        f"deterministic rule engine: {F['groups']['engine']['n_channels']} outputs per frame",
        (f"{L['perception_ms_per_frame_min']}–{L['perception_ms_per_frame_max']} ms per frame on a laptop graphics processor", {"color": "#555555"}),
    ], fc="#F0F0F0", ec="#555555", title_lines=2)
    arrow(ax, xb + widths[1] + 0.01, y1 + 0.65, xc - 0.01, y1 + 0.65)
    # feature tensor slab
    box(ax, xc, y1, widths[2], h1, f"Feature tensor\n$T \\times {F['channels_per_frame']}$", [], fc="#FFFFFF", title_lines=2)
    groups = [("keypoints", C["blue"]), ("contact", C["green"]), ("facing", C["pink"]), ("kinematics", C["orange"]), ("context", C["sky"]), ("quality", "#F0E442"), ("engine", "#9E9E9E")]
    total = sum(F["groups"][g]["n_channels"] for g, _ in groups)
    sx, sw, sy, sh = xc + 0.07, 0.2, y1 + 0.08, 0.9
    yy = sy + sh
    label_y = np.linspace(sy + sh - 0.03, sy + 0.03, len(groups))
    for i, (g, col) in enumerate(groups):
        hh = sh * F["groups"][g]["n_channels"] / total
        ax.add_patch(Rectangle((sx, yy - hh), sw, hh, fc=col, ec="#333333", lw=0.4))
        ax.plot([sx + sw, sx + sw + 0.06], [yy - hh / 2, label_y[i]], color="#777777", lw=0.4)
        ax.text(sx + sw + 0.075, label_y[i], f"{F['groups'][g]['name']} ({F['groups'][g]['n_channels']})", fontsize=5.1, va="center", ha="left")
        yy -= hh
    arrow(ax, xc + widths[2] + 0.01, y1 + 0.65, xd - 0.01, y1 + 0.65)
    # input coding
    box(ax, xd, y1, widths[3], h1, "Input coding", [
        "53 indicator flags passed through;",
        "continuous channels z-scored with",
        "statistics of the inner training part",
        ("variant: per-camera statistics from", {"color": C["green"]}),
        ("the camera's own units (transductive)", {"color": C["green"]}),
        ("post hoc: drop the quality group, or", {"color": C["verm"]}),
        ("clip standardized inputs to ±5", {"color": C["verm"]}),
        ("training only: crop ≥ 80 %, speed", {"color": "#555555"}),
        ("0.8–1.2×, rotate ±10°, scale ±10 %,", {"color": "#555555"}),
        ("keypoint dropout 0.1, horizontal flip", {"color": "#555555"}),
    ], fc="#EEF7F1", ec="#2E7D4F")
    arrow(ax, xd + widths[3] + 0.01, y1 + 0.65, xe - 0.01, y1 + 0.65)
    # encoder summary
    box(ax, xe, y1, widths[4], h1, "Temporal encoder  $T \\times 164 \\rightarrow T \\times d$", [
        "family chosen per fold on inner validation:",
        f"folds 1–2: temporal convolution, $d$ = {pf['fold1']['encoder_cfg_run']['d_model']}",
        f"folds 3 and 5: gated recurrent unit, $d$ = {pf['fold3']['encoder_cfg_run']['d_model']}",
        f"fold 4: Transformer, $d$ = {pf['fold4']['encoder_cfg_run']['d_model']}",
        f"{S['derived']['encoder_only_params_million_min']:.2f}–{S['derived']['encoder_only_params_million_max']:.2f} million encoder parameters",
        "searched settings in every fold",
    ], fc="#E8F0FA", ec="#1F4E79")
    # ---- row 2: encoder families (layer-by-layer settings: Supplementary Table S1) -------------------------------------------
    h2 = 0.72
    y2 = y1 - 0.42 - h2
    w2 = (7.0 - 0.08 - 2 * 0.12) / 3
    tcn, gru, trf = pf["fold1"], pf["fold3"], pf["fold4"]
    box(ax, 0.04, y2, w2, h2, f"{S['family_names']['tcn'].capitalize()} (folds 1–2)", [
        f"{tcn['encoder_cfg_run']['n_blocks']} residual blocks, dilations 1, 2, 4, 8, kernel 3",
        f"receptive field {M['tcn']['receptive_field_frames_4_blocks']} frames; width {tcn['encoder_cfg_run']['d_model']}",
        f"{tcn['encoder_params']:,} encoder parameters",
    ], fc="#E8F0FA", ec="#1F4E79")
    box(ax, 0.04 + w2 + 0.12, y2, w2, h2, f"Bidirectional {S['family_names']['gru']} (folds 3 and 5)", [
        f"{gru['encoder_cfg_run']['n_layers']} bidirectional layers, width {gru['encoder_cfg_run']['d_model']}",
        f"{gru['encoder_params']:,} encoder parameters",
    ], fc="#E8F0FA", ec="#1F4E79")
    box(ax, 0.04 + 2 * (w2 + 0.12), y2, w2, h2, f"Pre-norm {S['family_names']['transformer']} (fold 4)", [
        f"{trf['encoder_cfg_run']['n_layers']} layers, {trf['encoder_cfg_run']['n_heads']} heads, width {trf['encoder_cfg_run']['d_model']}",
        f"{trf['encoder_params']:,} encoder parameters",
    ], fc="#E8F0FA", ec="#1F4E79")
    # fan-out: the three encoder boxes are alternatives (one family chosen per fold), not a sequence
    cx2 = [0.04 + i * (w2 + 0.12) + w2 / 2 for i in range(3)]
    ybus = y1 - 0.2
    ax.plot([xe + 0.9, xe + 0.9], [y1 - 0.01, ybus], color="#1F4E79", lw=0.9)
    ax.plot([cx2[0], max(cx2[2], xe + 0.9)], [ybus, ybus], color="#1F4E79", lw=0.9)
    for cx in cx2:
        arrow(ax, cx, ybus, cx, y2 + h2 + 0.02, color="#1F4E79")
    ax.text(cx2[1], ybus + 0.03, "alternatives: one encoder family chosen per fold on inner validation (no flow between them)", ha="center", va="bottom", fontsize=5.6, color="#1F4E79",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    # ---- row 3: pooling → heads → calibration → conformal ---------------------------------------------------------
    h3 = 1.56
    y3 = 0.04
    ws3 = [1.72, 1.98, 1.5, 1.44]
    x3 = [0.04]
    for w in ws3[:-1]:
        x3.append(x3[-1] + w + gap)
    # fan-in: whichever family was chosen feeds the pooling
    ybus2 = (y2 + y3 + h3) / 2
    for cx in cx2:
        ax.plot([cx, cx], [y2 - 0.01, ybus2], color="#444444", lw=0.9)
    ax.plot([min(cx2[0], 1.1), cx2[2]], [ybus2, ybus2], color="#444444", lw=0.9)
    arrow(ax, 1.1, ybus2, 1.1, y3 + h3 + 0.02, color="#444444")
    box(ax, x3[0], y3, ws3[0], h3, "Gated attention pooling", [
        "$a_t = \\mathrm{softmax}_t\\,(w^{T}(\\tanh(Vh_t)$ ◦ $\\sigma(Uh_t)))$",
        f"$V, U$: $d \\rightarrow {M['attention_pooling']['d_attn']}$;  $w$: ${M['attention_pooling']['d_attn']} \\rightarrow 1$",
        "◦: elementwise product; padded frames",
        "masked before the softmax",
        "$z = \\sum_t a_t h_t$   ($1 \\times d$)",
    ], fc="#EEF7F1", ec="#2E7D4F")
    xs_ = np.linspace(x3[0] + 0.18, x3[0] + ws3[0] - 0.18, 31); ws_ = np.asarray(S["analyses"]["checks"]["evaluation_checks"]["attention_example"]["attention"])
    for xx, ww in zip(xs_, ws_):
        ax.add_patch(Rectangle((xx - 0.016, y3 + 0.17), 0.032, 0.38 * ww / ws_.max(), fc=C["green"], ec="none"))
    ax.text(x3[0] + ws3[0] / 2, y3 + 0.14, "one weight per frame", fontsize=5.0, ha="center", va="top", color="#555555")
    arrow(ax, x3[0] + ws3[0] + 0.01, y3 + h3 / 2, x3[1] - 0.01, y3 + h3 / 2)
    box(ax, x3[1], y3, ws3[1], h3, "Output heads", [
        (f"Dropout {M['heads']['head_dropout']} → Linear $d \\rightarrow 1$: probability of high risk", {"fontweight": "bold"}),
        (f"Dropout {M['heads']['head_dropout']} → Linear $d \\rightarrow 3$: three-level label", {"color": "#8B2635", "frame": "#8B2635"}),
        ("Linear $d \\rightarrow 5$ on every frame: contact count 0–4", {"color": "#8B2635", "frame": "#8B2635"}),
        ("Linear $d \\rightarrow 1$ on every frame: rule-violation flag", {"color": "#8B2635", "frame": "#8B2635"}),
        ("dashed heads carry training losses only", {"color": "#8B2635", "fontstyle": "italic"}),
        "loss = class-weighted binary cross-entropy (or",
        "focal, or class-balanced sampling; chosen per fold)",
        "+ $\\lambda\\,($CE$_{3}$ + CE$_{contact}$ + BCE$_{violation})$, $\\lambda$ in $\\{0.1, 0.3\\}$",
    ], fc="#FBEFF5", ec=C["purple"], lh=0.107)
    arrow(ax, x3[1] + ws3[1] + 0.01, y3 + h3 / 2, x3[2] - 0.01, y3 + h3 / 2)
    box(ax, x3[2], y3, ws3[2], h3, "Calibration and threshold", [
        f"temperature $\\tau$ in $[{M['temperature_grid'][0]}, {M['temperature_grid'][1]:.0f}]$ fitted on",
        "inner validation (negative log-likelihood)",
        f"θ = largest threshold with recall ≥ {M['recall_target']:.2f}",
        "on calibrated inner validation; frozen",
        f"AdamW, cosine schedule, ≤ {M['max_epochs']} epochs,",
        f"patience {M['patience']}, batch {M['batch_size']}, {M['n_seeds']} seeds; Optuna",
        f"{M['optuna_trials_per_family_per_fold']} trials per family and fold",
    ], fc="#FFF6E5", ec="#B8860B")
    arrow(ax, x3[2] + ws3[2] + 0.01, y3 + h3 / 2, x3[3] - 0.01, y3 + h3 / 2)
    box(ax, x3[3], y3, ws3[3], h3, "Split conformal deferral", [
        "score $1 - p(y)$ on conformal calibration",
        "blocks held out of training (marginal, or",
        "per class for class-conditional sets)",
        "$q$ = quantile at ceil$((n+1)(1-\\alpha))/n$",
        "low risk in the set if $p \\leq q$,",
        "high risk in the set if $1 - p \\leq q$",
        ("single label → verdict", {"fontweight": "bold"}),
        ("empty or double set → deferred", {"fontweight": "bold", "color": C["verm"]}),
        ("to a person", {"fontweight": "bold", "color": C["verm"]}),
    ], fc="#FDEDE4", ec=C["verm"])
    save(fig, "figS_architecture")


# ====================================================================== figure 1 (main): simplified overview =========
def fig1_overview():
    """Main Figure 1: frontend with the chosen perception models -> feature layer -> three scorers ->
    calibration, threshold and deferral. The detailed architecture (encoder families, heads, losses) is a supplementary
    figure (figS_architecture)."""
    F, PS, L = S["features"], S["analyses"]["checks"]["perception_selection"], S["latency"]
    nseg, npose = len(PS["segmentation"]), len(PS["pose"])
    H = 1.42
    fig = plt.figure(figsize=(7.0, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 7.0); ax.set_ylim(0, H); ax.axis("off")
    gap, y, h = 0.12, 0.04, H - 0.08
    ws = [0.66, 1.86, 1.5, 1.34, 1.08]
    xs = [0.04]
    for w in ws[:-1]:
        xs.append(xs[-1] + w + gap)
    box(ax, xs[0], y, ws[0], h, "Input", [], fc="#FFFFFF")
    for off in (0.0, 0.06, 0.12):
        ax.add_patch(Rectangle((xs[0] + 0.15 + off, y + 0.78 + off * 0.5), 0.26, 0.24, fc="#E6E6E6", ec="#555555", lw=0.7))
    for _i, _t in enumerate(["door or in-cab", "camera,", "10 frames/s;", "unit = clip", "or whole climb"]):
        ax.text(xs[0] + ws[0] / 2, y + 0.66 - 0.1 * _i, _t, ha="center", va="top", fontsize=FS)
    ym = y + h / 2
    arrow(ax, xs[0] + ws[0] + 0.01, ym, xs[1] - 0.01, ym)
    box(ax, xs[1], y, ws[1], h, "Perception frontend", [
        "person detection and tracking",
        ("   YOLO11-m + ByteTrack", {"color": "#555555"}),
        "segmentation of steps and railings",
        (f"   YOLO11-s, chosen from {nseg} candidates", {"color": "#555555"}),
        f"pose: {F['coco_keypoints']} keypoints",
        (f"   ViTPose++-B, chosen from {npose} candidates", {"color": "#555555"}),
        "door state; hand-held objects",
        (f"{L['perception_ms_per_frame_min']}–{L['perception_ms_per_frame_max']} ms per frame, laptop GPU", {"color": "#555555"}),
    ], fc="#F0F0F0", ec="#555555", title_lines=1, lh=0.098)
    arrow(ax, xs[1] + ws[1] + 0.01, ym, xs[2] - 0.01, ym)
    box(ax, xs[2], y, ws[2], h, "Geometric feature layer", [
        f"{F['channels_per_frame']} channels per frame, seven groups:",
        "keypoints, contact, facing,",
        "kinematics, context, quality,",
        "rule engine: both recommended",
        "practices as geometric tests",
        (f"({F['groups']['engine']['n_channels']} outputs per frame)", {"color": "#555555"}),
    ], fc="#EEF7F1", ec="#2E7D4F", lh=0.105)
    arrow(ax, xs[2] + ws[2] + 0.01, ym, xs[3] - 0.01, ym)
    sh = (h - 2 * 0.06) / 3
    for k, (title, line, fc, ec) in enumerate([("Rule engine", "no training", "#FFFFFF", "#000000"),
                                                 ("Gradient boosting", "55 per-unit summaries", "#FFF6E5", "#B8860B"),
                                                 ("Temporal encoder", "attention pooling", "#E8F0FA", "#1F4E79")]):
        yk = y + h - (k + 1) * sh - k * 0.06
        box(ax, xs[3], yk, ws[3], sh, title, [line], fc=fc, ec=ec, pad_top=0.035, lh=0.1)
    arrow(ax, xs[3] + ws[3] + 0.01, ym, xs[4] - 0.01, ym)
    box(ax, xs[4], y, ws[4], h, "Verdict", [
        "temperature calibration,",
        "frozen threshold,",
        "conformal set:",
        ("high or low risk,", {"fontweight": "bold"}),
        ("or deferred to", {"fontweight": "bold", "color": C["verm"]}),
        ("a person", {"fontweight": "bold", "color": C["verm"]}),
    ], fc="#FDEDE4", ec=C["verm"], lh=0.1)
    save(fig, "fig1_overview")


# ====================================================================== figure 2: camera shift diagnosis ===========
def _diag_heatmap(ax2, src, tag, cams, fs_cell=5.8):
    """Channel-group diagnosis heat map (rows: training statistics, one group at a time, all channels; columns: held-out cameras)."""
    rows = [(f"Training statistics for every channel ({tag})", [src["systems"]["B5"][c]["auprc"] for c in cams], "base")]
    for g, name in S["group_names"].items():
        rows.append((f"{name} group only", [src["channel_group_isolating_ablation"][name][c] for c in cams], g))
    rows.append(("All channels (per-camera normalization)", [src["systems"]["A1"][c]["auprc"] for c in cams], "all"))
    mat = np.array([r[1] for r in rows])
    im = ax2.pcolormesh(np.arange(mat.shape[1] + 1) - 0.5, np.arange(mat.shape[0] + 1) - 0.5, mat, cmap="cividis", vmin=0.1, vmax=1.0)   # vector cells
    ax2.set_xlim(-0.5, mat.shape[1] - 0.5); ax2.set_ylim(mat.shape[0] - 0.5, -0.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax2.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=fs_cell, color="white" if mat[i, j] < 0.6 else "black")
    ns = S["results_camera"]["held_out_cameras"]["mevo_B"]["no_skill"]
    xl = [CAM[c].replace(" camera", "").replace(", ", "\n") for c in cams]; xl[3] += f"\n(no-skill\n{ns:.3f})"
    ax2.set_xticks(range(4)); ax2.set_xticklabels(xl, fontsize=6.0)
    ax2.set_yticks(range(len(rows))); ax2.set_yticklabels([r[0] for r in rows], fontsize=5.9)
    ax2.set_xlabel("Held-out camera position (leave-one-camera-out)", fontsize=6.6)
    for sp in ("top", "right", "left", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.tick_params(length=0)
    return rows, im


# ====================================================================== supplementary figure: channel-group diagnosis ==
def figS_diag():
    """Pre-specified channel-group diagnosis, corrected coding (a) and original analysis (b)."""
    Cm, O = S["results_camera"], S["analyses"]["original_analysis"]["results_camera"]
    cams = ["door_A", "door_B2", "mevo_A", "mevo_B"]
    fig = plt.figure(figsize=(7.0, 2.9))
    axa = fig.add_axes([0.24, 0.25, 0.25, 0.62]); axb = fig.add_axes([0.72, 0.25, 0.25, 0.62])
    _diag_heatmap(axa, Cm, "corrected coding", cams)
    axa.set_title("Corrected coding (indicator flags unstandardized)", fontsize=6.8, pad=4)
    rows, im = _diag_heatmap(axb, O, "original analysis", cams)
    axb.set_title("Original analysis", fontsize=6.8, pad=4)
    axb.set_yticklabels([""] * len(rows))
    qi = [i for i, r in enumerate(rows) if r[2] == "quality"][0]
    axb.add_patch(Rectangle((-0.5, qi - 0.5), 4, 1, fc="none", ec=C["verm"], lw=1.6))
    axb.add_patch(Rectangle((2.5, qi - 0.5), 1, 1, fc="none", ec="white", lw=1.0, ls="--"))
    cb = fig.colorbar(im, ax=axb, fraction=0.05, pad=0.03); cb.solids.set_rasterized(False); cb.set_label("Area under the precision–recall curve", fontsize=6.0); cb.ax.tick_params(labelsize=5.6)
    panel(axa, "a", x=-1.05, y=1.03); panel(axb, "b", x=-0.06, y=1.03)
    save(fig, "figS_channel_groups")


# ====================================================================== supplementary figure: in-domain forest plot ====
def figS_cv():
    """In-domain cross-validation of every main system and selected variants."""
    R = S["results_in_domain"]
    per = pd.read_csv(FD / "fig03_fig05_auprc_per_run.csv")
    fig = plt.figure(figsize=(5.2, 3.0))
    ax = fig.add_axes([0.40, 0.15, 0.50, 0.82])
    groups = [("Comparison systems", ["B0", "B3", "B2", "B4"]), ("Temporal model", ["B5", "B6"]), ("Camera adaptation", ["A1", "A6"]), ("Large pretrained motion encoder", ["B5_mb_frozen", "B5_mb_ft"])]
    ypos, labels, yy = {}, [], 0
    rng = np.random.default_rng(3)
    for gi, (gname, codes) in enumerate(groups):
        for code in codes:
            ypos[code] = yy; labels.append((yy, N[code])); yy -= 1
        if gi < len(groups) - 1:
            ax.axhline(yy + 0.5, color="#CCCCCC", lw=0.5); yy -= 0.35
    for code, y in ypos.items():
        s = R["systems"][code]; col = SYS_COLOR[code]
        runs = per[per["code"] == code]["auprc"].to_numpy()
        ax.scatter(runs, y + rng.uniform(-0.17, 0.17, len(runs)), s=7, facecolors="none", edgecolors=col, linewidths=0.5, zorder=2, clip_on=False)
        ax.plot([s["auprc_lo"], s["auprc_hi"]], [y, y], color=col, lw=2.0, solid_capstyle="butt", zorder=3)
        ax.plot([s["auprc_mean"], s["auprc_mean"]], [y - 0.28, y + 0.28], color=col, lw=0.9, zorder=4)
        ax.scatter([s["auprc"]], [y], s=26, marker=SYS_MARKER[code], color=col, edgecolors="white", linewidths=0.5, zorder=5)
        ax.text(1.05, y, f"{s['auprc']:.3f}", transform=ax.get_yaxis_transform(), fontsize=6.3, va="center", ha="left", color=col)
    ax.set_yticks([y for y, _ in labels]); ax.set_yticklabels([l for _, l in labels], fontsize=6.6)
    ax.set_xlim(0.4, 1.03); ax.set_ylim(yy + 0.45, 0.6); ax.grid(axis="x")
    ax.set_xlabel(METRIC)
    save(fig, "figS_in_domain")


# ====================================================================== figure 2 (main): held-out forest plot ==========
def fig2_heldout():
    """Main Figure 2: leave-one-camera-out and cross-tractor results of the rule engine, gradient boosting and the temporal
    model (TCN configuration), with the temporal model of the original analysis as an open marker."""
    Cm, T = S["results_camera"], S["results_tractor"]
    HB = S["analyses"]["checks"]["heldout_blocks"]
    fig = plt.figure(figsize=(3.45, 3.7))
    ax2 = fig.add_axes([0.37, 0.3, 0.6, 0.68])
    systems = ["B0", "B3", "B5"]
    settings = [("Held-out camera:\nTractor A, door", "cam", "door_A"), ("Held-out camera:\nTractor B, door", "cam", "door_B2"), ("Held-out camera:\nTractor A, in-cab", "cam", "mevo_A"), ("Held-out camera:\nTractor B, in-cab", "cam", "mevo_B"),
                ("Trained on tractor A,\nscored on tractor B", "tr", "trainA_scored_on_B"), ("Trained on tractor B,\nscored on tractor A", "tr", "trainB_scored_on_A")]
    hb_key = {"door_A": "P4/door_A", "door_B2": "P4/door_B2", "mevo_A": "P4/mevo_A", "mevo_B": "P4/mevo_B", "trainA_scored_on_B": "P2/trainA", "trainB_scored_on_A": "P2/trainB"}
    step, sub = 1.0, 0.2
    ylabels = []
    for si, (label, kind, key) in enumerate(settings):
        base = -si * step
        ylabels.append((base, f"{label}\n({HB[hb_key[key]]['blocks']} time blocks)"))
        ns = Cm["held_out_cameras"][key]["no_skill"] if kind == "cam" else T[key]["n_high"] / T[key]["n"]
        ax2.plot([ns, ns], [base - 0.42, base + 0.42], color="#888888", lw=2.0, alpha=0.55, solid_capstyle="butt")
        for k, code in enumerate(systems):
            y = base + (1 - k) * sub
            e = Cm["systems"][code][key] if kind == "cam" else T[key]["systems"][code]
            col = SYS_COLOR[code]
            ax2.plot([e["lo"], e["hi"]], [y, y], color=col, lw=1.4, alpha=0.9)
            ax2.scatter([e["auprc"]], [y], s=18, marker=SYS_MARKER[code], color=col, edgecolors="white", linewidths=0.4, zorder=5)
        if si < len(settings) - 1:
            ax2.axhline(base - step / 2, color="#DDDDDD", lw=0.5)
    O = S["analyses"]["original_analysis"]; Ocm, Otr = O["results_camera"], O["results_tractor"]
    for si, (label, kind, key) in enumerate(settings):                                   # original analysis temporal model: open marker on the temporal model's row
        e = Ocm["systems"]["B5"][key] if kind == "cam" else Otr[key]["systems"]["B5"]
        ax2.scatter([e["auprc"]], [-si * step - sub - 0.15], s=20, marker=SYS_MARKER["B5"], facecolors="white", edgecolors=SYS_COLOR["B5"], linewidths=0.9, zorder=6)
    ax2.set_yticks([y for y, _ in ylabels]); ax2.set_yticklabels([l for _, l in ylabels], fontsize=6.0)
    ax2.set_xlim(0, 1.0); ax2.set_ylim(-5 * step - 0.55, 0.55); ax2.grid(axis="x")
    ax2.set_xlabel(METRIC, fontsize=7)
    handles = [Line2D([], [], marker=SYS_MARKER[c], color=SYS_COLOR[c], lw=1.4, markersize=4.5, label=("Temporal model (TCN configuration)" if c == "B5" else N[c])) for c in systems]
    handles.append(Line2D([], [], marker=SYS_MARKER["B5"], color="white", markeredgecolor=SYS_COLOR["B5"], markerfacecolor="white", lw=0, markersize=4.5, label="Temporal model, original analysis"))
    handles.append(Line2D([], [], color="#888888", lw=2.0, alpha=0.55, label="no-skill level"))
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=5.9, bbox_to_anchor=(0.5, -0.005), columnspacing=0.9, handlelength=1.6)
    save(fig, "fig2_heldout")


# ====================================================================== figure 4: conformal deferral ===============
def fig4():
    D = S["analyses"]["amendment3"]["analyses"]["D6_conformal"]; Cv = D["in_domain_curves"]
    fig = plt.figure(figsize=(7.0, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.38, left=0.09, right=0.99, top=0.88, bottom=0.27)
    ax = fig.add_subplot(gs[0, 0])
    cc = pd.DataFrame(Cv["confidence_0.5_boundary"]).sort_values("coverage")
    ax.plot(cc["coverage"], cc["error_among_issued"], color="#555555", lw=1.1, ls="--", label="confidence-threshold deferral, 0.5 verdict boundary")
    for name, col, mk, lab in (("marginal", C["blue"], "o", "split conformal, marginal sets"), ("mondrian", C["green"], "s", "split conformal, class-conditional sets")):
        cu = pd.DataFrame(Cv[name]).sort_values("single_label_rate")
        ax.plot(cu["single_label_rate"], cu["error_among_issued"], color=col, lw=1.3, marker=mk, markersize=2.8, label=lab + " (one point per error level)")
        r = next(x for x in Cv[name] if abs(x["alpha"] - 0.10) < 1e-9)
        ax.scatter([r["single_label_rate"]], [r["error_among_issued"]], marker="D", s=30, color=col, edgecolors="black", linewidths=0.6, zorder=6)
    ax.scatter([], [], marker="D", s=30, color="#BBBBBB", edgecolors="black", linewidths=0.6, label="error level 0.10 (nominal coverage 0.90)")
    ax.set_xlim(0.4, 1.0); ax.set_ylim(0, 0.42); ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]); ax.grid(axis="both")
    ax.set_xlabel("Fraction of units that receive a verdict"); ax.set_ylabel("Error rate among issued verdicts")
    ax.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)
    panel(ax, "a", x=-0.12, y=1.02)
    ax2 = fig.add_subplot(gs[0, 1])
    cams = ["door_A", "door_B2", "mevo_A", "mevo_B"]
    x = np.arange(4); w = 0.27
    M, Mo = D["leave_one_camera_out"]["alpha_0.10_marginal"], D["leave_one_camera_out"]["alpha_0.10_mondrian"]
    bars = [([M[c]["coverage_marginal"] for c in cams], "#9E9E9E", "all units, marginal sets"), ([M[c]["coverage_high"] for c in cams], C["verm"], "high-risk units, marginal sets"),
            ([Mo[c]["coverage_high"] for c in cams], C["green"], "high-risk units, class-conditional sets")]
    for k, (vals, col, lab) in enumerate(bars):
        xs = x + (k - 1) * w
        ax2.bar(xs, vals, w, color=col, label=lab)
        for xi, v in zip(xs, vals):
            ax2.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=5.2, color="#333333", bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9))
    ax2.axhline(0.90, color="black", lw=0.8, ls="--")
    ax2.text(0.995, 0.912, "nominal 0.90", fontsize=6.0, ha="right", va="bottom", transform=ax2.get_yaxis_transform())
    ax2.set_xticks(x); ax2.set_xticklabels(["Tractor A\ndoor", "Tractor B\ndoor", "Tractor A\nin-cab", "Tractor B\nin-cab"], fontsize=6.6)
    ax2.set_xlabel("Held-out camera position")
    ax2.set_ylim(0, 1.12); ax2.set_ylabel("Empirical coverage"); ax2.grid(axis="y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.6)
    panel(ax2, "b", x=-0.16, y=1.02)
    save(fig, "fig4_conformal_deferral")


# ====================================================================== figure 5: robustness and subgroups ==========
def fig5():
    Rb, Sg = S["robustness"], S["subgroups"]
    fig = plt.figure(figsize=(7.0, 3.45))
    # panel (a) and panel (b) get their own spacing: tight between the two noise panels, wide before the subgroup labels
    outer = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.5], wspace=0.62, left=0.07, right=0.99, top=0.9, bottom=0.26)
    inner = outer[0, 0].subgridspec(1, 2, width_ratios=[0.9, 0.7], wspace=0.12)
    gs = {(0, 0): inner[0, 0], (0, 1): inner[0, 1], (0, 2): outer[0, 1]}
    jit = [("clean", 0), ("jitter_0.01", 1), ("jitter_0.02", 2), ("jitter_0.05", 5)]
    drp = [("clean", 0), ("dropout_0.1", 10), ("dropout_0.3", 30)]
    for pi, (levels, xlabel) in enumerate([(jit, "Keypoint jitter\n(% of body-box height)"), (drp, "Joint dropout\n(% of joints removed)")]):
        ax = fig.add_subplot(gs[0, pi])
        for code in ("B3", "B5"):
            col = SYS_COLOR[code]; xs = [l[1] for l in levels]
            vals = [Rb["systems"][code][l[0]]["auprc"] for l in levels]; lo = [Rb["systems"][code][l[0]]["lo"] for l in levels]; hi = [Rb["systems"][code][l[0]]["hi"] for l in levels]
            ax.fill_between(xs, lo, hi, color=col, alpha=0.12, lw=0)
            for k in range(5):
                ax.plot(xs, [Rb["systems"][code][l[0]]["per_fold"][str(k)] for l in levels], color=col, lw=0.5, alpha=0.45)
            ax.plot(xs, vals, color=col, lw=1.4, marker=SYS_MARKER[code], markersize=4, label=N[code])
        ax.set_ylim(0.55, 1.0); ax.set_xticks([l[1] for l in levels]); ax.grid(axis="y")
        ax.set_xlabel(xlabel, fontsize=7)
        if pi == 0:
            ax.set_ylabel(METRIC)
            panel(ax, "a", x=-0.3, y=1.0)
            h = [Line2D([], [], color=SYS_COLOR["B3"], marker="s", lw=1.4, markersize=4, label="Gradient boosting on\nsummary features"), Line2D([], [], color=SYS_COLOR["B5"], marker="D", lw=1.4, markersize=4, label=N["B5"]),
                 Line2D([], [], color="#888888", lw=0.5, label="single folds (thin lines)"), Patch(fc="#BBBBBB", alpha=0.5, label="95 % cluster-bootstrap interval")]
            ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, -0.3), ncol=2, fontsize=5.6, handlelength=1.6, frameon=False)
        else:
            ax.set_yticklabels([])
    # (b) subgroups
    ax3 = fig.add_subplot(gs[0, 2])
    order = [("direction (v4 label or kinematic proxy)", "Climb direction"), ("camera mount", "Camera position"), ("tractor", "Tractor"), ("operator group", "Operator appearance group"), ("keypoint-confidence tertile", "Keypoint-confidence tertile"), ("mask reliability", "Railing masks after consensus")]
    level_names = {"egress": "egress", "ingress": "ingress", "unclear": "unclear direction", "door_A": "Tractor A, door camera", "door_B2": "Tractor B, door camera", "mevo_A": "Tractor A, in-cab camera", "mevo_B": "Tractor B, in-cab camera",
                   "A": "tractor A", "B": "tractor B", "appearance_group_1": "appearance group 1", "appearance_group_2": "appearance group 2", "unknown": "not assignable", "low": "low confidence", "mid": "middle confidence", "high": "high confidence", "reliable": "present", "unreliable": "none (removed)"}
    yy, ticks, bold = 0, [], []
    for key, title in order:
        rows = [r for r in Sg["rows"] if r["subgroup"] == key]
        ticks.append((yy, title)); bold.append(True); yy -= 0.9
        for r in rows:
            col = C["verm"] if r["high"] < 40 else C["blue"]
            ax3.plot([r["lo"], r["hi"]], [yy, yy], color=col, lw=1.5)
            ax3.scatter([r["auprc"]], [yy], s=18, marker="D", color=col, edgecolors="white", linewidths=0.4, zorder=5)
            ax3.plot([r["high"] / r["n"]] * 2, [yy - 0.32, yy + 0.32], color="#777777", lw=0.8, zorder=4)      # no-skill level (prevalence) of the subgroup
            ax3.text(1.01, yy, f"{r['auprc']:.3f}  AUROC {r['auroc']:.3f}  n = {r['n']} ({r['high']})", fontsize=5.6, va="center", ha="left", color="#333333")
            ticks.append((yy, level_names.get(r["level"], r["level"]))); bold.append(False); yy -= 1
        yy -= 0.3
    ax3.set_yticks([t for t, _ in ticks]); ax3.set_yticklabels([l for _, l in ticks], fontsize=6.2)
    for lab, b in zip(ax3.get_yticklabels(), bold):
        if b:
            lab.set_fontweight("bold"); lab.set_color("#333333")
    ax3.set_xlim(0.0, 1.0); ax3.set_ylim(yy + 0.6, 0.7); ax3.grid(axis="x")
    ax3.set_xlabel(METRIC)
    panel(ax3, "b", x=-0.33, y=1.0)
    save(fig, "fig5_robustness_and_subgroups")


# ====================================================================== figure 6: episode attention trace ===========
def fig2_setup():
    """Figure 2: (a) schematic of the camera setup (not to scale), (b) step and railing masks, climbing axis and door
    zone of the tractor A door camera without the camera frame, (c) geometry of Eqs. (1)-(4) on a schematic figure (generic pose)."""
    from matplotlib.patches import Circle, Polygon, Wedge
    from matplotlib.patches import FancyArrowPatch as FAP
    fig = plt.figure(figsize=(7.0, 2.75))
    axa = fig.add_axes([0.0, 0.08, 0.28, 0.84]); axb = fig.add_axes([0.30, 0.08, 0.36, 0.84]); axc = fig.add_axes([0.69, 0.08, 0.31, 0.84])
    # (a) plan view of one tractor's access path (schematic)
    ax = axa; ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off"); ax.set_aspect("equal")
    ax.add_patch(Rectangle((1.0, 4.2), 5.0, 4.6, fc="#F2F2F2", ec="#555555", lw=0.9)); ax.text(3.5, 8.3, "cab", ha="center", fontsize=6.6)
    ax.plot([6.0, 6.0], [5.0, 7.6], color="white", lw=2.4); ax.plot([6.0, 6.0], [5.0, 7.6], color="#1F4E79", lw=0.9, ls="--"); ax.text(5.72, 6.3, "door", fontsize=6.0, color="#1F4E79", rotation=90, ha="center", va="center")
    for k, x in enumerate((6.6, 7.3, 8.0)):
        ax.add_patch(Rectangle((x, 5.4), 0.45, 1.8, fc=C["green"], ec="#2E7D4F", lw=0.6, alpha=0.8))
    ax.text(7.5, 4.75, "steps", ha="center", va="top", fontsize=6.0, color="#2E7D4F")
    ax.plot([6.3, 8.7], [7.5, 7.5], color=C["blue"], lw=1.6); ax.plot([6.3, 8.7], [5.1, 5.1], color=C["blue"], lw=1.6); ax.text(7.5, 7.7, "railings", fontsize=6.0, color=C["blue"], ha="center", va="bottom")
    ax.add_patch(Wedge((6.05, 7.9), 3.2, 180, 360, fc=C["orange"], alpha=0.12, ec=C["orange"], lw=0.6))
    ax.add_patch(Circle((6.05, 7.9), 0.18, fc=C["orange"], ec="black", lw=0.5)); ax.text(6.3, 8.6, "door camera\n(about 180°)", fontsize=5.8, color="#8A5A00")
    ax.add_patch(Wedge((2.0, 6.3), 3.6, -38, 38, fc=C["purple"], alpha=0.14, ec=C["purple"], lw=0.6))
    ax.add_patch(Circle((2.0, 6.3), 0.18, fc=C["purple"], ec="black", lw=0.5)); ax.text(1.2, 4.6, "in-cab camera\n(76°), facing the door", fontsize=5.8, color="#7A3B63")
    ax.text(0.2, 1.9, "plan view; schematic, not to scale", fontsize=5.8, color="#555555", style="italic")
    panel(ax, "a", x=0.06, y=0.97)
    # (b) step and railing masks, climbing axis and door zone of the door_A camera of the synthetic sample, on a plain
    # background; the paper's panel shows the study camera's predicted masks on a person-free frame, which is not public
    ax = axb
    zz = json.loads((SAMPLE / "geometry" / "zones.json").read_text())["door_A"]
    mz = np.load(SAMPLE / "consensus_masks" / "mount_door_A.npz")
    Z = {"stairs": mz["stairs"].astype(bool), "railings": mz["left_railing"].astype(bool) | mz["right_railing"].astype(bool)}
    ys_, xs_ = np.nonzero(Z["stairs"] | Z["railings"]); door = np.array(zz["door_polygon"])
    pad = 0.15 * max(xs_.max() - xs_.min(), ys_.max() - ys_.min())
    x0, x1 = int(max(min(xs_.min(), door[:, 0].min()) - pad, 0)), int(min(max(xs_.max(), door[:, 0].max()) + pad, Z["stairs"].shape[1]))
    y0, y1 = int(max(min(ys_.min(), door[:, 1].min()) - pad, 0)), int(min(max(ys_.max(), door[:, 1].max()) + pad, Z["stairs"].shape[0]))
    sub = {k: v[y0:y1, x0:x1] for k, v in Z.items()}
    xs, ys = np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#E9E9E4", ec="none", zorder=0))
    for k, col in (("stairs", (0.0, 0.62, 0.45, 0.55)), ("railings", (0.0, 0.45, 0.70, 0.65))):          # filled as vector shapes
        ax.contourf(xs, ys, sub[k].astype(float), levels=[0.5, 1.5], colors=[col])
    ax.contour(xs, ys, sub["stairs"].astype(float), levels=[0.5], colors=[C["green"]], linewidths=0.9)
    ax.contour(xs, ys, sub["railings"].astype(float), levels=[0.5], colors=[C["sky"]], linewidths=0.9)
    c, u = np.array(zz["center"]), np.array(zz["axis_u"]); pg, pc = c + u * zz["s_ground"], c + u * zz["s_cab"]
    ax.add_patch(FAP(tuple(pg), tuple(pc), arrowstyle="-|>", mutation_scale=9, color="#333333", lw=1.4))
    ax.text(pg[0] - 30, pg[1] + 60, "t = 0", color="#333333", fontsize=6.0, ha="right"); ax.text(pc[0] + 30, pc[1], "t = 1", color="#333333", fontsize=6.0)
    ax.add_patch(Polygon(np.array(zz["door_polygon"]), closed=True, fill=False, ec=C["orange"], lw=1.0, ls="--"))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.axis("off")
    ax.legend(handles=[Patch(fc=(0.0, 0.62, 0.45, 0.6), label="steps (mask)"), Patch(fc=(0.0, 0.45, 0.70, 0.7), label="railings (mask)"),
                       Line2D([], [], color="#333333", lw=1.4, label="climbing axis, Eq. (5)"), Line2D([], [], color=C["orange"], lw=1.0, ls="--", label="door zone")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=5.4, frameon=False)
    panel(ax, "b", x=0.03, y=1.0)
    # (c) geometry of Eqs. (1)–(4) on a schematic figure (generic pose, not a participant's)
    ax = axc; ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off"); ax.set_aspect("equal")
    for y in (1.2, 3.2, 5.2):
        ax.add_patch(Rectangle((5.4, y - 0.35), 2.8, 0.35, fc=C["green"], ec="#2E7D4F", lw=0.6, alpha=0.8))
    ax.plot([8.7, 8.7], [0.6, 9.0], color=C["blue"], lw=2.2); ax.text(8.85, 4.0, "railing", fontsize=5.6, color=C["blue"], rotation=90, va="center")
    J = {"head": (5.0, 8.5), "sh_l": (4.4, 7.4), "sh_r": (5.7, 7.6), "hip_l": (4.6, 5.0), "hip_r": (5.5, 5.1), "el_r": (6.9, 7.0), "wr_r": (8.0, 7.7), "kn_l": (4.8, 3.9), "an_l": (5.8, 3.4),
         "kn_r": (5.8, 3.1), "an_r": (6.4, 1.9), "el_l": (3.7, 6.4), "wr_l": (3.6, 5.5)}
    for a, b in (("sh_l", "sh_r"), ("sh_l", "hip_l"), ("sh_r", "hip_r"), ("hip_l", "hip_r"), ("sh_r", "el_r"), ("el_r", "wr_r"), ("sh_l", "el_l"), ("el_l", "wr_l"), ("hip_l", "kn_l"), ("kn_l", "an_l"), ("hip_r", "kn_r"), ("kn_r", "an_r")):
        ax.plot(*zip(J[a], J[b]), color="#444444", lw=1.1)
    ax.add_patch(Circle(J["head"], 0.5, fc="white", ec="#444444", lw=1.1))
    msh, mhp = np.mean([J["sh_l"], J["sh_r"]], 0), np.mean([J["hip_l"], J["hip_r"]], 0)
    ax.add_patch(FAP((2.9, msh[1]), (2.9, mhp[1]), arrowstyle="<->", mutation_scale=5, color=C["verm"], lw=0.9)); ax.text(2.7, (msh[1] + mhp[1]) / 2, "ℓ", fontsize=7.0, color=C["verm"], ha="right", va="center")
    ax.plot([2.8, msh[0]], [msh[1], msh[1]], color=C["verm"], lw=0.4, ls=":"); ax.plot([2.8, mhp[0]], [mhp[1], mhp[1]], color=C["verm"], lw=0.4, ls=":")
    ax.add_patch(FAP(J["wr_r"], (8.7, 7.7), arrowstyle="<->", mutation_scale=5, color=C["blue"], lw=0.8)); ax.text(6.6, 8.25, "$d_j$ ≤ 0.8ℓ", fontsize=5.6, color=C["blue"])
    ax.add_patch(FAP(J["an_r"], (6.4, 1.2), arrowstyle="<->", mutation_scale=5, color="#2E7D4F", lw=0.8)); ax.text(6.6, 1.45, "$d_j$ ≤ 1.2ℓ", fontsize=5.6, color="#2E7D4F")
    ax.add_patch(FAP(J["sh_l"], J["sh_r"], arrowstyle="-|>", mutation_scale=6, color="black", lw=0.9)); ax.text(5.0, 7.0, "$w$", fontsize=6.6)
    nrm = np.array([J["sh_r"][1] - J["sh_l"][1], -(J["sh_r"][0] - J["sh_l"][0])]); nrm = nrm / np.linalg.norm(nrm)
    st = np.array(J["sh_r"]) + np.array([0.4, 0.0])
    ax.add_patch(FAP(tuple(st), tuple(st + 1.4 * nrm), arrowstyle="-|>", mutation_scale=7, color=C["purple"], lw=1.2)); ax.text(st[0] + 0.3, st[1] - 1.5, "$u$", fontsize=6.6, color=C["purple"])
    ax.add_patch(FAP((0.4, 9.4), (1.8, 9.4), arrowstyle="-|>", mutation_scale=7, color=C["orange"], lw=1.1)); ax.text(2.0, 9.3, "$r_c$ (camera reference)", fontsize=5.6, color="#8A5A00")
    ax.text(0.1, 0.1, "facing away:\n$f$ ≥ 0.2 and cos φ < −0.4\nφ: angle between $u$ and $r_c$\n(generic pose)", fontsize=5.4, color="#333333", va="bottom")
    panel(ax, "c", x=0.04, y=0.97)
    save(fig, "fig2_setup")
    pd.DataFrame([{"panel": "b", "item": "crop_px", "x0": x0, "x1": x1, "y0": y0, "y1": y1}, {"panel": "b", "item": "climbing_axis_ground_end", "x0": float(pg[0]), "y0": float(pg[1])},
                  {"panel": "b", "item": "climbing_axis_cab_end", "x0": float(pc[0]), "y0": float(pc[1])}]).to_csv(OUT / "Figure_2_source.csv", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig1_overview(); fig2_setup(); fig2_heldout(); fig1(); figS_diag(); figS_cv(); fig4(); fig5()


if __name__ == "__main__":
    main()
