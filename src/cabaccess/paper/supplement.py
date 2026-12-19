"""Supplementary Tables S1-S29 from the aggregate results (``results/paper_metrics.json``). Each table is written as a
LaTeX float (``outputs/paper/supplement/table_S<n>.tex``) and all of them together as ``supplementary_tables.tex``;
the captions of the supplementary figures go to ``figure_captions.txt``. Run after ``cabaccess.paper.tables``, whose
full in-domain, held-out and deferral tables are included here."""
from __future__ import annotations

import re

from cabaccess.paper.io import OUT as PAPER_OUT
from cabaccess.paper.io import metrics
from cabaccess.paper.numbering import load_order, number, resolve
from cabaccess.paper.spelling import americanize

S = metrics()
OUT = PAPER_OUT / "supplement"
RV = S["analyses"]; A3 = RV["amendment3"]; O = RV["original_analysis"]
CAM = {"door_A": "Tractor A door camera", "door_B2": "Tractor B door camera", "mevo_A": "Tractor A in-cab camera", "mevo_B": "Tractor B in-cab camera", "door_B1": "Second door position, tractor B"}
NAME = {**S["names"], "B5": "Temporal model", "kp_only": "Temporal model, keypoint channels only", "B3_kp": "Gradient boosting, keypoint summaries"}


NICE = [(r"queue: gold", "queue: stratified random"), (r"queue: qa", "queue: extraction-quality flags"), (r"queue: relabel", "queue: blind repeats"),
        (r"pool: v4test", "inside fixed-test-set blocks (excluded from the pool)"), (r"pool: dev\b", "pool: development pool"), (r"pool: straddler", "pool: straddling clips"),
        (r" \(I16; in-domain cost\)", " (in-domain cost)"), (r"per-mount normalisation", "per-camera normalization"),
        (r"MotionBERT H36M lifter", "MotionBERT lifter trained on Human3.6M"), (r"MotionBERT DSTformer fused with the v5 channels", "MotionBERT dual-stream Transformer fused with the 164 feature channels"),
        (r"\bdoor_B2\b", "tractor B door camera"), (r"\bdoor_A\b", "tractor A door camera"), (r"\bmevo_A\b", "tractor A in-cab camera"), (r"\bmevo_B\b", "tractor B in-cab camera"),
        (r"\bdoor_B1\b", "second door position, tractor B"), (r"dedicated_calibration_blocks", "dedicated blocks"), (r"class_weighted_bce", "class-weighted cross-entropy"), (r"^tcn$", "temporal convolution"), (r"^gru$", "gated recurrent unit"), (r"^transformer$", "Transformer"), (r"\bfold([0-4])\b", lambda m: f"fold {int(m.group(1)) + 1}")]


def nice(s: str) -> str:
    import re
    for pat, rep in NICE:
        s = re.sub(pat, rep, s)
    return s


def esc(s) -> str:
    s = nice(str(s))
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("−", "$-$"), ("±", "$\\pm$"), ("≥", "$\\geq$"), ("≤", "$\\leq$"), ("κ", "$\\kappa$"), ("→", "$\\to$"), ("α", "$\\alpha$")):
        s = s.replace(a, b)
    return s


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def ci(x, lo, hi):
    return f"{x:.3f} [{lo:.3f}, {hi:.3f}]"


def dci(x, lo, hi):
    return re.sub(r"[+−]0\.000\b", "0.000", f"{x:+.3f} [{lo:+.3f}, {hi:+.3f}]".replace("-", "−"))


def table(caption, label, header, rows, spec=None, note=None, size="\\scriptsize"):
    spec = spec or ("l" + "c" * (len(header) - 1))
    L = [f"\\begin{{table}}[h!]\n\\centering{size}\n\\caption{{{esc(caption)}}}\\label{{{label}}}\n\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\n\\toprule",
         " & ".join(esc(h) for h in header) + "\\\\\n\\midrule"]
    for r in rows:
        L.append(" & ".join(esc(c) for c in r) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}")
    if note:
        L.append(f"\\\\[2pt]\\begin{{minipage}}{{0.95\\textwidth}}\\scriptsize {esc(note)}\\end{{minipage}}")
    L.append("\\end{table}\n")
    return "\n".join(L)




def main() -> None:
    out = []
    # ---- S1 hyper-parameters per fold (corrected runs)
    pf = S["model"]["per_fold"]; rows = []
    for k in sorted(pf):
        v = pf[k]; c = v["encoder_cfg_run"]
        depth = c.get("n_blocks", c.get("n_layers"))
        rows.append([k.replace("fold", "Fold "), v["family"], f"{c['d_model']}", f"{depth}", f"{c.get('dropout', 0):.3f}", f"{v.get('lr', 0):.2e}", v.get("imbalance", ""), f"{v['encoder_params']:,}", f"{v['n_params']:,}"])
    out.append(table("Encoder configuration of the temporal model per fold (corrected runs: the searched configuration of the family chosen on inner validation)", "tab:s1",
                     ["Fold", "Family", "Width", "Depth", "Dropout", "Learning rate", "Imbalance handling", "Encoder parameters", "Full model"], rows,
                     note="Width and depth as built; depth = residual blocks (temporal convolution) or layers. Gated attention pooling: encoder width to 64, 64 to 1. Head dropout 0.2. AdamW, cosine schedule, gradient clipping 1.0, batch 32, at most 80 epochs, patience 12."))
    # ---- S2 original vs corrected in-domain
    Rn, Ro = S["results_in_domain"]["systems"], O["results_in_domain"]["systems"]; rows = []
    for code in ["B0", "B3", "B2", "B4", "B5", "B6", "B5_tcn", "B5_gru", "B5_tr", "abl_mean", "abl_noaux", "abl_noeng", "abl_pose", "abl_nokp", "B5_mb_frozen", "B5_mb_ft", "A1", "A2", "A3", "A4", "A5", "A6", "A7"]:
        if code in Rn and code in Ro:
            a, b = Ro[code], Rn[code]
            rows.append([NAME.get(code, code), ci(a["auprc"], a["auprc_lo"], a["auprc_hi"]), ci(b["auprc"], b["auprc_lo"], b["auprc_hi"]), f3(b["auroc"]), f"{b['auprc_mean']:.3f} ± {b['auprc_sd']:.3f}"])
    M5 = RV["checks"]["evaluation_checks"]["conformal_models"]["conformal_models_without_calibration_blocks"]; MO = RV["checks"]["operating_points"]
    rows.append(["Temporal model, conformal-analysis runs (main Table 3)", "—", ci(M5["auprc"], M5["lo"], M5["hi"]), f3(M5["auroc"]), "first seed only"])
    out.append(table("In-domain cross-validation, original analysis and corrected runs", "tab:s2", ["System", "Original", "Corrected", "AUROC, corrected", "Mean ± SD, folds × seeds"], rows, spec="lcccc", size="\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
                     note="Pooled area under the precision–recall curve of the first seed with 95 % cluster-bootstrap intervals over time blocks. The rule engine and gradient boosting do not use the neural input coding and are identical in both columns. "
                          f"At the frozen threshold the conformal-analysis runs recalled {f3(MO['conformal_analysis_runs']['recall'])} of high-risk units at precision {f3(MO['conformal_analysis_runs']['precision'])} (F1 {f3(MO['conformal_analysis_runs']['f1'])}), against {f3(MO['table2_temporal_model']['recall'])}, {f3(MO['table2_temporal_model']['precision'])} and {f3(MO['table2_temporal_model']['f1'])} for the Table 2 model (first seed)."))
    # ---- S3 summary features (all 55)
    a11 = A3["descriptives"]["A11"]; feats = sorted(A3.get("a11_features", []), key=lambda r: -r["mean_abs_shap"])
    from cabaccess.paper.feature_descriptions import DESC
    missing = [r["feature"] for r in feats if r["feature"] not in DESC]
    if missing:
        raise ValueError(f"summary features without a description: {missing}")
    rows = [[str(k + 1), r["feature"].replace("_", " "), DESC[r["feature"]], r["source_group"], f"{r['mean_abs_shap']:.3f}", f"{r['gain_share']:.3f}"] for k, r in enumerate(feats)]
    out.append(table(f"Gradient boosting: all {a11['n_features']} per-unit summary features, by importance", "tab:s3", ["Rank", "Feature (code)", "Description", "Source channel group", "Mean |SHAP|", "Gain share"], rows, spec="r>{\\raggedright\\arraybackslash}p{2.6cm}>{\\raggedright\\arraybackslash}p{6.2cm}>{\\raggedright\\arraybackslash}p{2.3cm}cc", size="\\tiny",
                     note=f"{a11['n_features']} features: fractions, durations, extremes and means of frames meeting a condition (for example facing away, fewer than three contacts on the steps, airborne), computed per unit from the 164 frame-level channels (frac: fraction of frames; readable: frames with a readable facing estimate; eng: rule-engine output; R3, R4, R5: the rule engine's torso-away, head-away and fewer-than-three-contacts alerts; ctx: context track). Importances: seed-0 boosters of the five folds; gain shares normalised per fold and averaged; SHAP (SHapley Additive exPlanations) = mean absolute TreeSHAP contribution."))
    # ---- S4 z-score diagnostics
    Z = A3["zscore_diagnostics"]["splits"]; rows = []
    for split, v in Z.items():
        top = [c for c in v["channels_original_max_abs_z_gt10"]][:3]
        flag = next((c for c in v["channels_original_max_abs_z_gt10"] if c["channel"] == "masks_reliable"), None)
        rows.append([split.replace("holdout_", "held out: ").replace("train", "trained on "), f"{len(v['channels_original_max_abs_z_gt10'])}", "; ".join(f"{c['channel']} {c['original_max_abs_z']:.3g}" for c in top),
                     f"{flag['original_max_abs_z']:.3g}" if flag else "≤ 10", f"{v['d1_max_abs_z_overall']:.1f}", ", ".join(v["d1_dropped"]) or "none"])
    out.append(table("Input-scale diagnostics per training split: channels whose largest |z| on the scored set exceeded 10 under the original coding", "tab:s4",
                     ["Split", "Channels > 10", "Largest three (original)", "Mask-availability flag", "Largest |z|, corrected", "Dropped (corrected)"], rows, spec="lccccc", size="\\tiny",
                     note="Statistics fitted on each split's inner training part. Under the original coding every channel was coded as (x − μ)/(σ + 10$^{-6}$); the mask-availability flag is constant in the training data of the held-out tractor B in-cab split and of the split trained on tractor A, so it codes to about −1,000,000. Heavy-tailed keypoint and speed channels reach |z| of 30 to 130 under both codings; this is genuine shift, not the defect. Channel names: kp\\_<joint>\\_x, keypoint x coordinate (l/r: left/right; kn: knee; an: ankle); RF/LF\\_speed, right/left foot speed; masks\\_reliable, the mask-availability flag."))
    # ---- S5 held-out paired comparisons (pre-specified: bootstrap, DeLong, McNemar, operating points)
    LP = A3.get("loco_pairs", {}); Cs = S["results_camera"]["systems"]; Tr = S["results_tractor"]; rows = []
    for cam in ("door_A", "door_B2", "mevo_A", "mevo_B"):
        x = LP.get(f"B3 − B5 ({cam})")
        if x:
            b = x["bootstrap_auprc"]; dl = x["delong"]; mc = x["mcnemar"]
            rows.append([CAM[cam], f"{b['diff']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]", f"{dl['diff']:+.3f} (p {dl['p']:.3f})", f"{mc['only_a_correct']} / {mc['only_b_correct']} (p {'< 0.001' if mc['p'] < 0.001 else format(mc['p'], '.3f')})",
                         f"{Cs['B5'][cam]['recall']:.3f} / {Cs['B5'][cam]['precision']:.3f}", f"{Cs['B3'][cam]['recall']:.3f} / {Cs['B3'][cam]['precision']:.3f}"])
    for key, lab in (("trainA_scored_on_B", "Trained on A, scored on B"), ("trainB_scored_on_A", "Trained on B, scored on A")):
        c = Tr[key]["comparisons"]["B5 − B3"]; dl = c["delong"]; mc = c["mcnemar"]; s5, s3 = Tr[key]["systems"]["B5"], Tr[key]["systems"]["B3"]
        rows.append([lab, f"{-c['diff']:+.3f} [{-c['hi']:+.3f}, {-c['lo']:+.3f}]", f"{-dl['diff']:+.3f} (p {dl['p']:.3f})", f"{mc['only_b_correct']} / {mc['only_a_correct']} (p {'< 0.001' if mc['p'] < 0.001 else format(mc['p'], '.3f')})",
                     f"{s5['recall']:.3f} / {s5['precision']:.3f}", f"{s3['recall']:.3f} / {s3['precision']:.3f}"])
    out.append(table("Held-out comparisons of gradient boosting with the temporal model (TCN configuration), corrected coding: paired differences and operating points", "tab:s5",
                     ["Held-out set", "Δ PR-AUC [95 % CI]", "Δ AUROC (DeLong p)", "Correct only: GB / temporal (McNemar p)", "Temporal: recall / precision", "GB: recall / precision"], rows, spec="lccccc", size="\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
                     note="Pre-specified held-out tests of the analysis plan, first seed. PR-AUC: area under the precision–recall curve; GB: gradient boosting on summary features; Δ = GB minus temporal model; the AUROC values of both systems are in Table S[prox] (all units). Paired cluster bootstrap over the held-out set's time blocks (2,000 resamples). McNemar counts compare correct verdicts at each system's frozen threshold (recall target 0.90 on its own inner validation), so they reflect the two operating points as much as the ranking."))
    # ---- S5 (continued)
    a8 = A3.get("a8_deployable")
    if a8:
        Cs = S["results_camera"]["systems"]; sh = A3.get("a8_shift", {})
        rows = [[r["minutes"], CAM[r["camera"]], f3(r["auprc"]), f"{r['used_minutes']:.2f}", f3(Cs["A1"][r["camera"]]["auprc"]), f3(Cs["B5"][r["camera"]]["auprc"])] for r in a8["rows"]]
        zero = "; ".join(f"{CAM.get(c, c)}: {', '.join(v['constant_in_footage_varying_in_units']) or 'none'} (median |mean shift| {v['median_abs_shift_sd']:.2f} SD)" for c, v in sh.items() if c in ("door_A", "door_B2", "mevo_A", "mevo_B"))
        note = a8["note"] + " Reference columns: per-camera normalization with statistics of the held-out camera's labelled units (transductive) and the temporal model without per-camera statistics, both seed 0 (Table S[oodfull]). Continuous channels constant in the unlabelled footage but varying in the labelled units, which the corrected coding maps to 0 on that camera, and the median absolute shift of channel means between footage and labelled units in labelled-unit standard deviations: " + zero + "."
        out.append(table("Deployable per-camera normalization: statistics of the held-out camera from its unlabelled footage only", "tab:s5", ["Footage requested (min)", "Held-out camera", "Unlabelled-footage statistics", "Footage used (min)", "Labelled-unit statistics", "No per-camera statistics"], rows, spec="clcccc", note=note + " Channel names: n\\_persons, number of people in view; eng\\_grip\\_L/R, the rule engine's left/right hand-grip outputs."))
    # ---- S6 channel-group isolation, cross-tractor
    T = S["results_tractor"]; rows = []
    for g in ("keypoints", "contact", "facing", "kinematics", "context", "quality", "engine"):
        key = f"Ag{g}"
        rows.append([S["group_names"].get(g, g), f3(T["trainA_scored_on_B"]["systems"][key]["auprc"]), f3(T["trainB_scored_on_A"]["systems"][key]["auprc"])])
    rows.insert(0, ["none (temporal model, TCN configuration)", f3(T["trainA_scored_on_B"]["systems"]["B5"]["auprc"]), f3(T["trainB_scored_on_A"]["systems"]["B5"]["auprc"])])
    out.append(table("Cross-tractor channel-group isolation under the corrected coding: one channel group standardized with the scored tractor's own camera statistics", "tab:s6", ["Channel group", "Trained on A, scored on B", "Trained on B, scored on A"], rows, spec="lcc",
                     note="First seed. Re-scored once under the third amendment."))
    # ---- S7 proximity
    PX = A3["analyses"]["A6_prevalence_aware"]["held_out_perception_proximity"]["d1"]; rows = []
    for k, v in PX.items():
        rows.append([k.replace("B0/", "Rule engine, ").replace("B3/", "Gradient boosting, ").replace("B5/", "Temporal model, ").replace("held_out_", "held out ").replace("cross_tractor_trainA", "trained on A").replace("cross_tractor_trainB", "trained on B"),
                     f"{v['all']['auprc']:.3f} / {v['all']['auroc']:.3f}", f"{v['excluding_near']['auprc']:.3f} / {v['excluding_near']['auroc']:.3f}", f"{v['excluding_near']['no_skill']:.3f}", f"{v['n_excluded']}"])
    out.append(table("Held-out results after excluding units within 2 s of a perception training frame (corrected runs)", "tab:s7", ["System, held-out set", "All units: PR-AUC / AUROC", "Excluding nearby: PR-AUC / AUROC", "No-skill level after exclusion", "Units excluded"], rows, spec="lcccc", size="\\tiny",
                     note="The exclusion removes near-duplicate frames but not the frontend's exposure to each camera's viewpoint (the perception models were trained on frames from every camera position)."))
    # ---- S9 families on held-out sets
    FH = A3["extra"]["families_heldout_cameras"]; rows = []
    for m, lab in (("B5_tcn", "Temporal convolution"), ("B5_gru", "Gated recurrent unit"), ("B5_tr", "Transformer")):
        fam = {"B5_tcn": "Ftcn", "B5_gru": "Fgru", "B5_tr": "Ftr"}[m]
        rows.append([lab] + [f3(FH[m][c]["auprc"]) for c in ("door_A", "door_B2", "mevo_A", "mevo_B")] + [f3(T["trainA_scored_on_B"]["systems"][fam]["auprc"]), f3(T["trainB_scored_on_A"]["systems"][fam]["auprc"])])
    out.append(table("The three encoder families on the held-out sets (first fold's searched settings, corrected coding)", "tab:s9", ["Family", "Held out: A door", "B door", "A in-cab", "B in-cab", "A→B", "B→A"], rows, spec="lcccccc",
                     note="Pooled area under the precision–recall curve, first seed. The temporal model (TCN configuration) is the first row."))
    # ---- S10 fixed test set
    F = S["results_fixed_test"]["systems"]; Fo = O["results_fixed_test"]["systems"]; rows = []
    for code in ("B0", "B1", "B3", "B2", "B5", "B6"):
        if code in F:
            rows.append([NAME.get(code, code), ci(Fo[code]["auprc"], Fo[code]["lo"], Fo[code]["hi"]) if code in Fo else "", ci(F[code]["auprc"], F[code]["lo"], F[code]["hi"])])
    out.append(table("Session-sharing fixed test set (63 climbs, 8 high risk; descriptive only)", "tab:s10", ["System", "Original", "Corrected (third amendment)"], rows, spec="lcc",
                     note="Shares four recording sessions and both operator appearance groups with the development pool; intervals rest on five test spans and are uninformative."))
    # ---- S11 calibration
    C3 = A3["analyses"]["A3_calibration"]["d1"]; rows = []
    for code in ("B0", "B3", "B2", "B4", "B5", "B6"):
        v = C3[code]; rows.append([NAME.get(code, code), f3(v["pooled"]["ece_equal_mass"]), f3(v["pooled"]["brier"])] + [f3(v["per_fold"][f"fold{k}"]["threshold"]) for k in range(5)])
    out.append(table("Calibration and frozen thresholds (corrected runs, first seed)", "tab:s11", ["System", "Expected calibration error (10 equal-mass bins)", "Brier", "θ fold 1", "θ 2", "θ 3", "θ 4", "θ 5"], rows, spec="lccccccc", size="\\tiny",
                     note="Threshold frozen on each fold's calibrated inner validation for a 0.90 high-risk recall target; the rule engine has a fixed decision rule."))
    # ---- S12 calibration-set sizes
    D = A3["analyses"]["D6_conformal"]; rows = [[f"Fold {int(f[4:]) + 1}", str(x["calibration"]["n_units"]), str(x["calibration"]["n_high"]), str(x["calibration"]["n_blocks"]), x["calibration"]["used"]] for f, x in D["in_domain"]["alpha_0.10_marginal"]["per_fold"].items()]
    CS = A3.get("calibration_sizes", {})
    for i, row in enumerate(rows):
        f = list(D["in_domain"]["alpha_0.10_marginal"]["per_fold"])[i]
        row.insert(4, f"{CS['in_domain'][f]['fraction'] * 100:.0f} % of {CS['in_domain'][f]['training_part']:,}" if f in CS.get("in_domain", {}) else "")
    for cam, x in D["leave_one_camera_out"]["alpha_0.10_marginal"].items():
        c = CS.get("leave_one_camera_out", {}).get(cam, {})
        rows.append([f"held out {CAM[cam]}", str(c.get("n_units", "")), str(c.get("n_high", "")), str(c.get("n_blocks", "")), "", x["calibration_used"]])
    for key, lab in (("trainA", "trained on tractor A"), ("trainB", "trained on tractor B")):
        c = CS.get("cross_tractor", {}).get(key)
        if c:
            rows.append([lab, str(c["n_units"]), str(c["n_high"]), str(c["n_blocks"]), "", "inner-validation set (fallback)" if c["used"] == "inner_validation_fallback" else c["used"]])
    out.append(table("Conformal calibration sets", "tab:s12", ["Model", "Units", "High risk", "Time blocks", "Share of training part", "Conformal calibration set"], rows, spec="lccccl",
                     note="Blocks drawn in a fixed random order from the training part (blocks larger than 20 % of it skipped) until at least 15 % of its units and at least 30 high-risk units were reached; held-out models draw them from the training cameras or tractor. For the model trained on tractor B the eligible blocks held only 13 units and no high-risk unit (the row gives that attempt), so its inner-validation set served as conformal calibration set."))
    # ---- S8 pilots
    P = S.get("pilots", {}).get("comparisons", {})
    if P:
        rows = [[k, dci(v["diff"], v["lo"], v["hi"]), f3(v.get("p_bootstrap")), f3(v.get("p_corrected_t"))] for k, v in P.items()]
        out.append(table("Pilot ideas re-run with the corrected encoder and coding (one seed, fixed hyper-parameters; paired against the temporal convolution on the same folds)", "tab:s8", ["Idea", "Δ area under the PR curve [95 % CI]", "p (bootstrap)", "p (corrected t)"], rows, spec="lccc", size="\\tiny",
                         note="Sixteen ideas were considered and eleven piloted (32 pilot runs in the original analysis). Seven are in this table: 3D joint lifting, the pretrained motion encoder (frozen and fine-tuned), the rule-consistency loss, stability channels, soft targets for the former medium class, precursor forecasting and per-camera normalization; focal loss and class-balanced sampling are imbalance options of the search, shown for completeness. Conformal deferral, robustness to perception noise and cross-camera generalization are reported in the main text; counterfactual explanations (40 high-risk units explained, the first edit was facing the machine in all 40) are not used in the paper. Five ideas were not piloted (state-space encoder, video foundation-model branch, a vision-language judge, a body-tractor contact graph and simulation-generated rare events; reasons in the analysis records)."))
    # ---- S13 rater agreement breakdown
    R2 = A3["rater_agreement"]; IC = RV["checks"]["intra_rater_confusion"]; rows = []
    for k, v in R2["breakdown_pre_reveal"].items():
        rows.append([k.replace("=", ": "), str(v["n"]), f3(v["binary_agreement"]), f"{v['binary_kappa']:.3f} [{v['binary_kappa_ci95_cluster_bootstrap'][0]:.2f}, {v['binary_kappa_ci95_cluster_bootstrap'][1]:.2f}]", f"{v['n_high_R1']} / {v['n_high_R2']}"])
    out.append(table("Same-rater agreement on the 92 overlap climbs, by subgroup: the rater's first, pre-reveal dashboard saves vs the labels derived from the rater's own clips", "tab:s13", ["Subgroup", "Climbs", "Agreement", "Binary κ [95 % CI]", "High risk, clip-derived / dashboard"], rows, spec="lcccc", size="\\tiny",
                     note=f"All risk labels are one rater's (the first author). Binary confusion of the first, pre-reveal saves against the clip-derived labels: both high {IC['both_high']}, clip-derived high only {IC['clip_high_only']}, dashboard high only {IC['dashboard_high_only']}, both low {IC['both_low']}. On these climbs the rater changed {R2['r2_changed_after_first_save']} dashboard labels after the reveal ({R2['r2_changed_binary_after_first_save']} across the high/low boundary). One climb edited on the dashboard after the corpus was frozen keeps its frozen label. View: same = the clip-derived label from clips on the same camera; cross = from the other camera's clips. Subgroups with fewer than 10 climbs are not shown (so the camera rows sum to fewer than 92). Queues of the episode dashboard: stratified random = sample by camera and direction; extraction-quality flags = climbs flagged for few keypoints, unusual length or unclear direction; blind repeats = climbs that already carried a label derived from the rater's clips, shown again without it; the reference keeps the dashboard label as saved at the corpus freeze."))
    # ---- S14 high-risk composition, contact agreement
    A4 = A3["descriptives"]["A4"]; rows = [[k, str(v)] for k, v in A4["combinations"].items()]
    M12 = RV["checks"]["evaluation_checks"]["class_feature_shares"]
    rows += [["Any frame, high-risk vs low-risk units", f"{M12['high_risk']['units']} / {M12['low_risk']['units']}"],
             ["  facing away", f"{M12['high_risk']['any_facing_away']} / {M12['low_risk']['any_facing_away']}"],
             ["  fewer than three contacts on the steps", f"{M12['high_risk']['any_below3_contacts_on_steps']} / {M12['low_risk']['any_below3_contacts_on_steps']}"],
             ["  airborne", f"{M12['high_risk']['any_airborne']} / {M12['low_risk']['any_airborne']}"],
             ["  none of these", f"{M12['high_risk']['none']} / {M12['low_risk']['none']}"]]
    out.append(table("Composition of the development-pool units by rule-engine evidence: combinations among the 320 high-risk units, and each kind of evidence among high-risk and low-risk units", "tab:s14", ["Evidence in any frame (rule engine)", "Units"], rows, spec="lc",
                     note=f"Derived from the rule engine's measurements on the primary person, not from the labels; no label was changed. The contact counts rest on a single-view estimate with kappa 0.14 against hand counts and are not interpretable as contact behaviour; {M12['low_risk']['no_valid_frame']} low-risk units have no detected person. Units without rule evidence: " + f"{A4['no_rule_evidence']['n']}, of which {A4['no_rule_evidence']['by_camera'].get('mevo_A', 0)} on the tractor A in-cab camera and {A4['no_rule_evidence']['never_on_steps']} never on the steps."))
    A5 = A3["descriptives"]["A5"]["dev"]; rows = [[CAM.get(c, "All development frames"), str(v["n"]), f3(v["agreement"]), f3(v["kappa"]), f3(v["prevalence_ge3_hand_count"]), f3(v["prevalence_ge3_estimate"])] for c, v in A5.items()]
    out.append(table("Single-view contact estimate vs hand count (three or more contacts vs fewer), development frames", "tab:s15", ["Camera", "Frames", "Agreement", "Cohen's κ", "≥ 3 by hand count", "≥ 3 by estimate"], rows, spec="lccccc"))
    # ---- S16 prevalence-aware subgroups
    SG = A3["analyses"]["A6_prevalence_aware"]["in_domain_subgroups"]["d1"]; rows = []
    for g in ("direction_any=egress", "direction_any=ingress", "masks=usable", "masks=not usable", "near_perception_frame=True", "near_perception_frame=False"):
        for code in ("B0", "B3", "B5"):
            v = SG[code].get(g)
            if v:
                rows.append([g.replace("direction_any=", "direction: ").replace("masks=usable", "railing masks after consensus: present").replace("masks=not usable", "railing masks after consensus: none (removed)").replace("near_perception_frame=True", "near a perception frame").replace("near_perception_frame=False", "not near"), NAME[code], str(v["n"]), f3(v["no_skill"]), f3(v["auprc"]), f3(v["auroc"]), f3(v["recall"])])
    out.append(table("Prevalence-aware subgroup comparison (seed ensemble, corrected runs)", "tab:s16", ["Subgroup", "System", "Units", "No-skill level", "PR-AUC", "AUROC", "Recall at θ"], rows, spec="llccccc", size="\\tiny",
                     note="The no-skill level of the area under the precision–recall curve equals prevalence, so PR-AUC is not comparable across subgroups with different prevalence; AUROC is prevalence-independent."))
    # ---- climb-reference sensitivity
    CSr = RV["checks"].get("climb_sensitivity", [])
    if CSr:
        import collections
        piv = collections.OrderedDict()
        for r in CSr:
            piv.setdefault((r["system"], r["scope"]), {})[r["reference"]] = r
        rows = [[f"{sy} ({sc})", *[f"{v[ref]['auprc']:.3f} / {v[ref]['auroc']:.3f}" if ref in v else "—" for ref in ("frozen", "first_save", "clip_derived")]] for (sy, sc), v in piv.items()]
        out.append(table("Climb reference sensitivity (evaluation only, no retraining): stored out-of-fold predictions re-scored with three climb references of the same rater", "tab:climbref",
                         ["System (units)", "Frozen dashboard saves (reference)", "First, pre-reveal saves", "Labels derived from the rater's clips"], rows, spec="lccc", size="\\scriptsize",
                         note="PR-AUC / AUROC, first seed. Clip labels are unchanged; only the 94 development-pool climbs change label (clip-derived labels where they exist). All risk labels are one rater's."))
    # ---- fourth amendment
    A4S = RV["checks"].get("amendment4")
    if A4S:
        rows = []
        for key, rec in A4S.items():
            lab = {"P4/door_A": "Tractor A door camera", "P4/door_B2": "Tractor B door camera", "P4/mevo_A": "Tractor A in-cab camera", "P4/mevo_B": "Tractor B in-cab camera", "P2/A": "Trained on A, scored on B", "P2/B": "Trained on B, scored on A"}[key]
            r4 = rec.get("amendment_4", {})
            if key.startswith("P4/"):
                cam = key[3:]; r3 = {m: S["results_camera"]["systems"][m][cam] for m in ("B5", "B3")}           # third-amendment values exactly as in Table 3
            else:
                r3 = {m: S["results_tractor"]["trainA_scored_on_B" if key == "P2/A" else "trainB_scored_on_A"]["systems"][m] for m in ("B5", "B3")}
            cell = lambda r, m: f"{r[m]['auprc']:.3f} [{r[m]['lo']:.3f}, {r[m]['hi']:.3f}]" if m in r else "—"
            dif = lambda r: (lambda b: f"{b['diff']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]")(r["B3 − B5"]["bootstrap"]) if "B3 − B5" in r else "—"
            rows.append([lab, cell(r3, "B5"), cell(r4, "B5"), cell(r3, "B3"), cell(r4, "B3"), dif(r4)])
        out.append(table("Fourth amendment (post hoc sensitivity analysis): held-out results with hyper-parameters searched on each held-out split's own training data", "tab:a4",
                         ["Held-out set", "TM, third", "TM, fourth", "GB, third", "GB, fourth", "GB − TM, fourth"], rows, spec="lccccc", size="\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
                         note="PR-AUC of the first seed with 95 % cluster-bootstrap intervals over the held-out set's time blocks; GB: gradient boosting; TM: temporal model; third, fourth: the amendment under which the set was scored. The third amendment used the first development fold's searched settings, whose search data contained units of every camera and both tractors; the fourth amendment searched 20 trials per system on each split's training data only (held-out units untouched) and scored the held-out sets once."))
    GEN_KEYS = ["hyper", "orig", "feat", "z", "pairs", "a8", "group", "prox", "fam", "fixed", "calib", "calibsets", "pilots", "rater", "composition", "contact", "subgroups", "climbref", "a4"]
    T = dict(zip(GEN_KEYS[:len(out)], out))                                                 # tables not yet available drop out
    # ---- perception model selection
    PS = RV["checks"]["perception_selection"]
    NM = {"yolo11s-seg": "YOLO11-s", "yolo11m-seg": "YOLO11-m", "yolo26s-seg": "YOLO26-s", "yolo26m-seg": "YOLO26-m", "rfdetr-seg-s": "RF-DETR-Seg-S", "rfdetr-seg-m": "RF-DETR-Seg-M",
          "mask2former-swin-large": "Mask2Former Swin-L", "maskdino-r50": "Mask DINO R50", "vitpose-plus-base": "ViTPose++-B", "vitpose-plus-large": "ViTPose++-L", "rtmpose-m": "RTMPose-M",
          "yolo11m-pose": "YOLO11-m pose", "yolo26s-pose": "YOLO26-s pose", "yolo26m-pose": "YOLO26-m pose"}
    vci = lambda v: f"{v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"
    rows = [[NM[r["model"]] + (" (chosen)" if r["selected"] else ""), vci(r["val"]["mask_AP"]), f"{r['val']['mask_AP50']['mean']:.3f}", f"{r['val']['AP_stairs']['mean']:.3f}", f"{r['val']['AP_left_railing']['mean']:.3f}", f"{r['val']['AP_right_railing']['mean']:.3f}",
             f"{r['test_mean_of_fold_models']['AP']:.3f}", "yes" if r["in_best_CI"] else "no", f"{r['e2e_ms']:.1f}", f"{r['params_m']:.1f}"] for r in PS["segmentation"]]
    T["sp1"] = table("Instance-segmentation model comparison (steps, left railing, right railing)", "tab:sp1",
                     ["Candidate", "Mask AP, held-out sessions [95 % CI]", "AP50", "AP stairs", "AP left rail", "AP right rail", "Mask AP, test folder", "In best CI (test)", "ms per frame", "Parameters (M)"], rows, spec="lccccccccc", size="\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
                     note=f"All candidates fine-tuned from COCO weights. The chosen model refitted on all 283 development frames scored {S['perception']['mask_ap_test_folder']:.3f} on the test folder. Held-out sessions: mean over the five session-grouped validation folds of the 283 development frames with 95 % t-interval (AP50 and per-class AP: fold means). Test folder: mean of the five fold models on the 37 test frames, which share both their recording sessions with the development frames; the selection rule ranked on these values (fastest candidate inside the best candidate's 95 % interval), although the plan reserved the test folder. Latency: end-to-end median at batch 1, faster precision, laptop GPU (Section S[secsel]).")
    rows = [[NM[r["model"]] + (" (chosen)" if r["selected"] else ""), vci(r["val"]["oks_AP"]), f"{r['val']['oks_AP50']['mean']:.3f}", f"{r['val']['PCK_wrists']['mean']:.3f}", f"{r['val']['PCK_ankles']['mean']:.3f}",
             f"{r['test_mean_of_fold_models']['AP']:.3f}", "yes" if r["in_best_CI"] else "no", f"{r['e2e_ms']:.1f}", f"{r['params_m']:.1f}"] for r in PS["pose"]]
    T["sp2"] = table("Pose-estimation model comparison (17 COCO keypoints)", "tab:sp2",
                     ["Candidate", "OKS AP, held-out sessions [95 % CI]", "AP50", "PCK wrists", "PCK ankles", "OKS AP, test folder", "In best CI (test)", "ms per frame", "Parameters (M)"], rows, spec="lcccccccc", size="\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
                     note=f"OKS: object keypoint similarity; PCK: percentage of correct keypoints. The chosen model refitted on all 283 development frames scored {S['perception']['keypoint_ap_test_folder']:.3f} on the test folder. As Table S[sp1]; top-down models (ViTPose++, RTMPose) include the person detector in their latency.")
    # ---- full main-text tables moved to the supplement (generated by cabaccess.paper.tables)
    for key, f in (("cvfull", "tableS_in_domain_full.tex"), ("oodfull", "tableS_heldout_full.tex"), ("rule", "tableS_evidence_rule.tex"), ("deffull", "tableS_deferral_full.tex")):
        T[key] = (PAPER_OUT / "tables" / f).read_text(encoding="utf-8")
    # ---- fifth amendment: ST-GCN-style skeleton baseline
    A5 = RV["checks"].get("amendment5") or {}
    if A5.get("development", {}).get("stgcn"):
        d = A5["development"]; rows = []
        for k, lab in (("stgcn", "ST-GCN-style skeleton model"), ("B5", "Temporal model"), ("B3", "Gradient boosting")):
            rows.append([lab, ci(d[k]["auprc"], d[k]["lo"], d[k]["hi"]), f3(d[k]["auroc"]), "—" if k != "stgcn" else ", ".join(f"{v:.3f}" for v in d["seed_auprc"].values())])
        for ref in ("B5", "B3"):
            b = d[f"stgcn − {ref}"]["bootstrap"]; rows.append([f"Skeleton model minus {'temporal model' if ref == 'B5' else 'gradient boosting'}", dci(b["diff"], b["lo"], b["hi"]), "", ""])
        ct = d.get("corrected_t_stgcn_vs_B5", {})
        H = A5.get("held_out", {})
        lab = {"P4/door_A": "Held out: tractor A door camera", "P4/door_B2": "Held out: tractor B door camera", "P4/mevo_A": "Held out: tractor A in-cab camera", "P4/mevo_B": "Held out: tractor B in-cab camera", "P2/A": "Trained on A, scored on B", "P2/B": "Trained on B, scored on A"}
        for key, rec in H.items():
            b5 = rec.get("stgcn − B5", {}).get("bootstrap")
            rows.append([lab[key], ci(rec["stgcn"]["auprc"], rec["stgcn"]["lo"], rec["stgcn"]["hi"]), f3(rec["stgcn"]["auroc"]), dci(b5["diff"], b5["lo"], b5["hi"]) if b5 else "—"])
        T["stgcn"] = table("Fifth amendment (exploratory, post hoc): ST-GCN-style skeleton baseline on the 17 keypoints", "tab:stgcn", ["System or set", "PR-AUC [95 % CI]", "AUROC", "Seeds / minus temporal model"], rows, spec="lccc",
                           note="Development pool: pooled first-seed values with 95 % cluster-bootstrap intervals over time blocks, paired differences on the same units"
                                + (f"; corrected resampled t-test of the skeleton model against the temporal model on fold means p = {ct['p']:.3f} (outside the Holm family)" if ct else "")
                                + ". Held-out sets: per-split search on each split's own training data, scored once under the fifth amendment; differences against the temporal model of the fourth amendment (same per-split search). Section S[seccmp].")
    # ---- figures
    FIG = {"figarch": ("figS_architecture.pdf", 0.98, "Detailed architecture. The frozen frontend feeds a feature layer that produces 164 channels per frame in seven groups. Gradient boosting scores 55 per-unit summaries of these channels; the temporal model codes the channels (indicator flags passed through, continuous channels standardized with training statistics), encodes them with a temporal encoder chosen per fold on inner validation, pools the frames with gated attention and reads the result with two heads on the pooled vector and two on every frame; only the high-risk probability is used at inference (dashed heads carry auxiliary training losses). Temperature calibration, a frozen threshold and a conformal set give the calibrated probability and the verdict or deferral. COCO: the Common Objects in Context keypoint convention; CE and BCE: cross-entropy and binary cross-entropy. Per-fold encoder settings are in Table S[hyper]."),
           "figdiag": ("figS_channel_groups.pdf", 0.98, "Pre-specified channel-group diagnosis on the held-out cameras: area under the precision--recall curve of the temporal model (TCN configuration, first seed) when per-camera statistics are applied to one channel group at a time. (a) Corrected coding (indicator flags unstandardized): the unadapted model already scores within the range of the group rows. (b) Original analysis: the quality group, which holds the mask-availability indicator, was the only one that repaired the tractor B in-cab camera (dashed cell). Per-camera units, high-risk shares, contact agreement and railing-mask availability are in Table 1B of the main text."),
           "figrob": ("fig5_robustness_and_subgroups.pdf", 0.98, "(a) Robustness to perception noise injected into the cached keypoints before the feature layer: area under the precision--recall curve against keypoint jitter and joint dropout for the temporal model and gradient boosting, with 95 % cluster-bootstrap bands and the five folds as thin lines. (b) Subgroups of the temporal model (seed ensemble, pooled out-of-fold) with cluster-bootstrap intervals; vertical ticks mark each subgroup's no-skill level, vermilion marks subgroups with fewer than 40 high-risk units, and labels give the area under the precision--recall curve, the AUROC and the number of units (high risk); the keypoint-confidence tertiles omit the 39 units without a detected person."),
           "figcv": ("figS_in_domain.pdf", 0.8, "Block-grouped five-fold cross-validation (corrected runs): filled markers are pooled out-of-fold values of the first seed, horizontal lines 95 % cluster-bootstrap intervals over time blocks (2,000 resamples), short vertical bars the mean over folds and seeds, open circles the fifteen fold × seed runs; the no-skill level of the development pool, 0.176, lies left of the axis range."),
           "figdef": ("fig4_conformal_deferral.pdf", 0.98, "Verdict deferral. (a) Error rate among issued verdicts against the single-label rate (fraction of units that receive a verdict) for split conformal deferral with conformal calibration blocks (marginal and class-conditional sets, one point per error level) and confidence-threshold deferral with a 0.5 verdict boundary. (b) Empirical coverage at a nominal 0.90 on each held-out camera, for all units and for high-risk units, with marginal and class-conditional sets from conformal calibration blocks of the training cameras. Table S[deffull] gives the error without deferral for comparison.")}
    # ---- perception validation (facing, contact by segmenter) and the rule-engine variant (sixth amendment)
    PV = RV["checks"].get("perception_validation") or {}
    CAMN = {"door_A": "Tractor A door camera", "door_B2": "Tractor B door camera", "mevo_A": "Tractor A in-cab camera", "mevo_B": "Tractor B in-cab camera", "door_B1": "Second door position, tractor B", "all": "All cameras"}
    if PV:
        rows = []
        for key, v in PV["A1_agreement"].items():
            scope, split = key.split("/")
            if "kappa" not in v:
                continue
            cm = v["confusion_rows_ref_cols_est"]
            rows.append([CAMN[scope] + (" (test folder)" if split == "test" else ""), f"{v['frames']}", f"{v['unreadable_share']:.3f}", f"{v['n']}", f"{v['agreement']:.3f}", "n/a" if v["kappa"] is None or v["kappa"] != v["kappa"] else f"{v['kappa']:.2f}", f"{cm[0][0]} / {cm[0][1]} / {cm[1][0]} / {cm[1][1]}"])
        sw = PV["A2_swaps"]
        swtxt = "; ".join(f"{k.replace('all/', 'all cameras, ')}: shoulders {v['shoulders']['swap_rate']:.3f} (n {v['shoulders']['n']}), hips {v['hips']['swap_rate']:.3f} (n {v['hips']['n']})" for k, v in sw.items() if k.startswith("all/"))
        a3 = "; ".join(f"{CAMN[c]}: " + ", ".join(f"k = {k} {x['mean_agreement']:.2f}" for k, x in v.items()) for c, v in PV["A3_annotation_count"].items() if c != "door_B1")
        T["facingval"] = table("Facing-estimate validation on the perception frames (post hoc, exploratory)", "facingval",
                               ["Camera", "Frames", "Unreadable share", "Readable", "Agreement", "κ", "Confusion FF / FA / AF / AA"], rows, spec="lcccccc", size="\\scriptsize\\setlength{\\tabcolsep}{3pt}",
                               note="Confusion: annotated orientation then estimate; F = facing the machine, A = facing away. Facing away (Eq. 4) from predicted keypoints of the session-held-out pose fold models (development frames) or the refitted model (test folder) against annotated orientation; reference vector r_c computed leave-one-session-out within each camera from annotated keypoints (test folder: all development frames of the camera). Left–right swaps of predicted against annotated joints: " + swtxt + ". Agreement against the number of annotated frames per camera used for r_c (50 seeded draws; k = all is in-sample): " + a3 + ". Definitions fixed before running (Section S[secval]).")
        C2 = PV["B2_contact"]; rows = []
        for scope in ["all", "door_A", "door_B2", "mevo_A", "mevo_B"]:
            v = C2[scope]
            rows.append([CAMN[scope], f"{v['paper_pipeline']['n']}"] + [f"{v[k]['agreement']:.3f} / " + ("n/a" if v[k]["kappa"] is None or v[k]["kappa"] != v[k]["kappa"] else f"{v[k]['kappa']:.2f}") for k in ("paper_pipeline", "yolo11s_oof", "yolo26m_oof")])
        dd = C2["kappa_diff_yolo26m_minus_yolo11s"]; TT = PV["B2_contact_test"]
        T["contactseg"] = table("Single-view contact (three or more contacts vs fewer) by segmenter, against hand counts (post hoc, exploratory)", "contactseg",
                                ["Camera", "Frames", "Paper pipeline: agreement / κ", "YOLO11-s out-of-fold", "YOLO26-m out-of-fold"], rows, spec="lcccc",
                                note=f"Development frames with a hand count. Paper pipeline: the frozen keypoints and sequence-consensus masks of the refitted segmenter (partly in-sample). On the tractor B in-cab camera these consensus masks contain no railing, although the railings are annotated and detected frame by frame (Section S[secval]); the out-of-fold per-frame masks keep them. Out-of-fold: per-frame masks of the session-held-out segmentation fold models (score ≥ 0.25), same keypoints and thresholds (hand {C2['thresholds']['hand_frac']}, foot {C2['thresholds']['foot_frac']} torso lengths). κ difference YOLO26-m minus YOLO11-s {dd['diff']:+.3f} (95 % cluster-bootstrap interval over {dd['sessions']} sessions {dd['lo']:+.3f} to {dd['hi']:+.3f}); by the rule fixed in advance, the contact limit holds with the evaluated segmenters. Test folder ({TT['n_frames']} frames): paper pipeline agreement {TT['paper_pipeline']['agreement']:.3f}, κ {TT['paper_pipeline']['kappa']:.2f}; mean over the five fold models YOLO11-s {TT['yolo11s-seg']['mean_agreement']:.3f} / {TT['yolo11s-seg']['mean_kappa']:.2f}, YOLO26-m {TT['yolo26m-seg']['mean_agreement']:.3f} / {TT['yolo26m-seg']['mean_kappa']:.2f}.")
    A6 = RV["checks"].get("amendment6") or {}
    if A6:
        d = A6["development"]; rows = [["Development pool", ci(d["variant"]["auprc"], d["variant"]["lo"], d["variant"]["hi"]), f3(d["variant"]["auroc"]), f"{d['variant']['recall']:.3f} / {d['variant']['precision']:.3f}",
                                          ci(d["rule_engine"]["auprc"], d["rule_engine"]["lo"], d["rule_engine"]["hi"]), dci(d["variant − rule_engine"]["diff"], d["variant − rule_engine"]["lo"], d["variant − rule_engine"]["hi"])]]
        lab = {"P4/door_A": "Held out: tractor A door camera", "P4/door_B2": "Held out: tractor B door camera", "P4/mevo_A": "Held out: tractor A in-cab camera", "P4/mevo_B": "Held out: tractor B in-cab camera", "P2/A": "Trained on A, scored on B", "P2/B": "Trained on B, scored on A"}
        for k, r in A6["held_out"].items():
            rows.append([lab[k], ci(r["variant"]["auprc"], r["variant"]["lo"], r["variant"]["hi"]), f3(r["variant"]["auroc"]), f"{r['variant']['recall']:.3f} / {r['variant']['precision']:.3f}", ci(r["rule_engine"]["auprc"], r["rule_engine"]["lo"], r["rule_engine"]["hi"]),
                         dci(r["variant − rule_engine"]["diff"], r["variant − rule_engine"]["lo"], r["variant − rule_engine"]["hi"])])
        T["rulevar"] = table("Sixth amendment (exploratory, post hoc): rule-engine variant that also fires on the contact alert", "rulevar",
                             ["Set", "Variant PR-AUC [95 % CI]", "Variant AUROC", "Variant recall / precision", "Rule engine PR-AUC [95 % CI]", "Variant − rule engine"], rows, spec="lccccc", size="\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
                             note=f"Variant: a frame alerts if the highest alert (facing away) or the 'fewer than three contacts' medium alert fires on the primary person; unit score as Eq. (7), threshold 0.5; definition fixed before running, no tuning. Same units as the rule engine's predictions; held-out sets scored once. AUROC by direction in the development pool: egress {d['auroc_egress']['variant']:.3f} (rule engine {d['auroc_egress']['rule_engine']:.3f}), ingress {d['auroc_ingress']['variant']:.3f} (rule engine {d['auroc_ingress']['rule_engine']:.3f}).")
    order = load_order()
    relabel = lambda txt, key: re.sub(r"\\label\{[^}]*\}", "\\\\label{" + key + "}", txt.replace("\\ref{S-", "\\ref{"), count=1)
    T = {k: relabel(v, k) for k, v in T.items()}
    minus = lambda x: re.sub(r"(?<=[\s\[(])-(?=\d)", "$-$", x)                                 # typographic minus in table cells
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [k for k in order["tables"] if k not in T]
    body = []
    for k in order["tables"]:
        if k in T:
            tex = americanize(resolve(minus(T[k]), order))
            (OUT / f"table_{number(k, order)}.tex").write_text(tex, encoding="utf-8")
            body.append(tex)
    captions = [f"Figure {number(k, order)} ({FIG[k][0].replace('.pdf', '')}): {americanize(resolve(FIG[k][2], order))}" for k in order["figures"] if k in FIG]
    (OUT / "figure_captions.txt").write_text("\n\n".join(captions) + "\n", encoding="utf-8")
    doc = ("\\documentclass[10pt]{article}\n\\usepackage[letterpaper,margin=0.55in]{geometry}\n\\usepackage[T1]{fontenc}\\usepackage[utf8]{inputenc}"
           "\\usepackage{booktabs,array}\\usepackage{caption}\\usepackage{amsmath}\n\\captionsetup{font=small,labelfont=bf}\n"
           "\\renewcommand{\\thetable}{S\\arabic{table}}\n\\begin{document}\n" + "\n".join(body) + "\n\\end{document}\n")
    (OUT / "supplementary_tables.tex").write_text(doc, encoding="utf-8")
    print(f"wrote {len(body)} supplementary tables to {OUT}; missing tables: {missing}")


if __name__ == "__main__":
    main()
