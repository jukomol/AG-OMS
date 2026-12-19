"""Tables 1-3 of the article and the full in-domain, held-out and deferral tables of the supplement, from the
aggregate results only (``results/paper_metrics.json``). Each table is written as LaTeX (booktabs), CSV and Markdown
to ``outputs/paper/tables/``."""

from __future__ import annotations

import csv
from pathlib import Path

from cabaccess.paper.io import OUT as PAPER_OUT
from cabaccess.paper.io import metrics

SSOT = metrics()
HERE = PAPER_OUT / "tables"
N = SSOT["names"]
CAM = {"door_A": "Tractor A door camera", "door_B2": "Tractor B door camera", "mevo_A": "Tractor A in-cab camera", "mevo_B": "Tractor B in-cab camera"}
SHORT = {"B0": "Rule engine (deterministic, no training)", "B3": "Gradient boosting on summary features", "B2": "Single-task episode Transformer, retrained", "B4": "Temporal encoder with mean pooling",
         "B5": "Temporal model", "B6": "Temporal model with self-supervised pretraining", "B1": "Episode Transformer of the last development stage, as trained",
         "B5_tcn": "Temporal convolution in every fold", "B5_gru": "Gated recurrent unit in every fold", "B5_tr": "Transformer in every fold",
         "abl_mean": "Without attention pooling", "abl_noaux": "Without auxiliary heads", "abl_noeng": "Without rule-engine channels", "abl_pose": "Without contact and rule-engine channels", "abl_nokp": "Without raw keypoint channels",
         "B5_mb_frozen": "Frozen MotionBERT encoder", "B5_mb_ft": "Fine-tuned MotionBERT encoder",
         "A1": "Per-camera normalization", "A2": "Per-camera normalization, pose channels only", "A3": "Camera-mixing augmentation", "A4": "Within-clip normalization",
         "A5": "Pose-only normalization and camera mixing", "A6": "Without quality channels (post hoc)", "A7": "With clipped inputs (post hoc)",
         "kp_only": "Temporal model, keypoint channels only", "B3_kp": "Gradient boosting on keypoint summaries"}


def f3(x):
    return "" if x is None else f"{x:.3f}"


def f2(x):
    return "" if x is None else f"{x:.2f}"


def sgn3(x):
    return ("+" if x > 0 else "") + f"{x:.3f}" if x is not None else ""


def ci(x, lo, hi):
    return f"{x:.3f} [{lo:.3f}, {hi:.3f}]"


def dci(x, lo, hi):
    return f"{sgn3(x)} [{sgn3(lo)}, {sgn3(hi)}]"


def pct(x):
    return f"{100 * x:.1f}"


def tex_num(s: str) -> str:
    """Plain text number strings → LaTeX (minus signs, ±, %, tilde)."""
    return s.replace("−", "$-$").replace("-0.", "$-$0.").replace("[-", "[$-$").replace(", -", ", $-$").replace("±", "$\\pm$").replace("%", "\\%").replace("~", "$\\sim$").replace("≥", "$\\geq$").replace("≤", "$\\leq$").replace("κ", "$\\kappa$").replace("α", "$\\alpha$").replace("θ", "$\\theta$").replace("→", "$\\rightarrow$").replace("×", "$\\times$").replace("°", "$^{\\circ}$").replace("Δ", "$\\Delta$")


def tex_cell(s: str) -> str:
    s = tex_num(s)
    return s.replace("&", "\\&").replace("_", "\\_")


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


# ============================================================================= Table 1 =================================
def table1():
    d, r, p = SSOT["dataset"], SSOT["reliability"], SSOT["perception"]
    cont = p["contact"]["per_camera_dev_ge3"]
    fix = d["fixed_test_set"]
    RV = SSOT["analyses"]; AC = RV["study_facts"]; A1 = RV["amendment3"]["descriptives"]["A1"]; R2 = RV["amendment3"]["rater_agreement"]; MP = RV["checks"]["multi_person"]; K5 = RV["amendment3"]["descriptives"]["A5"]["dev"]
    rows_a = [
        ["Recording", f"one day, {d['recording_window_start']}–{d['recording_window_end']}, inside a machine shed at ENREEC; two production tractors (A, B); uncoached, repeated entries and exits"],
        ["Operators", f"{AC['operators']} volunteers ({AC['operators_men']} male, {AC['operators_women']} female), aged {AC['operator_age_min']}–{AC['operator_age_max']}, from novice to experienced farmers, of varied height and body shape; per-unit identity only as two appearance groups"],
        ["Door camera (each tractor)", f"{AC['door_camera_model']} dual-lens panoramic camera, {d['door_camera']['resolution']} pixels, ~{d['door_camera']['field_of_view_deg']}° field of view, mounted at the door"],
        ["In-cab camera (each tractor)", f"{AC['incab_camera_model']}, {d['incab_camera']['field_of_view_deg']}° field of view, facing the door; on tractor B, railings visible in the view but removed by the sequence-consensus mask step"],
        ["Footage", f"{d['footage_hours']} h summed across the {d['sequences']} camera sequences, decimated to {d['frames_per_second']} frames/s; {d['sessions']} per-camera recording sessions; {d['frames']:,} frames, {d['frames_with_person']:,} with a detected person"],
        ["Units", f"{d['clips']:,} clips of {d['clip_seconds']} s ({d['clip_frames']} frames) labelled by the rater (the first author) at the riskiest moment of the person on the access path + {d['episodes']} whole climbs (median {d['episode_median_seconds']} s) labelled by the same rater on an episode dashboard = {d['units']:,} units, {d['high']} high risk ({pct(d['high_share'])} %)"],
        ["People in view", f"{MP['multi_person_units']:,} of {MP['core_units']:,} units have two or more people in view in some frame; labels follow the person on the access path and the rule engine follows one primary track per unit"],
        ["Events", f"{A1['units_with_climb_event']} units belong to {A1['distinct_climb_events_with_a_unit']} distinct physical climbs ({A1['distinct_high_risk_climb_events']} with a high-risk unit); all units fall into {A1['overlap_groups_core']} groups of time-overlapping units"],
    ]
    cams = [("door_A", "yes"), ("door_B2", "yes"), ("mevo_A", "yes"), ("mevo_B", "none (removed)")]
    rows_b = []
    for cam, masks in cams:
        pc = d["per_camera"][cam]
        rows_b.append([CAM[cam], f"{pc['units']:,}", f"{pc['high']}", pct(pc["high_share"]), f2(cont[cam]), f2(K5[cam]["kappa"]), masks])
    pc = d["per_camera"]["door_B1"]
    rows_b.append(["Second door-camera position, tractor B", f"{pc['units']}", f"{pc['high']}", pct(pc["high_share"]), f"{f2(cont['door_B1'])} ({K5['door_B1']['n']} frames)", "—", "yes"])
    rows_b.append(["All units", f"{d['units']:,}", f"{d['high']}", pct(d["high_share"]), f2(p["contact"]["dev_ge3_agreement"]), f2(K5["all"]["kappa"]), ""])
    rep = SSOT["analyses"]["repeats"]["agreement"]["all_46"]; pre = R2["overlap_pre_reveal"]
    rows_c = [
        ["Same rater, climb dashboard (first save) vs clip-derived label", f"{pre['n']} climbs", f"{f2(pre['binary_kappa'])} [{f2(pre['binary_kappa_ci95_cluster_bootstrap'][0])}, {f2(pre['binary_kappa_ci95_cluster_bootstrap'][1])}]", f2(pre["pabak"]), f2(pre["three_level_kappa"])],
        ["Same rater, non-blind single frames vs blind clips", f"{rep['n']} clips", f2(rep["binary_high"]["kappa"]["kappa"]), f2(2 * rep["binary_high"]["agreement"] - 1), f2(rep["three_level"]["kappa"]["kappa"])],
    ]
    note_full = (f"Cohort reconciliation: {d['units']:,} reviewed units = {d['four_camera_units']:,} on the four analysed camera positions ({d['four_camera_high']} high risk) + {d['second_door_position_units']} ({d['second_door_position_high']} high risk) from a short second door-camera position on tractor B, scored in cross-validation and in the cross-tractor hold-out but used only for training in leave-one-camera-out. "
            f"Development pool for block-grouped cross-validation: {d['dev_pool']['units']:,} units ({d['dev_pool']['high']} high risk, {d['dev_pool']['blocks']} cross-camera time blocks, separated by gaps of at least 10 s) = {d['units']:,} − {d['fixed_test_blocks_units']['units']} units ({d['fixed_test_blocks_units']['high']} high risk) inside the time blocks of the session-sharing fixed test set (five test spans of the last development stage) − "
            f"{d['straddlers_excluded']['units']} clips ({d['straddlers_excluded']['high']} high risk) straddling a block boundary. The session-sharing fixed test set = {fix['labelled_climbs']} labelled whole climbs ({fix['high']} high risk) among {fix['episodes']} episodes in those blocks; it shares {len(fix['sessions_shared_with_dev'])} recording sessions and both operator appearance groups with the development pool (leaky, descriptive only). "
            f"Contact agreement: single-view contact estimate vs hand count on the decision three-or-more vs fewer, {p['contact']['dev_frames']} matched development frames (n = " + ", ".join(f"{p['contact']['per_camera_dev_n'][c]}" for c, _ in cams) + f" per camera position above and {p['contact']['per_camera_dev_n']['door_B1']} from the second door position). First reliability row: the rater's first dashboard saves, before the dashboard revealed the rule-engine verdict, the rater's clip-derived label and an earlier model's prediction.")
    note = (f"Contact agreement: single-view contact estimate vs hand count (three or more contacts vs fewer), {p['contact']['dev_frames']} development frames. "
            f"Reliability: all risk labels are one rater's; same-rater agreement across two labelling procedures; 95 % cluster-bootstrap interval over time blocks; the {pre['n']} climbs come from three dashboard queues, not one random sample. "
            f"PABAK: prevalence-adjusted bias-adjusted kappa. Railing masks after consensus: on the tractor B in-cab camera the railings are annotated and detected frame by frame, but no pixel reached the 50 % vote of the sequence-consensus step. Cohort reconciliation and the development pool: Supplementary Section S[seccohort].")
    (HERE / "cohort_note.txt").write_text(note_full, encoding="utf-8")                       # moved to the supplement
    # ---- csv / md (flat)
    header = ["part", "item", "value", "high risk", "high-risk share (%)", "contact agreement", "contact kappa", "railing masks after consensus"]
    flat = [["A. Recording and cameras", a, b, "", "", "", "", ""] for a, b in rows_a]
    flat += [["B. Units per camera position", *row] for row in rows_b]
    flat += [["C. Label reliability", a, f"n = {n}", f"binary kappa {k}", f"PABAK {pb}", f"three-level kappa {k3}", "", ""] for a, n, k, pb, k3 in rows_c]
    flat += [["D. Note", "cohort reconciliation", note, "", "", "", "", ""]]
    write_csv(HERE / "table1_dataset_and_reliability.csv", header, flat)
    md = ["# Table 1. Field data, camera views, unit counts and rater reliability", "", "**A. Recording and cameras**", "", md_table(["Item", "Value"], rows_a), "",
          "**B. Units per camera position**", "", md_table(["Camera position", "Units", "High risk", "High-risk share (%)", "Contact agreement", "Contact κ", "Railing masks after consensus"], rows_b), "",
          "**C. Label reliability: same-rater agreement across two labelling procedures**", "", md_table(["Comparison", "n", "Binary κ", "PABAK", "Three-level κ"], rows_c), "", f"*{note}*", ""]
    (HERE / "table1_dataset_and_reliability.md").write_text("\n".join(md), encoding="utf-8")
    # ---- tex
    L = []
    L.append("\\begin{table*}[t]\n\\centering\\scriptsize\n\\caption{Field data, camera views, unit counts and rater reliability.}\n\\label{tab:data}\n")
    L.append("\\begin{tabular}{@{}p{0.2\\textwidth}p{0.76\\textwidth}@{}}\n\\toprule\n\\multicolumn{2}{@{}l}{\\textbf{A. Recording and cameras}}\\\\\n\\midrule")
    for a, b in rows_a:
        L.append(f"{tex_cell(a)} & {tex_cell(b)}\\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\n\\vspace{3pt}\n")
    L.append("\\begin{tabular}{@{}lrrrccc@{}}\n\\toprule\n\\multicolumn{7}{@{}l}{\\textbf{B. Units per camera position}}\\\\\nCamera position & Units & High risk & High-risk share (\\%) & Contact agreement & Contact $\\kappa$ & \\shortstack{Railing masks\\\\after consensus}\\\\\n\\midrule")
    for row in rows_b:
        L.append(" & ".join(tex_cell(c) for c in row) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\n\\vspace{3pt}\n")
    L.append("\\begin{tabular}{@{}lrccc@{}}\n\\toprule\n\\multicolumn{5}{@{}l}{\\textbf{C. Label reliability: same-rater agreement across two labelling procedures}}\\\\\nComparison & $n$ & Binary $\\kappa$ & PABAK & Three-level $\\kappa$\\\\\n\\midrule")
    for row in rows_c:
        L.append(" & ".join(tex_cell(c) for c in row) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}\n")
    L.append("\\begin{minipage}{0.97\\textwidth}\\vspace{2pt}\\scriptsize " + tex_cell(note) + "\\end{minipage}\n\\end{table*}\n")
    (HERE / "table1_dataset_and_reliability.tex").write_text("\n".join(L), encoding="utf-8")


# ============================================================================= Table 2 =================================
def table2():
    R = SSOT["results_in_domain"]
    S, C, A = R["systems"], R["comparisons"], R["ablations"]
    groups = [
        ("Comparison systems", [("B0", "a7:B0"), ("B3", "B5 − B3"), ("B2", "B5 − B2"), ("B4", "a7:B4")]),
        ("Temporal model and its pretrained variant", [("B5", None), ("B6", "B6 − B5")]),
        ("Temporal model with one encoder family in every fold (exploratory)", [("B5_tcn", "abl:B5_tcn"), ("B5_gru", "abl:B5_gru"), ("B5_tr", "abl:B5_tr")]),
        ("Ablations of the temporal model (exploratory)", [("abl_mean", "abl:abl_mean"), ("abl_noaux", "abl:abl_noaux"), ("abl_noeng", "abl:abl_noeng"), ("abl_pose", "abl:abl_pose"), ("abl_nokp", "abl:abl_nokp")]),
        ("Temporal model with a large pretrained motion encoder (exploratory)", [("B5_mb_frozen", "abl:B5_mb_frozen"), ("B5_mb_ft", "abl:B5_mb_ft")]),
        ("Camera-adaptation variants of the temporal model: in-domain cost", [("A1", "A1 − B5"), ("A2", "A2 − B5"), ("A3", "A3 − B5"), ("A4", "A4 − B5"), ("A5", "A5 − B5"), ("A6", "A6 − B5"), ("A7", "A7 − B5")]),
        ("Keypoint-only baselines (exploratory, post hoc)", [("kp_only", "a9:kp_only"), ("B3_kp", "a9:B3_kp")]),
    ]
    RV = SSOT["analyses"]["amendment3"]; CL = RV["analyses"]["A2_climb_level"]["d1"]; A9 = RV["extra"]["A9"]
    header = ["System", "Area under the precision–recall curve, pooled [95 % CI]", "Whole climbs only: PR-AUC / AUROC", "AUROC (all units)", "Recall / precision / F1 at θ", "Δ vs temporal model [95 % CI]", "p (corrected t)", "Holm p"]
    rows, flat = [], []
    for gname, members in groups:
        rows.append(("group", gname))
        for code, key in members:
            s_ = S[code] if code in S else None
            delta, pct_, holm = "", "", ""
            if key and key.startswith("a7:"):
                v = RV["analyses"]["A7_equivalence"]["d1"][key[3:]]
                delta = dci(v["diff_system_minus_proposed"], v["ci95"][0], v["ci95"][1])
                ctp = SSOT["analyses"]["checks"]["evaluation_checks"]["outside_family"]["corrected_t_outside_family"][f"{key[3:]} − B5"]
                pct_ = f3(ctp["p"]); holm = f"{f3(ctp['holm_p_if_added_to_family'])} (post hoc)"
            elif key and key.startswith("a9:"):
                v = A9[key[3:]]; s_ = {**{k: v["pooled_seed0"][k] for k in ("auprc", "auprc_lo", "auprc_hi", "auroc")}, "recall": v["pooled_seed0"]["high_recall"], "precision": v["pooled_seed0"]["high_precision"],
                                       "f1": v["pooled_seed0"]["high_f1"], "auprc_mean": v["auprc_mean"], "auprc_sd": v["auprc_sd"]}
                delta = dci(v["diff"], v["lo"], v["hi"]); pct_ = f3(v["p_corrected_t"]); holm = "exploratory"
            elif key and key.startswith("abl:"):
                a = A[key[4:]]
                delta = dci(a["diff"], a["lo"], a["hi"]); pct_ = f3(a["p_corrected_t"]); holm = "exploratory"
            elif key:
                c = C[key]
                flip = c["a"] == "B5" and c["b"] == code                                          # one convention: system minus temporal model (tests are two-sided)
                delta = dci(-c["diff"], -c["hi"], -c["lo"]) if flip else dci(c["diff"], c["lo"], c["hi"])
                pct_ = f3(c["p_corrected_t"]) if c["p_corrected_t"] is not None else "n/a"; holm = f3(c["holm_p"]) if c["holm_p"] is not None else "n/a"
            row = [SHORT[code], ci(s_["auprc"], s_["auprc_lo"], s_["auprc_hi"]), f"{f3(CL[code]['auprc'])} / {f3(CL[code]['auroc'])}" if code in CL and CL[code] else "", f3(s_["auroc"]), f"{f3(s_['recall'])} / {f3(s_['precision'])} / {f3(s_['f1'])}", delta, pct_, holm]
            rows.append(("row", row)); flat.append([gname, *row, f"{s_['auprc_mean']:.3f}", f"{s_['auprc_sd']:.3f}"])
    b1 = S["B1"]; cb1 = C["B2 − B1"]
    note = (f"Corrected runs (third amendment: indicator flags unstandardized, searched configuration in every fold, seeded training); the rule engine and gradient boosting do not use the neural input coding and are unchanged. "
            f"Development pool: {R['n_units']:,} units, {R['n_high']} high risk, {R['n_blocks']} cross-camera time blocks separated by gaps of at least 10 s, five folds, three seeds; pooled values of the first seed with {R['bootstrap_resamples']:,}-resample cluster-bootstrap intervals over blocks; whole climbs only: the {CL['B5']['n']} climbs of the pool ({CL['B5']['n_high']} high risk, no-skill level {f3(CL['B5']['no_skill'])}, so their PR-AUC is high by construction; labelled on the dashboard, unlike the clips), post hoc; operating point at the threshold frozen on inner validation for a 0.90 recall target. "
            f"Δ = this system minus the temporal model for every row (rule engine and mean pooling: post hoc paired bootstrap and corrected t-test, Holm-adjusted after adding both contrasts to the family of ten; every other Holm p is adjusted within the family of ten); tests are two-sided; the pre-specified family carries the Nadeau–Bengio corrected resampled t-test and Holm-corrected p, exploratory rows are uncorrected. "
            f"Episode Transformer of the last development stage as trained, on the {b1['n']} development-pool climbs its own folds had predicted: {ci(b1['auprc'], b1['auprc_lo'], b1['auprc_hi'])}; retrained Transformer minus as trained on those climbs {dci(cb1['diff'], cb1['lo'], cb1['hi'])}. Friedman test across the six main systems: p < 0.001 on fold-and-seed values; on the five fold means p = 0.023 and no pair is separable. "
            f"The conformal analysis (Table 3 of the main text; Supplementary Table S[deffull]) uses separate runs of the temporal model trained without the conformal calibration blocks (pooled {f3(SSOT['analyses']['checks']['evaluation_checks']['conformal_models']['conformal_models_without_calibration_blocks']['auprc'])}). "
            f"Original-analysis values for every row except the post hoc keypoint-only baselines: Supplementary Table S[orig]. The Holm family of ten holds the eight pre-specified contrasts with Holm p and the two post hoc input variants; without the latter no pre-specified conclusion changes (smallest raw p 0.290); the comparison with the earlier Transformer as trained (94 climbs) was tested by paired bootstrap only. AUROC: area under the receiver operating characteristic curve (all: all units); CI: confidence interval; θ: threshold frozen on inner validation; F1: harmonic mean of recall and precision.")
    write_csv(HERE / "tableS_in_domain_full.csv", ["group", *header, "mean over folds × seeds", "SD over folds × seeds"], flat)
    md_rows = [[f"**{g}**", *[""] * (len(header) - 1)] if kind == "group" else list(g) for kind, g in rows]
    (HERE / "tableS_in_domain_full.md").write_text("# Table 2. Block-grouped five-fold cross-validation on the development pool (corrected runs): all systems, pre-specified contrasts and ablations\n\n" + md_table(header, md_rows) + f"\n\n*{note}*\n", encoding="utf-8")
    L = ["\\begin{table*}[t]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{2.4pt}\n\\caption{Block-grouped five-fold cross-validation on the development pool (corrected runs): all systems, pre-specified contrasts, ablations and exploratory baselines.}\n\\label{tab:cvfull}\n",
         "\\begin{tabular}{@{}llccclcc@{}}\n\\toprule\nSystem & \\shortstack[l]{Area under the precision--recall\\\\curve, pooled [95\\,\\% CI]} & \\shortstack{Whole climbs:\\\\PR-AUC / AUROC} & \\shortstack{AUROC\\\\(all)} & \\shortstack{Recall / precision /\\\\F1 at $\\theta$} & \\shortstack[l]{$\\Delta$ vs temporal model\\\\{}[95\\,\\% CI]} & \\shortstack{$p$ (corr.\\\\$t$)} & Holm $p$\\\\\n\\midrule"]
    for kind, g in rows:
        if kind == "group":
            L.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{tex_cell(g)}}}}}\\\\")
        else:
            L.append(" & ".join(tex_cell(c) for c in g) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\begin{minipage}{0.98\\textwidth}\\vspace{2pt}\\scriptsize " + tex_cell(note) + "\\end{minipage}\n\\end{table*}\n")
    (HERE / "tableS_in_domain_full.tex").write_text("\n".join(L), encoding="utf-8")


# ============================================================================= Table 3 =================================
def table3():
    Cm, T = SSOT["results_camera"], SSOT["results_tractor"]
    O = SSOT["analyses"]["original_analysis"]; Oc, Ot = O["results_camera"], O["results_tractor"]
    EV = SSOT["analyses"]["amendment3"]["extra"].get("evidence_P2", {})
    cams = ["door_A", "door_B2", "mevo_A", "mevo_B"]
    order_a = ["B0", "B3", "B5", "A1", "A2", "A3", "A4", "A5", "A6", "A7"]
    order_b = ["B0", "B3", "B2", "B5", "B6", "A1", "A2", "A3", "A4", "A6", "A7"]
    hA = ["System", "Held-out: Tractor A door camera", "Held-out: Tractor B door camera", "Held-out: Tractor A in-cab camera", "Held-out: Tractor B in-cab camera"]
    hB = ["System", "Trained on A, scored on B", "Trained on B, scored on A"]
    name = lambda c: "Temporal model (TCN configuration)" if c == "B5" else SHORT[c]
    rows_a = [["No-skill level (prevalence of high risk)"] + [f3(Cm["held_out_cameras"][c]["no_skill"]) for c in cams],
              ["Units (high risk)"] + [f"{Cm['held_out_cameras'][c]['n']} ({Cm['held_out_cameras'][c]['n_high']})" for c in cams],
              ["Temporal model, original analysis"] + [ci(Oc["systems"]["B5"][c]["auprc"], Oc["systems"]["B5"][c]["lo"], Oc["systems"]["B5"][c]["hi"]) for c in cams]]
    for code in order_a:
        rows_a.append([name(code)] + [ci(Cm["systems"][code][c]["auprc"], Cm["systems"][code][c]["lo"], Cm["systems"][code][c]["hi"]) for c in cams])
    keys = ("trainA_scored_on_B", "trainB_scored_on_A")
    rows_b = [["No-skill level (prevalence of high risk)"] + [f3(T[k]["n_high"] / T[k]["n"]) for k in keys],
              ["Units (high risk)"] + [f"{T[k]['n']:,} ({T[k]['n_high']})" for k in keys],
              ["Temporal model, original analysis"] + [ci(Ot[k]["systems"]["B5"]["auprc"], Ot[k]["systems"]["B5"]["lo"], Ot[k]["systems"]["B5"]["hi"]) for k in keys]]
    for code in order_b:
        posthoc_values = SSOT["analyses"]["checks"]["evaluation_checks"]["posthoc_values"]                                     # pre-specified variants scored post hoc
        rows_b.append([name(code)] + [(lambda e: ci(e["auprc"], e["lo"], e["hi"]) if e else "not run")(T[k]["systems"].get(code) or posthoc_values.get(code, {}).get(k)) for k in keys])
    ev = {e["variant"]: e for e in Cm["evidence_rule"]}
    rule_rows = []
    for code in ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]:
        e = ev[code]; part12 = e["gap closed"] and e["no P1 loss"]
        if code in EV and len(EV[code]) == 2:
            dA, dB = EV[code]["trainA"]["diff"], EV[code]["trainB"]["diff"]; holds = dA >= 0 and dB >= 0
            dirtxt = f"{'yes' if holds else 'no'} ({dA:+.3f} / {dB:+.3f})"
        else:
            holds = False; dirtxt = "not scored (failed part 2)" if not part12 else "pending"
        rule_rows.append([SHORT[code], "yes" if e["gap closed"] else "no", "yes" if e["no P1 loss"] else "no", dirtxt, "met (letter only; intervals include 0)" if (part12 and holds) else "not met"])
    tb = T["trainA_scored_on_B"]["comparisons"]["B5 − B3"]; tb2 = T["trainB_scored_on_A"]["comparisons"]["B5 − B3"]
    note = ("Corrected runs (third amendment: indicator flags unstandardized), re-scored once under the third amendment; the row ‘Temporal model, original analysis’ gives the one-time result of the pre-specified analysis. Pooled areas under the precision–recall curve of the first seed with 95 % cluster-bootstrap intervals over the held-out set's time blocks "
            "(time blocks per held-out set: " + ", ".join(f"{v['blocks']}" for v in SSOT['analyses']['checks']['heldout_blocks'].values()) + " for the four cameras in column order and the two tractor directions; with so few blocks, differences whose intervals are wider than about 0.15 are too imprecise to compare; held-out results with hyper-parameters searched on each split's own training data (fourth amendment): Supplementary Table S[a4]). "
            f"Temporal model (TCN configuration): the temporal-convolution encoder with the first fold's searched hyper-parameters, without inner family selection (the other two families: Supplementary Table S[fam]); leave-one-camera-out trains on every other camera position, including the 13 units of the second door position of tractor B. "
            f"Gradient boosting minus temporal model: {dci(-tb['diff'], -tb['hi'], -tb['lo'])} (A→B), {dci(-tb2['diff'], -tb2['hi'], -tb2['lo'])} (B→A). "
            f"C: part 1 = the held-out in-cab camera of tractor B scores within the gradient-boosting interval, part 2 = no in-domain loss (the 95 % interval of variant minus temporal model in Supplementary Table S[cvfull] reaches zero or above), part 3 = variant minus temporal model ≥ 0 on both cross-tractor directions (seed 0); under the corrected coding the temporal model itself passes part 1 and part 3 is met by any non-negative difference on one seed, so the rule no longer separates the variants and no input-coding variant is recommended. Session-sharing fixed test set: supplement.")
    write_csv(HERE / "tableS_heldout_full.csv", ["block", "system", "col1", "col2", "col3", "col4"], [["A. Leave-one-camera-out: " + " | ".join(hA[1:]), *([""] * 5)]] + [["A", *r] for r in rows_a] + [["B. Cross-tractor hold-out: " + " | ".join(hB[1:]), *([""] * 5)]] + [["B", *r, "", ""] for r in rows_b] + [["C. Evidence rule: gap closed | no in-domain loss | direction holds (A→B / B→A) | rule", *([""] * 5)]] + [["C", *r] for r in rule_rows])
    md = ["# Table 3. Generalization to an unseen camera position and an unseen tractor (corrected runs, with the original one-time result of the temporal model)", "", "**A. Leave-one-camera-out**", "", md_table(hA, rows_a), "", "**B. Cross-tractor hold-out**", "", md_table(hB, rows_b), "",
          "**C. Pre-specified evidence rule for the camera-adaptation variants (corrected coding)**", "", md_table(["Variant", "Gap on Tractor B in-cab camera closed", "No in-domain loss", "Direction holds on both cross-tractor hold-outs (Δ vs temporal model, A→B / B→A)", "Rule"], rule_rows), "", f"*{note}*", ""]
    (HERE / "tableS_heldout_full.md").write_text("\n".join(md), encoding="utf-8")
    L = ["\\begin{table*}[t]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{4pt}\n\\caption{Generalization to a held-out camera position (leave-one-camera-out) and a held-out tractor (cross-tractor hold-out, both directions): corrected runs, with the original one-time result of the temporal model.}\n\\label{tab:oodfull}\n",
         "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n\\multicolumn{5}{@{}l}{\\textbf{A. Leave-one-camera-out: held-out camera position}}\\\\\nSystem & Tractor A door camera & Tractor B door camera & Tractor A in-cab camera & Tractor B in-cab camera\\\\\n\\midrule"]
    for r in rows_a:
        L.append(" & ".join(tex_cell(c) for c in r) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\n\\vspace{3pt}\n\\begin{tabular}{@{}lcc@{}}\n\\toprule\n\\multicolumn{3}{@{}l}{\\textbf{B. Cross-tractor hold-out}}\\\\\nSystem & Trained on A, scored on B & Trained on B, scored on A\\\\\n\\midrule")
    for r in rows_b:
        L.append(" & ".join(tex_cell(c) for c in r) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\begin{minipage}{0.98\\textwidth}\\vspace{2pt}\\scriptsize " + tex_cell(note.split(" C: part 1")[0] + " Session-sharing fixed test set: Supplementary Table S[fixed].") + "\\end{minipage}\n\\end{table*}\n")
    (HERE / "tableS_heldout_full.tex").write_text("\n".join(L), encoding="utf-8")
    LC = ["\\begin{table*}[t]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{4pt}\n\\caption{Pre-specified evidence rule for the camera-adaptation variants (corrected coding).}\n\\label{tab:rule}\n",
          "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nVariant & \\shortstack{Gap on Tractor B\\\\in-cab camera closed} & \\shortstack{No in-domain\\\\loss} & \\shortstack{Direction holds on both\\\\cross-tractor hold-outs\\\\($\\Delta$ vs temporal model, A$\\to$B / B$\\to$A)} & Rule\\\\\n\\midrule"]
    for r in rule_rows:
        LC.append(" & ".join(tex_cell(c) for c in r) + "\\\\")
    LC.append("\\bottomrule\n\\end{tabular}\n\\begin{minipage}{0.98\\textwidth}\\vspace{2pt}\\scriptsize " + tex_cell("Pre-specified evidence rule (amendment 1) applied under the corrected coding. Part" + note.split(" C: part")[1].split(" Session-sharing")[0]) + "\\end{minipage}\n\\end{table*}\n")
    (HERE / "tableS_evidence_rule.tex").write_text("\n".join(LC), encoding="utf-8")


# ============================================================================= Table 4 =================================
def table4():
    D = SSOT["analyses"]["amendment3"]["analyses"]["D6_conformal"]; Od = SSOT["analyses"]["deferral"]
    cols = ("coverage_marginal", "coverage_high", "coverage_low", "single_label_rate", "error_among_issued")
    hA = ["Analysis", "Conformal calibration set", "Sets", "Coverage, all units", "Coverage, high-risk units", "Coverage, low-risk units", "Single-label rate", "Error among issued verdicts"]
    rows_a = []
    for m in Od["matched"]:
        if abs(m["target_coverage"] - 0.90) < 1e-9:
            c, t_, h = m["conformal"], m["confidence_frozen_theta"], m["confidence_0.5_boundary"]
            rows_a.append(["Original, about 0.90 of units given a verdict", "other folds' out-of-fold predictions", f"marginal, α = {f2(m['conformal_alpha'])}", "—", "—", "—", f3(c["coverage"]), f3(c["error_among_issued"])])
            rows_a.append(["", "", "confidence rule, frozen threshold", "—", "—", "—", f3(t_["coverage"]), f3(t_["error_among_issued"])])
            rows_a.append(["", "", "confidence rule, 0.5 boundary", "—", "—", "—", f3(h["coverage"]), f3(h["error_among_issued"])])
    for k, lab in (("alpha_0.10_marginal", "marginal"), ("alpha_0.10_mondrian", "class-conditional")):
        v = D["in_domain"][k]
        rows_a.append(["Corrected, nominal 0.90" if lab == "marginal" else "", "conformal calibration blocks" if lab == "marginal" else "", lab, *[f3(v[c]) for c in cols]])
    ND = SSOT["analyses"]["checks"]["evaluation_checks"]["per_protocol"]                                          # no-deferral reference
    for bkey, blab in (("boundary_0.5", "no deferral, 0.5 boundary"), ("frozen_threshold", "no deferral, frozen threshold")):
        rows_a.append(["Corrected, every unit gets a verdict" if bkey == "boundary_0.5" else "", "", blab, "—", "—", "—", "1.000", f3(ND["in_domain"][bkey]["error"])])
    hB = ["Held-out set", "Units", "Sets", "Coverage, all units", "Coverage, high-risk units", "Coverage, low-risk units", "Single-label rate", "Error among issued verdicts"]
    names = {"door_A": "Tractor A door camera", "door_B2": "Tractor B door camera", "mevo_A": "Tractor A in-cab camera", "mevo_B": "Tractor B in-cab camera", "trainA": "Trained on A, scored on B", "trainB": "Trained on B, scored on A"}
    rows_b = []
    for scope in ("leave_one_camera_out", "cross_tractor"):
        for key in D[scope]["alpha_0.10_marginal"]:
            for k, lab in (("alpha_0.10_marginal", "marginal"), ("alpha_0.10_mondrian", "class-conditional")):
                v = D[scope][k][key]
                rows_b.append([names[key] if lab == "marginal" else "", f"{v['n']:,}" if lab == "marginal" else "", lab, *[f3(v[c]) for c in cols]])
            nd = ND[scope][key]["boundary_0.5"]
            rows_b.append(["", "", "no deferral, 0.5 boundary", "—", "—", "—", "1.000", f3(nd["error"])])
    note = ("Temporal model, first seed. Original: the pre-specified analysis, which calibrated fold k on the other folds' out-of-fold predictions (models trained on data that include fold k), compared with confidence-threshold deferral when about 90 % of units receive a verdict (the original analysis called this share “coverage”; it is the single-label rate here, and set coverage was not computed); conformal verdicts amount to a 0.5 boundary, so the fair comparison is the 0.5-boundary row. "
            "Corrected (post hoc): conformal calibration blocks (at least 15 % of each training part and at least 30 high-risk units; 203 to 401 units, 16 % to 28 %) take no part in training, early stopping, temperature calibration or threshold (the hyper-parameters had been searched earlier on data that included them), and model k's scores on them give the quantiles; class-conditional (Mondrian) sets use separate quantiles for the two classes; error level 0.10; empty and double sets defer. "
            "No deferral: the same conformal-analysis models (trained without the conformal calibration blocks; pooled PR-AUC " + f3(SSOT["analyses"]["checks"]["evaluation_checks"]["conformal_models"]["conformal_models_without_calibration_blocks"]["auprc"]) + " against " + f3(SSOT["results_in_domain"]["systems"]["B5"]["auprc"]) + " for the Table 2 model) give every unit a verdict (high-risk recall in-domain " + f3(ND["in_domain"]["boundary_0.5"]["high_recall"]) + " at the 0.5 boundary and " + f3(ND["in_domain"]["frozen_threshold"]["high_recall"]) + " at the frozen threshold). "
            "Held-out sets: conformal calibration blocks drawn from the training cameras or tractor, except for the model trained on tractor B, whose eligible blocks held only 13 units and no high-risk unit, so its inner-validation set (also used for early stopping, temperature calibration and threshold) served as conformal calibration set; temporal model (TCN configuration). "
            "Held-out PR-AUC of these conformal-analysis models (in brackets: the held-out models of Supplementary Table S[oodfull]): " + "; ".join(f"{names[k]} {f3(v['conformal_analysis_model']['auprc'])} ({f3(v['table3_model']['auprc'])})" for scope in ("leave_one_camera_out", "cross_tractor") for k, v in SSOT["analyses"]["checks"]["conformal_heldout"][scope].items()) + ".")
    write_csv(HERE / "tableS_deferral_full.csv", ["part", *hB[1:]], [["A: " + " | ".join(hA)] + [""] * 7] + [["A", *r[1:]] for r in rows_a] + [["B: " + " | ".join(hB)] + [""] * 7] + [["B", *r[1:]] for r in rows_b])
    md = ["# Table 4. Verdict deferral: the original comparison and the corrected conformal analysis", "", "**A. Development pool (in-domain)**", "", md_table(hA, rows_a), "", "**B. Held-out sets (corrected, nominal 0.90)**", "", md_table(hB, rows_b), "", f"*{note}*", ""]
    (HERE / "tableS_deferral_full.md").write_text("\n".join(md), encoding="utf-8")
    L = ["\\begin{table*}[t]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\caption{Verdict deferral: the original comparison and the corrected conformal analysis with conformal calibration blocks, with no-deferral references.}\n\\label{tab:deffull}\n",
         "\\begin{tabular}{@{}lllccccc@{}}\n\\toprule\n\\multicolumn{8}{@{}l}{\\textbf{A. Development pool (in-domain)}}\\\\\nAnalysis & \\shortstack[l]{Conformal\\\\calibration set} & Sets & \\shortstack{Coverage,\\\\all units} & \\shortstack{Coverage,\\\\high risk} & \\shortstack{Coverage,\\\\low risk} & \\shortstack{Single-label\\\\rate} & \\shortstack{Error among\\\\issued verdicts}\\\\\n\\midrule"]
    for r in rows_a:
        L.append(" & ".join(tex_cell(c) for c in r) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\n\\vspace{3pt}\n\\begin{tabular}{@{}lrlccccc@{}}\n\\toprule\n\\multicolumn{8}{@{}l}{\\textbf{B. Held-out sets (corrected, nominal 0.90)}}\\\\\nHeld-out set & Units & Sets & \\shortstack{Coverage,\\\\all units} & \\shortstack{Coverage,\\\\high risk} & \\shortstack{Coverage,\\\\low risk} & \\shortstack{Single-label\\\\rate} & \\shortstack{Error among\\\\issued verdicts}\\\\\n\\midrule")
    for r in rows_b:
        L.append(" & ".join(tex_cell(c) for c in r) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\begin{minipage}{0.98\\textwidth}\\vspace{2pt}\\scriptsize " + tex_cell(note) + "\\end{minipage}\n\\end{table*}\n")
    (HERE / "tableS_deferral_full.tex").write_text("\n".join(L), encoding="utf-8")


# ============================================================================= main Table 2 ===============================
MAIN6 = {"B0": "Rule engine", "B3": "Gradient boosting", "B2": "Episode Transformer, retrained", "B4": "Mean-pooling encoder", "B5": "Temporal model", "B6": "Pretrained variant"}


def table2_main():
    """Six main systems: pooled PR-AUC with interval, AUROC, whole-climb PR-AUC against the frozen and the clip-derived
    climb reference, difference from the temporal model, corrected t-test and Holm p. Full table: supplement."""
    R = SSOT["results_in_domain"]; S_, C = R["systems"], R["comparisons"]
    RV = SSOT["analyses"]; A7 = RV["amendment3"]["analyses"]["A7_equivalence"]["d1"]; CT = RV["checks"]["evaluation_checks"]["outside_family"]["corrected_t_outside_family"]
    CS = RV["checks"]["climb_sensitivity"]
    sysname = {"B0": "rule engine", "B3": "gradient boosting", "B2": "retrained episode Transformer", "B4": "mean pooling", "B5": "temporal model", "B6": "pretrained variant"}
    climb = {(r["reference"], r["system"]): r for r in CS if r["scope"] == "whole climbs"}
    key = {"B3": "B5 − B3", "B2": "B5 − B2", "B6": "B6 − B5"}
    rows = []
    for code, lab in MAIN6.items():
        s_ = S_[code]; fz, cd = climb[("frozen", sysname[code])], climb[("clip_derived", sysname[code])]
        if code in ("B0", "B4"):
            v = A7[code]; delta = dci(v["diff_system_minus_proposed"], v["ci95"][0], v["ci95"][1]); ct = CT[f"{code} − B5"]
            pt, holm = f3(ct["p"]), f"{f3(ct['holm_p_if_added_to_family'])}*"
        elif code == "B5":
            delta, pt, holm = "—", "—", "—"
        else:
            c = C[key[code]]; flip = c["a"] == "B5" and c["b"] == code
            delta = dci(-c["diff"], -c["hi"], -c["lo"]) if flip else dci(c["diff"], c["lo"], c["hi"])
            pt, holm = f3(c["p_corrected_t"]), f3(c["holm_p"])
        rows.append([lab, ci(s_["auprc"], s_["auprc_lo"], s_["auprc_hi"]), f3(s_["auroc"]), f"{f3(fz['auprc'])} [{f3(cd['auprc'])}]", delta, pt, holm])
    n_cd = climb[("clip_derived", "temporal model")]
    note = (f"Development pool, {R['n_units']:,} units ({R['n_high']} high risk, {R['n_blocks']} time blocks), five block-grouped folds, corrected runs; pooled values of the first seed with 95 % cluster-bootstrap intervals over blocks. "
            f"Climbs (post hoc): PR-AUC on the {n_cd['n']} whole climbs of the pool against the frozen dashboard reference ({climb[('frozen', 'temporal model')]['n_high']} high risk) and, in brackets, against the label derived from the rater's clips where one exists ({RV['checks']['climb_reference']['counts']['with_clip_derived']} of {n_cd['n']} climbs; dashboard label otherwise; {n_cd['n_high']} high risk). "
            f"Δ: system minus temporal model; p: Nadeau–Bengio corrected t-test, with the Holm-adjusted p within the pre-specified family in brackets (*post hoc contrasts added to the family). All systems and ablations: Supplementary Table S[cvfull].")
    (HERE / "table2_main_in_domain.md").write_text("# Table 2\n\n" + md_table(["System", "PR-AUC pooled [95 % CI]", "AUROC", "Whole climbs PR-AUC: frozen [clip-derived]", "Δ vs temporal model [95 % CI]", "p (corrected t)", "Holm p"], rows) + f"\n\n*{note}*\n", encoding="utf-8")
    write_csv(HERE / "table2_main_in_domain.csv", ["System", "PR-AUC pooled [95 % CI]", "AUROC", "Whole climbs PR-AUC: frozen / clip-derived", "Δ vs temporal model [95 % CI]", "p (corrected t)", "Holm p"], rows)
    L = ["\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\caption{In-domain cross-validation of the six main systems (area under the precision--recall curve, PR-AUC).}\n\\label{tab:cv}\n",
         "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}m{1.48cm}ccccc@{}}\n\\toprule\nSystem & \\shortstack{PR-AUC\\\\{}[95\\,\\% CI]} & AUROC & \\shortstack{Climbs:\\\\frozen\\\\{}[clip]} & \\shortstack{$\\Delta$\\\\{}[95\\,\\% CI]} & \\shortstack{$p$\\\\{}[Holm $p$]}\\\\\n\\midrule"]
    for r in rows:
        r2 = r[:5] + [f"{r[5]} [{r[6]}]" if r[5] != "—" else "—"]
        L.append(" & ".join((lambda t: "\\shortstack{" + t.replace(" [", "\\\\{}[", 1) + "}" if " [" in t else t)(tex_cell(c)) for c in r2) + "\\\\[1pt]")
    L.append("\\bottomrule\n\\end{tabular}\n\\par\\vspace{2pt}{\\scriptsize " + tex_cell(note) + "}\n\\end{table}\n")
    (HERE / "table2_main_in_domain.tex").write_text("\n".join(L), encoding="utf-8")


# ============================================================================= main Table 3 ===============================
def table3_main():
    """Compact deferral table: in-domain rows (marginal, class-conditional, no deferral at 0.5 and at the frozen
    threshold, one original-analysis row); held-out block with high-risk coverage and error. Full table: supplement."""
    D = SSOT["analyses"]["amendment3"]["analyses"]["D6_conformal"]; Od = SSOT["analyses"]["deferral"]; ND = SSOT["analyses"]["checks"]["evaluation_checks"]["per_protocol"]
    m = [x for x in Od["matched"] if abs(x["target_coverage"] - 0.90) < 1e-9][0]
    mar, mon = D["in_domain"]["alpha_0.10_marginal"], D["in_domain"]["alpha_0.10_mondrian"]
    rows_a = [["Original: marginal set", "—", "—", f3(m["conformal"]["coverage"]), f3(m["conformal"]["error_among_issued"])],
              ["Corrected: marginal set", f3(mar["coverage_marginal"]), f3(mar["coverage_high"]), f3(mar["single_label_rate"]), f3(mar["error_among_issued"])],
              ["Corrected: class-conditional set", f3(mon["coverage_marginal"]), f3(mon["coverage_high"]), f3(mon["single_label_rate"]), f3(mon["error_among_issued"])],
              ["No deferral, 0.5 boundary", "—", "—", "1.000", f3(ND["in_domain"]["boundary_0.5"]["error"])],
              ["No deferral, frozen threshold", "—", "—", "1.000", f3(ND["in_domain"]["frozen_threshold"]["error"])]]
    names = {"door_A": "Tractor A, door", "door_B2": "Tractor B, door", "mevo_A": "Tractor A, in-cab", "mevo_B": "Tractor B, in-cab", "trainA": "Trained on A, on B", "trainB": "Trained on B, on A"}
    rows_b = []
    for scope in ("leave_one_camera_out", "cross_tractor"):
        for k in D[scope]["alpha_0.10_marginal"]:
            a_, b_ = D[scope]["alpha_0.10_marginal"][k], D[scope]["alpha_0.10_mondrian"][k]
            rows_b.append([names[k], f"{a_['n']:,}", f"{f3(a_['coverage_high'])} / {f3(b_['coverage_high'])}", f"{f3(a_['error_among_issued'])} / {f3(b_['error_among_issued'])}", f3(ND[scope][k]["boundary_0.5"]["error"])])
    note = (f"Temporal model, first seed, nominal coverage 0.90 (original: α = {f2(m['conformal_alpha'])}, set so that about 0.90 of units receive a verdict). Original: the pre-specified analysis calibrated fold k on the other folds' out-of-fold predictions; corrected (post hoc): conformal calibration blocks held out of training. "
            "Class-conditional: separate quantiles per class. Error: among issued verdicts (empty and double sets defer). Held-out models: TCN configuration; the model trained on B used its inner-validation set for calibration. Full table: Supplementary Table S[deffull].")
    (HERE / "table3_main_deferral.md").write_text("# Table 3\n\n**A. Development pool**\n\n" + md_table(["Analysis", "Coverage, all", "Coverage, high risk", "Single-label rate", "Error"], rows_a) + "\n\n**B. Held-out sets (marginal / class-conditional)**\n\n" + md_table(["Held-out set", "Units", "Coverage, high risk", "Error", "Error, no deferral (0.5)"], rows_b) + f"\n\n*{note}*\n", encoding="utf-8")
    write_csv(HERE / "table3_main_deferral.csv", ["part", "row", "c1", "c2", "c3", "c4"], [["A", *r] for r in rows_a] + [["B", *r] for r in rows_b])
    L = ["\\begin{table*}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\caption{Verdict deferral: in-domain coverage and error, and high-risk coverage on the held-out sets.}\n\\label{tab:deferral}\n",
         "\\begin{minipage}[t]{0.47\\textwidth}\\centering\n\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n\\multicolumn{5}{@{}l}{\\textbf{A. Development pool}}\\\\\nAnalysis & \\shortstack{Coverage,\\\\all} & \\shortstack{Coverage,\\\\high risk} & \\shortstack{Single-label\\\\rate} & Error\\\\\n\\midrule"]
    for r in rows_a:
        L.append(" & ".join(tex_cell(c) for c in r) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}\\end{minipage}\\hfill\n\\begin{minipage}[t]{0.5\\textwidth}\\centering\n\\begin{tabular}{@{}lrccc@{}}\n\\toprule\n\\multicolumn{5}{@{}l}{\\textbf{B. Held-out sets (marginal / class-conditional)}}\\\\\nHeld-out set & Units & \\shortstack{Coverage,\\\\high risk} & Error & \\shortstack{Error, no\\\\deferral (0.5)}\\\\\n\\midrule")
    for r in rows_b:
        L.append(" & ".join(tex_cell(c) for c in r) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}\\end{minipage}\n\\par\\vspace{2pt}{\\scriptsize " + tex_cell(note) + "}\n\\end{table*}\n")
    (HERE / "table3_main_deferral.tex").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    table1(); table2(); table3(); table4(); table2_main(); table3_main()
    from cabaccess.paper.numbering import resolve
    from cabaccess.paper.spelling import americanize
    for f in sorted(list(HERE.glob("table*.*")) + [HERE / "cohort_note.txt"]):
        if f.suffix in (".tex", ".md", ".csv", ".txt"):
            f.write_text(americanize(resolve(f.read_text(encoding="utf-8"))), encoding="utf-8")
    print(f"wrote {len(list(HERE.glob('table*')))} table files to {HERE}")


if __name__ == "__main__":
    main()
