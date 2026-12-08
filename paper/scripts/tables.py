"""Generate the LaTeX tables (booktabs) into paper/tables/. Every number is computed from data/*.csv and data/analysis/*.csv
(stat-tests.csv is produced by stat_tests.py; c4-label-free-selection.csv and cross-leakage*.csv by experiments/scripts).

Common conventions (stated in the captions):
 - mean ± std (sample standard deviation, ddof=1) over n seeds, in %, 1 decimal; by-fruit split unless stated otherwise.
   Updated 2026-12-06 (C1): n = 10 (seeds 0–9) for the configurations in SEEDS10, n = 3 (seeds 0–2) for the rest.
 - Checkpoint selected by source-val (no target labels). Oracle-lite only in appendix table A3 (and a separate column in the C2 table).
 - ↑/↓: significant difference from the reference row (per-image test, cluster bootstrap, paired over the shared seeds,
   Holm over all comparisons in stat-tests.csv, p<0.05).
 - †k: k/n seeds whose source-val checkpoint lies in the LP phase of LP-FT (step ≤ 1500, backbone not yet updated).
Three kinds of target data are kept apart: no target images (T1–T3, A1) / UNLABELLED target images (T4, A2, A7) /
target LABELS (table5, the "target labels" part of table6); they are never mixed in the same ranking table.
New tables on 2026-12-06: table5 (C2), table6 (C3), table7 + A10 (C8 FruitNet), table8 (main test family, 10 seeds),
A8 (C4), A9 (B1/B2). T3 adds C5 (RRC 0.08–1); T4/A2/A7/A5 add C6 (SAR, SHOT).
LaTeX requirements: booktabs, longtable (for the appendix), amsmath.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy import stats

from common import (BB_NAME, CONFIGS4, DATA, OUT, ANALYSIS, correct_per_image, fmt, load_results, write_table,
                   image_order)

D = load_results()
SV = D[D.selection == "source-val"]
KD = pd.read_csv(ANALYSIS / "stat-tests.csv")
METHOD_NAMES = {"ERM": "ERM", "ColorJitter": "ColorJitter", "WB-emulator": "WB emulator", "AugMix-JSD": "AugMix + JSD",
          "BG-Places+geom": "BG-Places + geom", "MixStyle": "MixStyle", "AmpMix-Places": "AmpMix (Places)",
          "BG-Places-only": "BG-Places only", "geom-only": "geom only", "ERM-RRC0.08": "ERM + RRC(0.08--1)"}
CFG_NAME = {("CNXT", "FT"): "ConvNeXt-T FT", ("CNXT", "LP-FT"): "ConvNeXt-T LP-FT",
          ("R50", "FT"): "ResNet-50 FT", ("R50", "LP-FT"): "ResNet-50 LP-FT"}
RNG_SEED = 2026


def group(method, bb, ft, split="by-fruit", setting=None, sel="source-val", family_exclude=None):
    x = D[(D.method == method) & (D.bb == bb) & (D.finetune == ft) & (D.split == split) & (D.selection == sel)]
    if setting is not None:
        x = x[x.setting == setting]
    if family_exclude is not None:
        x = x[x.family != family_exclude]
    if len(x):
        assert sorted(x.seed) in ([0, 1, 2], list(range(10))), (method, bb, ft, split, setting, sel, sorted(x.seed))
    return x


# Configurations with 10 seeds (C1). check_seeds() checks them against the data so that the caption text cannot drift from the numbers.
SEEDS10 = ({(m, bb, ft) for m in ("ERM", "BG-Places+geom") for bb, ft in CONFIGS4}
             | {(m, bb, "LP-FT") for m in ("LMMD", "BG-Places+geom+LMMD") for bb in ("CNXT", "R50")}
             | {(m, "CNXT", ft) for m in ("BG-Places-only", "geom-only") for ft in ("FT", "LP-FT")})


def check_seeds():
    x = SV[(SV.split == "by-fruit") & (SV.family != "tta") & (SV.family != "foundation")]
    n = x.groupby(["method", "bb", "finetune"]).seed.nunique()
    ten_seeds = set(n[n == 10].index)
    assert ten_seeds == SEEDS10, ten_seeds ^ SEEDS10
    assert set(n.unique()) <= {3, 10}, n.unique()
    print(f"  configurations with 10 seeds: {len(ten_seeds)} (matches SEEDS10); the remaining configurations have 3 seeds")


def cell(x, col, pct=True, nd=1, bold=False):
    if len(x) == 0:
        return "--"
    k = 100 if pct else 1
    if len(x) == 1:
        v = f"{x[col].iloc[0] * k:.{0 if (not pct and col == 'target_n_collapsed') else nd}f}"
        return (r"\textbf{" + v + "}") if bold else v
    return fmt(x[col].mean() * k, x[col].std(ddof=1) * k, nd, bold)


def test_mark(A, B, bb, ft, setting="na"):
    r = KD[(KD.A == A) & (KD.B == B) & (KD.bb == bb) & (KD.finetune == ft) & (KD.setting_A == setting)]
    if len(r) == 0:
        return ""
    assert len(r) == 1
    k = r.iloc[0].concl_img
    return {"+": r"$^{\uparrow}$", "-": r"$^{\downarrow}$"}.get(k, "")


def lp_mark(x):
    k = int(x.lp_phase_pick.sum()) if len(x) else 0
    return rf"$^{{\dagger{k}}}$" if k else ""


def is_max(vals, v):
    vv = [round(a, 1) for a in vals if not np.isnan(a)]
    return (not np.isnan(v)) and len(vv) > 0 and round(v, 1) == max(vv)


def minus(x):
    return x.replace("-", "$-$")


def method_name(m):
    if m in METHOD_NAMES:
        return METHOD_NAMES[m]
    return (m.replace("ERM-bnfrozen", "ERM, BN frozen").replace("ERM-lr1e-5", "ERM, lr 1e-5")
            .replace("BG-Places+geom", "BG+geom").replace("+", " + "))


N_KD = len(KD)
SEED_TXT = (r"$n{=}10$ seeds (0--9) for ERM and BG-Places + geom in the four by-fruit settings, for BG-Places only and "
            r"geom only on ConvNeXt-T, and (where present) for the LMMD rows; $n{=}3$ seeds (0--2) for all other rows")
CAPTION_NOTE = (r"Mean$\pm$std over seeds (\%): " + SEED_TXT + r". Checkpoints selected on source validation (no target "
             r"labels). $^{\uparrow}$/$^{\downarrow}$: significantly higher/lower than the reference row (image-level paired "
             r"cluster bootstrap on the 27{,}084 Fruit-262 test images, paired on the seeds both rows share, Holm-corrected "
             r"over " + str(N_KD) + r" comparisons, $p<0.05$; seed-level tests in Table~\ref{tab:app-tests}). "
             r"$^{\dagger k}$: in $k$ of the $n$ seeds the selected LP-FT checkpoint lies in the linear-probing phase.")


# ---------------- T1 ----------------
def table1():
    rows = []
    cfgs = [("R50", "FT", "ERM", "FT"), ("R50", "LP", "ERM", "LP"), ("R50", "LP-FT", "ERM", "LP-FT"),
           ("R50", "FT", "ERM-bnfrozen", "FT, BN frozen$^{a}$"), ("R50", "FT", "ERM-lr1e-5", "FT, lr $10^{-5}$$^{a}$"),
           ("CNXT", "FT", "ERM", "FT"), ("CNXT", "LP", "ERM", "LP"), ("CNXT", "LP-FT", "ERM", "LP-FT"),
           ("DeiT", "FT", "ERM", "FT"), ("DeiT", "LP", "ERM", "LP"), ("DeiT", "LP-FT", "ERM", "LP-FT")]
    tbl = []
    for bb, ft, m, name in cfgs:
        k = group(m, bb, ft, "by-fruit")
        g = group(m, bb, ft, "orig")
        k = k.assign(gap=k.source_acc - k.target_top1)
        g = g.assign(gap=g.source_acc - g.target_top1)
        tbl.append((bb, name, k, g))
    best_k = max(x[2].target_top1.mean() * 100 for x in tbl)
    best_kc = max(x[2].target_clean_top1.mean() * 100 for x in tbl)
    best_g = max(x[3].target_top1.mean() * 100 for x in tbl)
    prev = None
    for bb, name, k, g in tbl:
        if prev is not None and bb != prev:
            rows.append(r"\midrule")
        bb_name = BB_NAME[bb] if bb != prev else ""
        prev = bb
        rows.append(" & ".join([
            bb_name, name, str(len(k)),
            cell(k, "source_acc"), cell(k, "target_top1", bold=is_max([best_k], k.target_top1.mean() * 100)) + lp_mark(k),
            cell(k, "target_clean_top1", bold=is_max([best_kc], k.target_clean_top1.mean() * 100)),
            cell(k, "gap"), cell(k, "target_n_collapsed", pct=False),
            cell(g, "source_acc"), cell(g, "target_top1", bold=is_max([best_g], g.target_top1.mean() * 100)) + lp_mark(g),
            cell(g, "gap")]) + r" \\")
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{Studio-to-wild gap of ERM (E1). Src: top-1 on the Fruits-360 test split of the same protocol; F262: top-1 on the
Fruit-262 test set (27{,}084 images, 54 shared species); Clean: top-1 on the manually verified clean subset (2{,}156 images);
Gap = Src $-$ F262 (computed per seed); \#Coll: species (of 54) with F262 accuracy $<5\%$; $n$: seeds of the by-fruit
rows (all original-split rows have $n{=}3$).
By-fruit = our leakage-controlled split; Orig = the original Fruits-360 Training/Test split, whose test frames are
interleaved with training frames of the same videos. Mean$\pm$std over $n$ seeds (\%); checkpoints selected on source
validation. $^{\dagger k}$: in $k$ of the $n$ seeds the selected LP-FT checkpoint lies in the linear-probing phase.
$^{a}$E1b ablation of the ResNet-50 FT collapse. Best F262/Clean per split in bold.}
\label{tab:gap}
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llc ccccc ccc}
\toprule
 & & & \multicolumn{5}{c}{By-fruit split (ours)} & \multicolumn{3}{c}{Original split} \\
\cmidrule(lr){4-8}\cmidrule(lr){9-11}
Backbone & Protocol & $n$ & Src & F262 & Clean & Gap & \#Coll & Src & F262 & Gap \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table("table1-domain-gap.tex", tex)


# ---------------- T2 ----------------
def table2():
    method_group = [("Baseline", ["ERM"]), ("Colour / illumination", ["ColorJitter", "WB-emulator", "AugMix-JSD"]),
               ("Background / geometry", ["BG-Places+geom"]), ("Style / Fourier", ["MixStyle", "AmpMix-Places"])]
    all_on = [m for _, ms_ in method_group for m in ms_]
    best = {}
    for bb, ft in CONFIGS4:
        best[(bb, ft, "t")] = [group(m, bb, ft).target_top1.mean() * 100 for m in all_on]
        best[(bb, ft, "c")] = [group(m, bb, ft).target_clean_top1.mean() * 100 for m in all_on]
    rows = []
    for group_name, ms_ in method_group:
        rows.append(rf"\multicolumn{{10}}{{l}}{{\emph{{{group_name}}}}} \\")
        for m in ms_:
            cells = [METHOD_NAMES[m]]
            ratios = []
            for bb, ft in CONFIGS4:
                x = group(m, bb, ft)
                e = group("ERM", bb, ft)
                ratios.append(x.train_gpu_hours.mean() / e.train_gpu_hours.mean())
                cells.append(cell(x, "target_top1", bold=is_max(best[(bb, ft, "t")], x.target_top1.mean() * 100))
                          + (test_mark(m, "ERM", bb, ft) if m != "ERM" else "") + lp_mark(x))
                cells.append(cell(x, "target_clean_top1", bold=is_max(best[(bb, ft, "c")], x.target_clean_top1.mean() * 100)))
            cells.append(f"{np.mean(ratios):.1f}$\\times$")
            rows.append(" & ".join(cells) + r" \\")
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{Fixes that use no target-domain images (E5), by-fruit split. F262: top-1 on Fruit-262 test (27{,}084 images);
Clean: top-1 on the verified clean subset (2{,}156 images). Cost: training GPU-hours relative to ERM, averaged over the
four backbone/protocol settings (includes on-the-fly augmentation). """ + CAPTION_NOTE + r""" Reference row for
$^{\uparrow}$/$^{\downarrow}$: ERM with the same backbone, protocol and seed (for 3-seed rows the test uses ERM seeds
0--2, whereas the ERM row shows the 10-seed mean). Best per column in bold (means over different seed sets).}
\label{tab:fixes}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l cc cc cc cc c}
\toprule
 & \multicolumn{2}{c}{ConvNeXt-T FT} & \multicolumn{2}{c}{ConvNeXt-T LP-FT} & \multicolumn{2}{c}{ResNet-50 FT} & \multicolumn{2}{c}{ResNet-50 LP-FT} & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Method & F262 & Clean & F262 & Clean & F262 & Clean & F262 & Clean & Cost \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table("table2-fixes-no-target.tex", tex)


# ---------------- T3 ----------------
def table3():
    ms_ = ["ERM", "ERM-RRC0.08", "BG-Places-only", "geom-only", "BG-Places+geom"]
    name = {"ERM": "ERM (RRC area 0.7--1; no BG, no geom)", "ERM-RRC0.08": "ERM + strong RRC (area 0.08--1)$^{b}$",
           "BG-Places-only": "+ BG-Places only", "geom-only": "+ geom only", "BG-Places+geom": "+ BG-Places + geom"}
    rows = []
    for m in ms_:
        cells = [name[m]]
        for bb, ft in CONFIGS4:
            x = group(m, bb, ft)
            vals = [group(mm, bb, ft).target_top1.mean() * 100 for mm in ms_]
            star = ""
            if m == "BG-Places+geom":
                k1 = KD[(KD.A == m) & (KD.B == "BG-Places-only") & (KD.bb == bb) & (KD.finetune == ft)].concl_img.iloc[0]
                k2 = KD[(KD.A == m) & (KD.B == "geom-only") & (KD.bb == bb) & (KD.finetune == ft)].concl_img.iloc[0]
                k3 = KD[(KD.A == m) & (KD.B == "ERM-RRC0.08") & (KD.bb == bb) & (KD.finetune == ft)].concl_img.iloc[0]
                star = (r"$^{\star}$" if (k1 == "+" and k2 == "+") else "") + (r"$^{\diamond}$" if k3 == "+" else "")
            cells.append(cell(x, "target_top1", bold=is_max(vals, x.target_top1.mean() * 100))
                      + (test_mark(m, "ERM", bb, ft) if m != "ERM" else "") + star + lp_mark(x))
            cells.append(cell(x, "target_n_collapsed", pct=False))
        rows.append(" & ".join(cells) + r" \\")
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{Background/geometry ablation (E7a + E5 + C5), no target images. BG-Places only: fruit pasted on a Places365
background at its original position and scale; geom only: 1--3 rescaled, shifted, flipped copies of the fruit on a white
background; BG-Places + geom: both. $^{b}$Stronger generic geometric baseline: ERM with RandomResizedCrop area range
0.08--1 (torchvision default) instead of 0.7--1, $n{=}3$. F262: Fruit-262 top-1; \#Coll: species with accuracy $<5\%$
(of 54). """ + CAPTION_NOTE + r""" Reference row for $^{\uparrow}$/$^{\downarrow}$: ERM. $^{\star}$: BG-Places + geom is
significantly better than \emph{both} single-component variants; $^{\diamond}$: BG-Places + geom is significantly better
than ERM + strong RRC. Best per column in bold.}
\label{tab:ablation}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l cc cc cc cc}
\toprule
 & \multicolumn{2}{c}{ConvNeXt-T FT} & \multicolumn{2}{c}{ConvNeXt-T LP-FT} & \multicolumn{2}{c}{ResNet-50 FT} & \multicolumn{2}{c}{ResNet-50 LP-FT} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Training data & F262 & \#Coll & F262 & \#Coll & F262 & \#Coll & F262 & \#Coll \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table("table3-ablation-bg-geom.tex", tex)


# ---------------- T4 ----------------
def t4_row(setting):
    """(label, method, setting used for filtering, reference method for ↑↓)"""
    R = [("sec", "Source-only checkpoints (reference; no target data)"),
         ("ERM", "ERM", None, None), ("BG+geom", "BG-Places+geom", None, None),
         ("sec", f"Test-time adaptation ({'inductive' if setting == 'inductive' else 'online'})")]
    for base, base_label in (("ERM", "ERM"), ("BG-Places+geom", "BG+geom")):
        for t in ("BN-adapt", "Tent", "SAR", "T3A"):
            R.append((f"{base_label} + {t}", f"{base}+{t}", setting, base))
    R.append(("sec", "Unsupervised DA (LP-FT only; adapts on the unlabeled \\texttt{adapt} split)"))
    R += [("ERM + DANN", "DANN", "inductive", "ERM"), ("ERM + LMMD", "LMMD", "inductive", "ERM"),
          ("BG+geom + DANN", "BG-Places+geom+DANN", "inductive", "BG-Places+geom"),
          ("BG+geom + LMMD", "BG-Places+geom+LMMD", "inductive", "BG-Places+geom")]
    if setting == "inductive":
        R.append(("sec", "Source-free DA (SHOT, inductive; LP-FT checkpoints only)"))
        R += [("ERM + SHOT", "ERM+SHOT", "inductive", "ERM"), ("BG+geom + SHOT", "BG-Places+geom+SHOT", "inductive",
                                                                  "BG-Places+geom")]
    R.append(("sec", f"UDA + T3A ({'inductive' if setting == 'inductive' else 'online'})"))
    for u, label in (("DANN", "ERM + DANN"), ("LMMD", "ERM + LMMD"), ("BG-Places+geom+DANN", "BG+geom + DANN"),
                  ("BG-Places+geom+LMMD", "BG+geom + LMMD")):
        R.append((f"{label} + T3A", f"{u}+T3A", setting, u))
    return R


def table4(setting="inductive", file_name="table4-unlabeled-target.tex", label="tab:target"):
    R = t4_row(setting)
    rows_data = []
    for r in R:
        if r[0] == "sec":
            continue
        name, m, st, ref = r
        rows_data.append([group(m, bb, ft, setting=st, family_exclude=("tta" if st is None else None)) for bb, ft in CONFIGS4])
    rows = []
    i = 0
    for r in R:
        if r[0] == "sec":
            rows.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{r[1]}}}}} \\")
            continue
        name, m, st, ref = r
        cells = [name]
        for j, (bb, ft) in enumerate(CONFIGS4):
            x = rows_data[i][j]
            if len(x) == 0:
                cells.append("--")
                continue
            vals = [rd[j].target_top1.mean() * 100 if len(rd[j]) else np.nan for rd in rows_data]
            mark = test_mark(m, ref, bb, ft, st if st else "na") if ref else ""
            cells.append(cell(x, "target_top1", bold=is_max(vals, x.target_top1.mean() * 100)) + mark + lp_mark(x))
        rows.append(" & ".join(cells) + r" \\")
        i += 1
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{Methods that use \emph{unlabeled} Fruit-262 images (E6, E7b, C6), reported separately from Tables~\ref{tab:fixes}
and~\ref{tab:ablation}. Fruit-262 test top-1. TTA is """ + (
        "inductive: adapted on the unlabeled \\texttt{adapt} split (21{,}661 images), then frozen for testing"
        if setting == "inductive" else "online: adapted on the unlabeled test stream itself while predicting it") + r""".
UDA uses unlabeled \texttt{adapt} images during training; SHOT adapts a trained source checkpoint on the unlabeled
\texttt{adapt} images without source data. SAR and SHOT were not evaluated by their authors on ConvNeXt-T, BN-ResNet-50 or
a bare linear head; our configuration follows their papers otherwise (Appendix). ``--'': not run (BN-adapt needs
BatchNorm, i.e.\ ResNet-50 only; UDA and SHOT were run with LP-FT only). All TTA, SAR, SHOT and DANN rows and the
UDA+T3A rows have $n{=}3$ seeds; their reference checkpoints are the seeds 0--2 of the rows above. """ + CAPTION_NOTE + r"""
Reference for $^{\uparrow}$/$^{\downarrow}$: the checkpoint the row is built on (TTA/T3A/SHOT rows: the same checkpoint
without adaptation; UDA rows: the same augmentation without the UDA loss). Best per column in bold.}
\label{""" + label + r"""}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l cccc}
\toprule
Method & ConvNeXt-T FT & ConvNeXt-T LP-FT & ResNet-50 FT & ResNet-50 LP-FT \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table(file_name, tex)


# ---------------- Appendix ----------------
COLS_FULL = [("source_acc", True, "Src"), ("target_top1", True, "F262"), ("target_macro_acc", True, "Macro"),
          ("target_worst5_acc", True, "Worst-5"), ("target_n_collapsed", False, "\\#Coll"), ("target_ece", True, "ECE"),
          ("target_clean_top1", True, "Clean")]


def longtable(file_name, caption, label, header, rows, ncol, colspec):
    tex = (r"% Generated automatically by paper/scripts/tables.py; do not edit by hand" + "\n"
           r"{\footnotesize\setlength{\tabcolsep}{3pt}" + "\n"
           rf"\begin{{longtable}}{{{colspec}}}" + "\n"
           rf"\caption{{{caption}}}\label{{{label}}}\\" + "\n"
           r"\toprule" + "\n" + header + r" \\" + "\n" r"\midrule" + "\n" r"\endfirsthead" + "\n"
           r"\toprule" + "\n" + header + r" \\" + "\n" r"\midrule" + "\n" r"\endhead" + "\n"
           r"\bottomrule" + "\n" r"\endfoot" + "\n"
           + "\n".join(rows) + "\n" r"\end{longtable}}" + "\n")
    write_table(file_name, tex)


def app_full():
    # A1: no target images used
    rows = []
    order = ["ERM", "ERM-bnfrozen", "ERM-lr1e-5", "ERM-RRC0.08", "ColorJitter", "WB-emulator", "AugMix-JSD",
              "BG-Places+geom", "MixStyle", "AmpMix-Places", "BG-Places-only", "geom-only"]
    x = SV[(SV.split == "by-fruit") & (SV.family.isin(["erm", "erm-ablation", "color-light", "background", "style-fourier",
                                                       "geometry-baseline"]))]
    for bb in ("CNXT", "R50", "DeiT"):
        for ft in ("FT", "LP", "LP-FT"):
            sub = x[(x.bb == bb) & (x.finetune == ft)]
            if len(sub) == 0:
                continue
            for m in order:
                gg = sub[sub.method == m]
                if len(gg) == 0:
                    continue
                assert len(gg) in (3, 10)
                rows.append(" & ".join([BB_NAME[bb], ft, method_name(m), str(len(gg))]
                                       + [cell(gg, c, pct=p) + (lp_mark(gg) if c == "target_top1" else "") for c, p, _ in COLS_FULL]) + r" \\")
            rows.append(r"\midrule")
    rows = rows[:-1]
    header = "Backbone & Prot. & Method & $n$ & " + " & ".join(t for *_, t in COLS_FULL)
    longtable("appendix-a1-full-no-target.tex",
              r"All metrics, methods without target images (by-fruit split, source-val selection, mean$\pm$std over $n$ "
              r"seeds). Src: Fruits-360 test top-1; F262: Fruit-262 test top-1; Macro: class-balanced accuracy; Worst-5: mean "
              r"of the five worst species; \#Coll: species with accuracy $<5\%$; ECE: 15-bin expected calibration error (\%) on "
              r"Fruit-262 test; Clean: top-1 on the 2{,}156-image clean subset. ERM + RRC(0.08--1): ERM with RandomResizedCrop "
              r"area 0.08--1 (C5). $^{\dagger k}$: $k$/$n$ seeds selected in the LP phase.",
              "tab:app-full-src", header, rows, 11, "lllc ccccccc")
    # A2: unlabelled target images used
    y = SV[SV.family.isin(["tta", "uda"])].copy()
    rows = []
    for bb in ("CNXT", "R50"):
        for ft in ("FT", "LP-FT"):
            sub = y[(y.bb == bb) & (y.finetune == ft)]
            for (m, st), gg in sub.groupby(["method", "setting"], sort=True):
                assert len(gg) in (3, 10)
                rows.append(" & ".join([BB_NAME[bb], ft, m.replace("BG-Places+geom", "BG+geom").replace("+", " + "),
                                        {"inductive": "ind.", "transductive": "online"}[st], str(len(gg))]
                                       + [cell(gg, c, pct=p) + (lp_mark(gg) if c == "target_top1" else "") for c, p, _ in COLS_FULL]) + r" \\")
            rows.append(r"\midrule")
    rows = rows[:-1]
    header = "Backbone & Prot. & Method & Set. & $n$ & " + " & ".join(t for *_, t in COLS_FULL)
    longtable("appendix-a2-full-unlabeled-target.tex",
              r"All metrics, methods using \emph{unlabeled} Fruit-262 images (TTA incl.\ SAR, UDA, SHOT, UDA+T3A; by-fruit "
              r"split; source-val selection of the underlying checkpoint; mean$\pm$std over $n$ seeds). Set.: ind.\ = adapted on "
              r"the \texttt{adapt} split; online = adapted on the test stream while predicting it. Columns as in "
              r"Table~\ref{tab:app-full-src}.",
              "tab:app-full-tgt", header, rows, 12, "llllc ccccccc")


def app_oracle():
    x = D[(D.split == "by-fruit") & (~D.family.isin(["tta", "target-labeled", "foundation"]))]
    rows = []
    order = ["ERM", "ERM-bnfrozen", "ERM-lr1e-5", "ERM-RRC0.08", "ColorJitter", "WB-emulator", "AugMix-JSD",
              "BG-Places+geom", "MixStyle", "AmpMix-Places", "BG-Places-only", "geom-only", "DANN", "LMMD",
              "BG-Places+geom+DANN", "BG-Places+geom+LMMD"]
    for bb in ("CNXT", "R50", "DeiT"):
        for ft in ("FT", "LP", "LP-FT"):
            sub = x[(x.bb == bb) & (x.finetune == ft)]
            if len(sub) == 0:
                continue
            for m in order:
                a = sub[(sub.method == m) & (sub.selection == "source-val")].sort_values("seed")
                b = sub[(sub.method == m) & (sub.selection == "oracle-lite")].sort_values("seed")
                if len(a) == 0:
                    continue
                assert len(a) == len(b) and len(a) in (3, 10) and list(a.seed) == list(b.seed)
                dlt = pd.DataFrame({"v": b.target_top1.to_numpy() - a.target_top1.to_numpy()})
                n_diff = int((a.picked_step.to_numpy() != b.picked_step.to_numpy()).sum())
                rows.append(" & ".join([BB_NAME[bb], ft, method_name(m), str(len(a)),
                                        cell(a, "target_top1") + lp_mark(a), cell(b, "target_top1") + lp_mark(b), minus(cell(dlt, "v")),
                                        cell(a, "target_clean_top1"), cell(b, "target_clean_top1"), f"{n_diff}/{len(a)}"]) + r" \\")
            rows.append(r"\midrule")
    rows = rows[:-1]
    header = (r"Backbone & Prot. & Method & $n$ & F262 (SV) & F262 (OL) & OL$-$SV & Clean (SV) & Clean (OL) & Diff.\ ckpt")
    longtable("appendix-a3-oracle-lite.tex",
              r"Checkpoint selection: source validation (SV, main protocol) vs.\ \emph{oracle-lite} (OL), which selects among the "
              r"four evaluated checkpoints (steps 750/1500/2250/3000) using the labeled Fruit-262 \texttt{oracle\_val} split "
              r"(5{,}379 images) and therefore uses target labels. Reported on Fruit-262 test (disjoint from \texttt{oracle\_val}) "
              r"and on the clean subset; mean$\pm$std over $n$ seeds. Diff.\ ckpt: seeds where the two criteria pick different "
              r"steps. $^{\dagger k}$: $k$/$n$ seeds selected in the LP phase. UDA rows use unlabeled target images.",
              "tab:app-oracle", header, rows, 10, "lllc cccccc")


def app_decomposition():
    p = pd.read_csv(DATA / "decomposition.csv")
    p["bb"] = p.backbone.map({"resnet50.tv2_in1k": "R50", "convnext_tiny.fb_in1k": "CNXT", "deit_small_patch16_224.fb_in1k": "DeiT"})
    # E2 Shapley recomputed from decomposition.csv: v(S) = top1 with factor set S switched on; v(∅) = image re-pasted on a white background
    F = ["a_bg", "b_color", "c_geom", "d_quality"]
    from itertools import combinations
    from math import factorial
    e2 = p[p.bridge == "E2-forward"]
    sh = []
    for e, g in e2.groupby("exp_id"):
        v = dict(zip(g.factor_set, g.top1))

        def val(S):
            return v["repasted-white"] if not S else v["+".join(f for f in F if f in S)]
        r = {"exp_id": e, "bb": g.bb.iloc[0], "finetune": g.finetune.iloc[0], "orig": v["orig"],
             "white": v["repasted-white"], "all_on": val(set(F))}
        for f in F:
            n_diff = [x for x in F if x != f]
            s = 0.0
            for k in range(4):
                for S in combinations(n_diff, k):
                    w = factorial(k) * factorial(4 - k - 1) / factorial(4)
                    s += w * (val(set(S) | {f}) - val(set(S)))
            r[f] = s
        sh.append(r)
    sh = pd.DataFrame(sh)
    sh.to_csv(ANALYSIS / "e2-shapley-recomputed.csv", index=False)
    orig_sh = pd.read_csv(DATA.parent / "experiments" / "outputs" / "e2" / "shapley.csv")
    m = sh.merge(orig_sh, on="exp_id")
    dev_max = max(abs(m[f] - m[f"shapley_{f}"]).max() for f in F)
    print(f"  E2 Shapley recomputed vs outputs/e2/shapley.csv: max deviation {dev_max:.2e}")
    rows = []
    for bb in ("CNXT", "R50", "DeiT"):
        for ft in ("FT", "LP", "LP-FT"):
            g = sh[(sh.bb == bb) & (sh.finetune == ft)]
            g = g.assign(total=g.all_on - g.white)
            rows.append(" & ".join([BB_NAME[bb], ft, cell(g, "white"), cell(g, "all_on")] + [cell(g, f) for f in F] + [cell(g, "total")]) + r" \\")
    tex_e2 = "\n".join(rows)
    # E3 (by-fruit, full clean subset and mask_ok subset)
    e3 = p[(p.bridge == "E3-backward")]
    L = ["L0-orig", "L1-white-bg", "L2-tight-crop", "L3-100px"]
    rows3 = []
    for sp in ("by-fruit", "orig"):
        for bb in ("CNXT", "R50", "DeiT"):
            for ft in ("FT", "LP", "LP-FT"):
                cells = [sp if (bb, ft) == ("CNXT", "FT") else "", BB_NAME[bb], ft]
                for suf in ("", "|mask_ok"):
                    for lv in L:
                        g = e3[(e3.split == sp) & (e3.bb == bb) & (e3.finetune == ft) & (e3.factor_set == lv + suf)]
                        assert len(g) == 3
                        cells.append(cell(g, "top1"))
                rows3.append(" & ".join(cells) + r" \\")
        rows3.append(r"\midrule")
    rows3 = rows3[:-1]
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{Synthetic decomposition of the gap (E2/E3; ERM models, seeds 0--2; mean$\pm$std over $n{=}3$ seeds; top-1 in \%).
\textbf{(a) E2, forward bridge}: 3{,}240 by-fruit Fruits-360 test images (60/species) re-rendered with four factors switched
on/off (BG: Places365 background; Col: colour/white-balance; Geom: scale, off-centre, 2--3 fruits; Qual: image quality).
White: fruit re-pasted on white (all factors off); All: all four factors on; columns BG--Qual are exact Shapley values of
each factor (in accuracy points, sum = All $-$ White), recomputed from \texttt{decomposition.csv}.
\textbf{(b) E3, backward bridge}: the 2{,}156 clean Fruit-262 images, cumulatively: L0 original; L1 background replaced by
white; L2 tight crop; L3 downsampled to 100\,px; left block all images, right block the 1{,}459 images whose rembg mask
passed the quality check.}
\label{tab:app-decomp}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{ll ccccccc}
\toprule
\multicolumn{9}{l}{\textbf{(a) E2 forward bridge (by-fruit models)}} \\
Backbone & Prot. & White & All & BG & Col & Geom & Qual & All$-$White \\
\midrule
""" + tex_e2 + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{lll cccc cccc}
\toprule
\multicolumn{11}{l}{\textbf{(b) E3 backward bridge}} \\
 & & & \multicolumn{4}{c}{All 2{,}156 images} & \multicolumn{4}{c}{mask\_ok (1{,}459 images)} \\
\cmidrule(lr){4-7}\cmidrule(lr){8-11}
Split & Backbone & Prot. & L0 & L1 & L2 & L3 & L0 & L1 & L2 & L3 \\
\midrule
""" + "\n".join(rows3) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table("appendix-a4-decomposition.tex", tex)


def app_cost():
    ms_ = ["ERM", "ERM-RRC0.08", "ColorJitter", "WB-emulator", "AugMix-JSD", "BG-Places+geom", "MixStyle", "AmpMix-Places",
           "BG-Places-only", "geom-only", "DANN", "LMMD", "BG-Places+geom+DANN", "BG-Places+geom+LMMD"]
    rows = []
    for m in ms_:
        cells = [METHOD_NAMES.get(m, m.replace("BG-Places+geom", "BG+geom").replace("+", " + "))]
        for bb, ft in CONFIGS4:
            x = group(m, bb, ft)
            cells.append((cell(x, "train_gpu_hours", pct=False, nd=3) + f" ({len(x)})") if len(x) else "--")
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{5}{l}{\emph{Test-time / source-free adaptation (adaptation time; online includes prediction)}} \\")
    for t in ("BN-adapt", "Tent", "SAR", "T3A", "SHOT"):
        for st in ("inductive", "transductive"):
            cells = [f"{t} ({'ind.' if st == 'inductive' else 'online'})"]
            has = False
            for bb, ft in CONFIGS4:
                x = SV[(SV.method.isin([f"ERM+{t}", f"BG-Places+geom+{t}"])) & (SV.bb == bb) & (SV.finetune == ft) & (SV.setting == st)]
                has = has or len(x) > 0
                cells.append((cell(x, "train_gpu_hours", pct=False, nd=3) + f" ({len(x)})") if len(x) else "--")
            if has:
                rows.append(" & ".join(cells) + r" \\")
    # inference time per backbone (all E1/E5/E7a/C5 by-fruit source-val rows)
    inf = SV[(SV.split == "by-fruit") & (SV.family.isin(["erm", "color-light", "background", "style-fourier", "geometry-baseline"]))]
    timing = "; ".join(f"{BB_NAME[b]}: {g.infer_ms_per_img.mean():.2f}$\\pm${g.infer_ms_per_img.std(ddof=1):.2f} ms/image (n={len(g)} runs)"
                    for b, g in inf.groupby("bb"))
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table}[t]
\centering
\caption{Compute cost on one RTX~3090: training GPU-hours per run (3{,}000 steps, batch 128; includes on-the-fly
augmentation; UDA adds 128 unlabeled target images per step), mean$\pm$std over runs (number of runs in parentheses).
Adaptation rows pool the ERM and BG+geom checkpoints. Inference (forward pass only, batch evaluation): """ + timing + r""".}
\label{tab:app-cost}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{l cccc}
\toprule
Method & ConvNeXt-T FT & ConvNeXt-T LP-FT & ResNet-50 FT & ResNet-50 LP-FT \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_table("appendix-a5-cost.tex", tex)


def p_text(p):
    if np.isnan(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def cmp_name(r):
    return (r.A + " vs " + r.B).replace("BG-Places+geom", "BG+geom").replace("BG-Places-only", "BG only") \
        .replace("ERM-RRC0.08", "ERM+RRC").replace("+", "+\\allowbreak ")


def app_stat_tests():
    k = KD.copy()
    rows = []
    FAMILY_NAMES = {"E5 vs ERM": "E5 vs ERM", "E7a ablation": "E7a ablation", "C5 RRC": "C5: strong RandomResizedCrop baseline",
              "BG+geom vs runner-up": "BG+geom vs runner-up no-target method (runner-up chosen post hoc by mean top-1)",
              "UDA vs source": "UDA vs source-only", "TTA vs base": "TTA vs base checkpoint",
              "UDA+T3A vs UDA": "UDA+T3A vs UDA", "C6 SAR/SHOT vs base": "C6: SAR / SHOT"}
    for family, g in k.groupby("family", sort=False):
        rows.append(rf"\multicolumn{{11}}{{l}}{{\emph{{{FAMILY_NAMES[family]}}}}} \\")
        for _, r in g.iterrows():
            tta_like = r.family in ("TTA vs base", "UDA+T3A vs UDA", "C6 SAR/SHOT vs base")
            st = "" if (r.setting_A in ("na", "inductive") and not tta_like) else (
                " (online)" if r.setting_A == "transductive" else f" ({r.setting_A[:3]}.)")
            rows.append(" & ".join([cmp_name(r) + st + (r"$^{\S}$" if r.primary else ""), f"{BB_NAME[r.bb]} {r.finetune}",
                                    str(int(r.n_seed)), minus(f"{r.delta_pp:+.1f}"),
                                    minus(f"[{r.ci_lo_pp:+.1f}, {r.ci_hi_pp:+.1f}]"), p_text(r.p_img_holm),
                                    minus(f"[{r.ci2_lo_pp:+.1f}, {r.ci2_hi_pp:+.1f}]"), p_text(r.p_seed_t),
                                    p_text(r.p_seed_t_holm),
                                    f"{int(r.n_seed_same_sign)}/{int(r.n_seed)}",
                                    f"{int(r.mcn_n_seed_sig)}/{int(r.n_seed)}"]) + r" \\")
    header = (r"Comparison (A vs B) & Setting & $n$ & $\Delta$ & CI$_{\text{img}}$ & $p_{\text{img}}^{\text{H}}$ & "
              r"CI$_{\text{2-lev}}$ & $p_{\text{seed}}$ & $p_{\text{seed}}^{\text{H}}$ & Sign & McN.")
    longtable("appendix-a6-stat-tests.tex",
              r"Statistical tests (Fruit-262 test top-1, source-val selection), " + str(N_KD) + r" comparisons. $n$: seeds "
              r"shared by A and B (10 when both arms were run with seeds 0--9, otherwise 3). $\Delta$ (pp): mean over the $n$ "
              r"seeds of acc(A)$-$acc(B). CI$_{\text{img}}$, $p_{\text{img}}^{\text{H}}$: paired bootstrap over images "
              r"(2{,}000 resamples of the 22{,}830 near-duplicate clusters of the 27{,}084 test images), 95\% percentile CI and "
              r"Wald $p$ Holm-corrected over all comparisons; captures test-set sampling error only. CI$_{\text{2-lev}}$: "
              r"two-level bootstrap resampling seeds (paired) \emph{and} image clusters, which also captures training "
              r"variance (coarse for $n{=}3$). $p_{\text{seed}}$: paired $t$-test over the $n$ seeds (df$=n{-}1$), uncorrected; "
              r"$p_{\text{seed}}^{\text{H}}$: Holm-corrected over all comparisons (``--'' if all seed differences are "
              r"identical). Sign: seeds whose difference has the sign of $\Delta$. McN.: seeds with a significant exact McNemar "
              r"test~\citep{mcnemar1947note} after Holm correction over all per-seed tests. $^{\S}$: primary family "
              r"(both arms with 10 seeds; Table~\ref{tab:tests10}).",
              "tab:app-tests", header, rows, 11, "p{4.3cm}l c c c c c c c c c")


# ---------------- table8: main test family (10 seeds) ----------------
def table8():
    k = KD[KD.primary].copy()
    rows = []
    for _, r in k.iterrows():
        rows.append(" & ".join([cmp_name(r).replace(r"\allowbreak ", ""), f"{BB_NAME[r.bb]} {r.finetune}",
                                f"{r.acc_A:.1f}", f"{r.acc_B:.1f}", minus(f"{r.delta_pp:+.1f}"),
                                minus(f"[{r.ci2_lo_pp:+.1f}, {r.ci2_hi_pp:+.1f}]"),
                                f"{int(r.n_seed_same_sign)}/10", p_text(r.p_seed_t_holm_primary),
                                p_text(r.p_seed_wilcoxon_holm_primary), p_text(r.p_2level_holm_primary)]) + r" \\")
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{Primary comparisons with $n{=}10$ training seeds (seeds 0--9; the configurations re-run with seven extra seeds
were fixed before those runs). Fruit-262 test top-1 (\%), source-val selection; A, B: means over the 10 seeds. $\Delta$:
mean paired difference (pp). CI: 95\% two-level bootstrap (seeds and near-duplicate image clusters, 2{,}000 resamples).
Sign: seeds with the sign of $\Delta$. $p$ values are Holm-corrected within this family of """ + str(len(k)) + r"""
comparisons: paired $t$-test over seeds, Wilcoxon signed-rank over seeds (exact; smallest attainable two-sided value
$2/2^{10}$), and the two-level bootstrap (Wald). LMMD rows use unlabeled target images.}
\label{tab:tests10}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{ll cc cc c ccc}
\toprule
Comparison (A vs B) & Setting & A & B & $\Delta$ & 95\% CI & Sign & $p_t^{\text{H}}$ & $p_{W}^{\text{H}}$ & $p_{\text{2-lev}}^{\text{H}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table("table8-stat-tests-10-seeds.tex", tex)


# ---------------- table5: C2, USES TARGET LABELS ----------------
def n_labeled_images(method, bb, ft):
    x = group(method, bb, ft, setting="target-labeled", sel="last")
    n = set()
    for e in x.exp_id:
        j = json.loads((OUT / "c2" / e / "target_labeled_images.json").read_text(encoding="utf-8"))
        n.add(len(j))
    assert len(n) == 1, (method, n)
    return n.pop()


def table5():
    rows = []
    cols = ["source_acc", "target_top1", "target_clean_top1", "target_macro_acc", "target_n_collapsed"]

    def row(name, nlab, x_main, x_ol, sel_caption):
        return " & ".join([name, nlab, str(len(x_main)), sel_caption, cell(x_main, "source_acc"), cell(x_main, "target_top1"),
                           cell(x_ol, "target_top1"), cell(x_main, "target_clean_top1"), cell(x_main, "target_macro_acc"),
                           cell(x_main, "target_n_collapsed", pct=False)]) + r" \\"
    rows.append(r"\multicolumn{10}{l}{\emph{Reference: best methods without target labels (ConvNeXt-T LP-FT)}} \\")
    for name, m in (("ERM (no target data)", "ERM"), ("BG+geom (no target data)", "BG-Places+geom"),
                   ("BG+geom + LMMD (unlabeled target)", "BG-Places+geom+LMMD")):
        rows.append(row(name, "0", group(m, "CNXT", "LP-FT"), group(m, "CNXT", "LP-FT", sel="oracle-lite"), "SV"))
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{10}{l}{\emph{Labeled target images from \texttt{adapt} (upper bound / few-shot reference)}} \\")
    for bb in ("CNXT", "R50"):
        m = "Target-only-full"
        rows.append(row(f"Target only, all \\texttt{{adapt}} ({BB_NAME[bb]} FT)", f"{n_labeled_images(m, bb, 'FT'):,}".replace(",", "{,}"),
                         group(m, bb, "FT", setting="target-labeled", sel="last"),
                         group(m, bb, "FT", setting="target-labeled", sel="oracle-lite"), "last"))
    for k_name, pre in (("Fruits-360 + $k$/species", "Source+target"), ("Target only, $k$/species", "Target-only")):
        for k in (1, 5, 10, 25, 50):
            m = f"{pre}-{k}shot"
            rows.append(row(f"{k_name}, $k{{=}}{k}$", f"{n_labeled_images(m, 'CNXT', 'LP-FT'):,}".replace(",", "{,}"),
                             group(m, "CNXT", "LP-FT", setting="target-labeled", sel="last"),
                             group(m, "CNXT", "LP-FT", setting="target-labeled", sel="oracle-lite"), "last"))
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{\textbf{Reference points that use Fruit-262 \emph{labels}} (C2; not comparable to the label-free methods of
Tables~\ref{tab:fixes}--\ref{tab:target}). Labeled images are drawn per seed from the \texttt{adapt} split (never from
test); ``Fruits-360 + $k$'' mixes each batch half source, half labeled target; ``Target only'' trains on the labeled target
images alone. $k$-shot runs use ConvNeXt-T LP-FT. \#Lab: labeled target images. Sel.: checkpoint used for all columns
except F262 (OL) --- \emph{last} = final step 3{,}000 (no validation labels needed), SV = source validation (reference rows).
F262 (OL): oracle-lite selection on the labeled \texttt{oracle\_val} split. Src: Fruits-360 test top-1; Clean: clean subset;
Macro: class-balanced accuracy; \#Coll: species with accuracy $<5\%$. Mean$\pm$std over $n$ seeds (\%).}
\label{tab:labeled}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l r c c cccccc}
\toprule
Training data & \#Lab & $n$ & Sel. & Src & F262 & F262 (OL) & Clean & Macro & \#Coll \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table("table5-target-label-reference.tex", tex)


# ---------------- table6: C3, foundation models ----------------
def table6():
    f = D[D.exp_id.str.startswith("C3-")].copy()
    assert len(f) == 6

    def lam(m):
        r = re.search(r"λ=([0-9.e+-]+)", m)
        return r.group(1) if r else None

    def name(r):
        bbn = {"CLIP-B16": "CLIP ViT-B/16", "DINOv2-B14": "DINOv2 ViT-B/14"}[r.bb]
        if r.finetune == "zero-shot":
            p = re.search(r"\((P\d)\)", r.method).group(1)
            return f"{bbn} zero-shot, prompt {p}$^{{a}}$"
        tr = "Fruits-360 train" if r.setting == "foundation" else r"labeled \texttt{adapt}"
        return f"{bbn} linear probe on {tr} ($\\lambda{{=}}${lam(r.method)})"
    cols = ["source_acc", "target_top1", "target_macro_acc", "target_worst5_acc", "target_n_collapsed", "target_ece",
           "target_clean_top1"]

    def one_row(t, x):
        return " & ".join([t, str(len(x))] + [cell(x, c, pct=(c != "target_n_collapsed")) for c in cols]) + r" \\"
    rows = [r"\multicolumn{9}{l}{\emph{No target labels (frozen web-pretrained encoders)}} \\"]
    for _, r in f[f.setting == "foundation"].sort_values(["finetune", "exp_id"], ascending=[False, True]).iterrows():
        rows.append(one_row(name(r), f[f.exp_id == r.exp_id]))
    rows.append(r"\multicolumn{9}{l}{\emph{Our ImageNet-1k models, for comparison (ConvNeXt-T LP-FT, source-val)}} \\")
    for t, m in (("ERM (no target data)", "ERM"), ("BG+geom (no target data)", "BG-Places+geom"),
                 ("BG+geom + LMMD (unlabeled target)", "BG-Places+geom+LMMD")):
        rows.append(one_row(t, group(m, "CNXT", "LP-FT")))
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{9}{l}{\emph{Uses Fruit-262 labels (reference only)}} \\")
    for _, r in f[f.setting == "target-labeled"].sort_values("exp_id").iterrows():
        rows.append(one_row(name(r), f[f.exp_id == r.exp_id]))
    rows.append(one_row(r"ConvNeXt-T FT on all labeled \texttt{adapt} (C2, last ckpt)",
                         group("Target-only-full", "CNXT", "FT", setting="target-labeled", sel="last")))
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{Foundation-model baselines (C3), reported separately. \textbf{Caution:} CLIP (400M web image--text pairs) and DINOv2
(LVD-142M, curated by retrieval from web images) were pre-trained on web imagery that may overlap in distribution, and
possibly in individual images, with Fruit-262, whose collection process we could not verify; their Fruit-262 accuracy is
therefore not a clean measure of studio-to-wild transfer and is not directly comparable to our ImageNet-1k-initialised
models. Encoders are frozen; single deterministic run ($n{=}1$). $^{a}$Two prompts fixed before evaluation (P1: ``a photo
of a \{\}.''; P2: ``a photo of \{\}, a type of fruit.''), species names only spell-corrected; both are reported, none
selected. Linear probes: class-balanced multinomial logistic regression, $\lambda$ selected on Fruits-360 validation
(no target data) or, for the label-using rows, on the labeled \texttt{oracle\_val} split. The DINOv2 Fruits-360 probe chose the
largest $\lambda$ of the grid ($10^{-9}$--$10^{-2}$). Src: Fruits-360 by-fruit test top-1; F262: Fruit-262 test top-1;
other columns as in Table~\ref{tab:app-full-src}.}
\label{tab:foundation}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l c ccccccc}
\toprule
Model & $n$ & Src & F262 & Macro & Worst-5 & \#Coll & ECE & Clean \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table("table6-foundation-models.tex", tex)


# ---------------- table7 + A10: C8 FruitNet ----------------
def load_fruitnet():
    f = pd.read_csv(DATA / "fruitnet.csv")
    f["bb"] = f.backbone.map({"resnet50.tv2_in1k": "R50", "convnext_tiny.fb_in1k": "CNXT", "deit_small_patch16_224.fb_in1k": "DeiT"})
    f = f.merge(SV[SV.family != "tta"][["exp_id", "family", "target_top1"]], on="exp_id", how="left", validate="1:1")
    assert f.target_top1.notna().all() and (f.n == 19248).all()
    return f


def table7():
    f = load_fruitnet()
    methods_no_target = ["ERM", "ColorJitter", "WB-emulator", "AugMix-JSD", "BG-Places+geom", "MixStyle", "AmpMix-Places",
                "BG-Places-only", "geom-only"]
    pp_uda = ["DANN", "LMMD", "BG-Places+geom+DANN", "BG-Places+geom+LMMD"]
    cols = [("top1_54", "Top-1$_{54}$"), ("macro_54", "Macro$_{54}$"), ("top1_6cls", "Top-1$_{6}$")]
    cfg = [("CNXT", "LP-FT"), ("R50", "LP-FT")]
    best = {(bb, ft, c): max(f[(f.bb == bb) & (f.finetune == ft) & f.method.isin(methods_no_target)].groupby("method")[c].mean()) * 100
            for bb, ft in cfg for c, _ in cols}
    rows = []
    for title, ds in (("No target images", methods_no_target), ("Unlabeled \\emph{Fruit-262} images (UDA adapted to Fruit-262, not to FruitNet)", pp_uda)):
        rows.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\")
        for m in ds:
            cells = [method_name(m)]
            for bb, ft in cfg:
                x = f[(f.method == m) & (f.bb == bb) & (f.finetune == ft)]
                assert len(x) == 3
                for c, _ in cols:
                    cells.append(cell(x, c, bold=(ds is methods_no_target and is_max([best[(bb, ft, c)]], x[c].mean() * 100))))
            rows.append(" & ".join(cells) + r" \\")
    hdr = " & ".join([c[1] for c in cols] * 2)
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{Second target domain: FruitNet~\citep{meshram2022fruitnet} (C8; inference only, no tuning or selection on
FruitNet). 19{,}248 phone photographs of 6 of our 54 species (apple, banana, guava, lime, orange, pomegranate; the
ambiguous \texttt{Mixed/Lemon} folder, 278 images, is excluded); pomegranate is 7{,}252 images, so class-balanced accuracy is
also reported. Top-1$_{54}$: top-1 with the full 54-way head (as for Fruit-262); Macro$_{54}$: mean over the 6 species of the
54-way per-species accuracy; Top-1$_{6}$: top-1 when the prediction is restricted to the 6 species present. Same
source-val checkpoints as in Tables~\ref{tab:fixes} and~\ref{tab:target}, seeds 0--2 ($n{=}3$; seeds 3--9 were not
evaluated on FruitNet); mean$\pm$std (\%). Best label-free value per column in bold. Full results (all settings, both
macro variants, Good/Bad/Mixed quality folders) in Table~\ref{tab:app-fruitnet}.}
\label{tab:fruitnet}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l ccc ccc}
\toprule
 & \multicolumn{3}{c}{ConvNeXt-T LP-FT} & \multicolumn{3}{c}{ResNet-50 LP-FT} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Method & """ + hdr + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table("table7-fruitnet.tex", tex)
    # A10 full table
    order = methods_no_target + pp_uda
    rows = []
    cot2 = ["top1_54", "top1_6cls", "macro_54", "macro_6cls", "top1_54_good", "top1_54_bad", "top1_54_mixed", "target_top1"]
    for bb in ("CNXT", "R50", "DeiT"):
        for ft in ("FT", "LP", "LP-FT"):
            sub = f[(f.bb == bb) & (f.finetune == ft)]
            if len(sub) == 0:
                continue
            for m in order:
                x = sub[sub.method == m]
                if len(x) == 0:
                    continue
                assert len(x) == 3
                rows.append(" & ".join([BB_NAME[bb], ft, method_name(m)] + [cell(x, c) for c in cot2]) + r" \\")
            rows.append(r"\midrule")
    rows = rows[:-1]
    header = (r"Backbone & Prot. & Method & Top-1$_{54}$ & Top-1$_{6}$ & Macro$_{54}$ & Macro$_{6}$ & Good & Bad & Mixed & F262")
    longtable("appendix-a10-fruitnet-full.tex",
              r"FruitNet (C8), all evaluated checkpoints (by-fruit split, source-val selection, seeds 0--2, mean$\pm$std, "
              r"$n{=}3$). Top-1$_{54}$ / Top-1$_{6}$: top-1 with the 54-way head / restricted to the 6 species present; "
              r"Macro$_{54}$ / Macro$_{6}$: mean over the 6 species of the per-species accuracy under the 54-way / 6-way "
              r"prediction; Good / Bad / Mixed: Top-1$_{54}$ on FruitNet's quality folders; F262: Fruit-262 test top-1 of the same "
              r"checkpoints (seeds 0--2), for reference. DANN/LMMD rows were adapted with unlabeled Fruit-262 images.",
              "tab:app-fruitnet", header, rows, 11, "lll cccccccc")
    # Fruit-262 ↔ FruitNet correlation (run level and configuration level)
    g = f.groupby(["method", "bb", "finetune"])[["top1_54", "macro_54", "top1_6cls", "target_top1"]].mean()
    r1 = stats.spearmanr(f.top1_54, f.target_top1)
    r2 = stats.spearmanr(g.top1_54, g.target_top1)
    print(f"  FruitNet: {len(f)} runs, {len(g)} configurations; Spearman(F262, FruitNet top1_54) run level {r1.statistic:.3f} "
          f"(p={r1.pvalue:.1e}), configuration level {r2.statistic:.3f} (p={r2.pvalue:.1e})")
    # paired comparison over seeds (n=3) for the main pairs → data/analysis/fruitnet-comparison.csv
    comps = []
    for A, Bm, cfgs in (("BG-Places+geom", "ERM", CONFIGS4), ("BG-Places-only", "BG-Places+geom", [("CNXT", "FT"), ("CNXT", "LP-FT")]),
                        ("BG-Places+geom+LMMD", "BG-Places+geom", [("CNXT", "LP-FT"), ("R50", "LP-FT")]),
                        ("BG-Places+geom+DANN", "BG-Places+geom", [("CNXT", "LP-FT"), ("R50", "LP-FT")])):
        for bb, ft in cfgs:
            a = f[(f.method == A) & (f.bb == bb) & (f.finetune == ft)].sort_values("seed")
            b = f[(f.method == Bm) & (f.bb == bb) & (f.finetune == ft)].sort_values("seed")
            assert list(a.seed) == list(b.seed) == [0, 1, 2]
            for c in ("top1_54", "macro_54", "top1_6cls"):
                dl = (a[c].to_numpy() - b[c].to_numpy()) * 100
                comps.append(dict(A=A, B=Bm, bb=bb, finetune=ft, metric=c, delta_pp=dl.mean(), sd_pp=dl.std(ddof=1),
                               n_seed_positive=int((dl > 0).sum()), p_t=stats.ttest_rel(a[c], b[c]).pvalue))
    comps = pd.DataFrame(comps)
    comps.to_csv(ANALYSIS / "fruitnet-comparison.csv", index=False, float_format="%.4f")
    print(comps.round(3).to_string())
    return f


# ---------------- A8: C4, label-free checkpoint selection ----------------
def app_c4():
    c = pd.read_csv(ANALYSIS / "c4-label-free-selection.csv")
    n_label_runs = c[c.family == "target-labeled"].exp_id.nunique()
    c = c[c.family != "target-labeled"].copy()   # C2 uses target labels (and its labelled adapt images overlap the 5,000-image set) → excluded
    c["bb"] = c.backbone.map({"resnet50.tv2_in1k": "R50", "convnext_tiny.fb_in1k": "CNXT"})
    TC = ["source-val", "entropy", "IM", "SND", "last", "oracle-lite"]
    acc = c.pivot_table(index="exp_id", columns="criterion", values="target_top1")[TC] * 100
    step = c.pivot_table(index="exp_id", columns="criterion", values="picked_step")[TC]
    info = c.drop_duplicates("exp_id").set_index("exp_id")[["method", "bb", "finetune", "family", "seed", "oracle_top1_best"]]
    best = info.oracle_top1_best * 100
    n_run = len(acc)
    rng = np.random.default_rng(RNG_SEED)
    B = 10000
    idx = rng.integers(0, n_run, (B, n_run))
    total = []
    for t in TC:
        loss = best - acc[t]
        dlt = (acc[t] - acc["source-val"]).to_numpy()
        bt = dlt[idx].mean(1)
        p_w = stats.wilcoxon(acc[t], acc["source-val"]).pvalue if (t != "source-val" and np.any(dlt != 0)) else np.nan
        total.append(dict(criterion=t, n=n_run, top1=acc[t].mean(), loss_mean=loss.mean(), loss_median=loss.median(),
                         loss_max=loss.max(), n_loss_gt5=int((loss > 5).sum()), match_OL=(step[t] == step["oracle-lite"]).mean() * 100,
                         match_SV=(step[t] == step["source-val"]).mean() * 100, delta_SV=dlt.mean(),
                         ci_lo=np.percentile(bt, 2.5), ci_hi=np.percentile(bt, 97.5), p_wilcoxon=p_w,
                         n_better_SV=int((dlt > 0).sum()), n_worse_SV=int((dlt < 0).sum())))
    total = pd.DataFrame(total)
    ok = total.p_wilcoxon.notna()
    from stat_tests import holm
    total.loc[ok, "p_wilcoxon_holm"] = holm(total.loc[ok, "p_wilcoxon"].to_numpy())
    total.to_csv(ANALYSIS / "c4-summary.csv", index=False, float_format="%.5g")
    # per group
    a2 = acc.join(info)
    a2["best"] = best
    g = a2.groupby(["method", "bb", "finetune"])
    group_rows = []
    for (m, bb, ft), x in g:
        group_rows.append(dict(method=m, bb=bb, finetune=ft, n=len(x), **{t: x[t].mean() for t in TC + ["best"]},
                              seeds=",".join(map(str, sorted(x.seed)))))
    group_df = pd.DataFrame(group_rows)
    group_df.to_csv(ANALYSIS / "c4-by-config.csv", index=False, float_format="%.4f")
    gb = a2.groupby(["bb", "finetune"])
    bbft = pd.DataFrame([dict(bb=bb, finetune=ft, n=len(x), **{t: x[t].mean() for t in TC + ["best"]},
                              **{f"match_OL_{t}": (step.loc[x.index, t] == step.loc[x.index, "oracle-lite"]).mean() * 100
                                 for t in TC[:5]})
                         for (bb, ft), x in gb])
    bbft.to_csv(ANALYSIS / "c4-by-backbone.csv", index=False, float_format="%.3f")
    print(bbft.round(2).to_string())
    aug_name = {"source-val": "Source val (main)", "entropy": "Entropy (min)", "IM": "Inf.\\ maximisation (min)",
              "SND": "SND (max)", "last": "Last checkpoint", "oracle-lite": "Oracle-lite (target labels)"}
    rows = []
    for _, r in total.iterrows():
        rows.append(" & ".join([aug_name[r.criterion], f"{r.top1:.2f}", f"{r.loss_mean:.2f}", f"{r.loss_median:.2f}", f"{r.loss_max:.1f}",
                                str(r.n_loss_gt5), f"{r.match_OL:.0f}",
                                "--" if r.criterion == "source-val" else minus(f"{r.delta_SV:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]"),
                                "--" if r.criterion == "source-val" else f"{r.n_better_SV}/{r.n_worse_SV}",
                                "--" if np.isnan(r.p_wilcoxon) else p_text(r.p_wilcoxon_holm)]) + r" \\")
    rows2 = []
    for _, r in group_df.iterrows():
        vals = [r[t] for t in TC[:5]]
        cells = []
        for t in TC:
            v = f"{r[t]:.1f}"
            if t != "oracle-lite" and round(r[t], 1) == round(max(vals), 1):
                v = r"\textbf{" + v + "}"
            cells.append(v)
        rows2.append(" & ".join([method_name(r.method), f"{BB_NAME[r.bb]} {r.finetune}", str(r.n)] + cells + [f"{r.best:.1f}"]) + r" \\")
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{Label-free checkpoint selection (C4), recomputed from stored predictions: for each run the criterion picks one of
the four evaluated checkpoints (steps 750/1500/2250/3000). Entropy, information maximisation (IM $=$ mean entropy $-$ entropy of
the mean prediction) and SND~\citep{saito2021tune} are computed on 5{,}000 fixed \emph{unlabeled} \texttt{adapt} images;
oracle-lite uses the labeled \texttt{oracle\_val} split (target labels, reference only). Only runs trained after the
per-step predictions were stored are available: """ + str(n_run) + r""" runs = seeds 3--9 of the 16 C1 configurations and
seeds 0--2 of the 4 C5 configurations (the """ + str(n_label_runs) + r""" label-using C2 runs are excluded). \textbf{(a)} Over all runs:
F262 top-1 (\%) of the picked checkpoint; Loss: best-of-four F262 top-1 minus that of the pick (pp; mean, median, max);
$>$5: runs losing more than 5\,pp; =OL: \% of runs where the pick equals oracle-lite's; $\Delta_{\text{SV}}$: mean difference
to source-val with 95\% bootstrap CI over runs; W/L: runs better/worse than source-val; $p^{\text{H}}$: Wilcoxon signed-rank
against source-val, Holm-corrected over the """ + str(int(ok.sum())) + r""" criteria. \textbf{(b)} Mean F262 top-1 per configuration
(bold: best label-free criterion); Best: best of the four checkpoints on test (unattainable).}
\label{tab:app-c4}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l c ccc c c c c c}
\toprule
\multicolumn{10}{l}{\textbf{(a) All """ + str(n_run) + r""" runs}} \\
Criterion & F262 & Loss & Med. & Max & $>$5 & =OL (\%) & $\Delta_{\text{SV}}$ [95\% CI] & W/L & $p^{\text{H}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{ll c cccccc c}
\toprule
\multicolumn{10}{l}{\textbf{(b) By configuration}} \\
Method & Setting & $n$ & SV & Entropy & IM & SND & Last & OL & Best \\
\midrule
""" + "\n".join(rows2) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table("appendix-a8-label-free-selection.tex", tex)
    print(total.round(3).to_string())
    return total, group_df


# ---------------- A9: B1/B2 cross-leakage ----------------
def app_leakage():
    t = pd.read_csv(ANALYSIS / "cross-leakage.csv")
    pairs = pd.read_csv(ANALYSIS / "cross-leakage-pairs.csv")
    pairs["same"] = pairs.test_species == pairs.neighbour_species
    name = {"B1 test→adapt": r"Fruit-262 test $\rightarrow$ \texttt{adapt}",
           "B1 test→oracle_val": r"Fruit-262 test $\rightarrow$ \texttt{oracle\_val}",
           "B2 test→Fruits-360": r"Fruit-262 test $\rightarrow$ Fruits-360 (all splits)"}
    rows = []
    for _, r in t.iterrows():
        g = pairs[pairs.check == r.check]
        cells = [name[r.check], f"{int(r.n_ref):,}".replace(",", "{,}"), f"{r.hamming_median:.0f}"]
        for thr in (0, 4, 6, 8):
            n = int(r[f"n_le_{thr}"])
            ncl = int(((g.hamming <= thr) & g.same).sum())
            assert int((g.hamming <= thr).sum()) == n
            cells.append(f"{n} ({ncl})")
        cells.append(f"{100 * r.frac_le_8:.2f}")
        rows.append(" & ".join(cells) + r" \\")
    # sensitivity: drop the test images that have a neighbour ≤ 8 bits in adapt (any species), then recompute top-1
    dd, _ = image_order()
    near_dup = set(pairs[(pairs.check == "B1 test→adapt") & (pairs.hamming <= 8)].test_image)
    keep = ~np.isin(dd, list(near_dup))
    ds = [("ERM", "ERM", None), ("BG+geom", "BG-Places+geom", None), ("BG+geom + T3A (ind.)", "BG-Places+geom+T3A", "inductive"),
          ("BG+geom + SHOT", "BG-Places+geom+SHOT", "inductive"), ("BG+geom + LMMD", "BG-Places+geom+LMMD", "inductive"),
          ("ERM + LMMD, oracle-lite", "LMMD", "OL")]
    rows2, sens = [], []
    for label, m, st in ds:
        cells = [label]
        for bb in ("CNXT", "R50"):
            if st == "OL":
                x = group(m, bb, "LP-FT", sel="oracle-lite")
                sel = "oracle-lite"
            else:
                x = group(m, bb, "LP-FT", setting=st, family_exclude=("tta" if st is None else None))
                sel = "source-val"
            x = x[x.seed.isin([0, 1, 2])]
            v_all = np.array([correct_per_image(e, sel).mean() for e in x.exp_id]) * 100
            v_keep = np.array([correct_per_image(e, sel)[keep].mean() for e in x.exp_id]) * 100
            sens.append(dict(method=label, bb=bb, n=len(x), full=v_all.mean(), filtered=v_keep.mean(), delta=(v_keep - v_all).mean()))
            cells += [f"{v_all.mean():.1f}", f"{v_keep.mean():.1f}", minus(f"{(v_keep - v_all).mean():+.2f}")]
        rows2.append(" & ".join(cells) + r" \\")
    pd.DataFrame(sens).to_csv(ANALYSIS / "leakage-sensitivity.csv", index=False, float_format="%.4f")
    tex = r"""% Generated automatically by paper/scripts/tables.py; do not edit by hand
\begin{table*}[t]
\centering
\caption{Cross-split near-duplicate check (B1/B2). \textbf{(a)} For each of the 27{,}084 Fruit-262 test images, the minimum
64-bit pHash Hamming distance to any image of the reference set (all species). Cells: number of test images within the
threshold (in parentheses: those whose nearest neighbour has the \emph{same} species). The split was built by
clustering same-species near-duplicates (Hamming $\le 6$), so no same-species pair $\le 6$ can cross Fruit-262 splits;
the 0-bit cross-species pairs (e.g.\ tamarillo/tomato, clementine/mandarine) are identical images carrying two labels in
Fruit-262 (label noise), not leakage. \textbf{(b)} Sensitivity: top-1 (\%) on the full test set vs.\ after removing the
""" + f"{len(near_dup):,}".replace(",", "{,}") + r""" test images within 8 bits of an \texttt{adapt} image (any species); LP-FT, seeds 0--2.}
\label{tab:app-leak}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l r c cccc c}
\toprule
\multicolumn{8}{l}{\textbf{(a) Nearest-neighbour Hamming distance}} \\
Test $\rightarrow$ reference & Ref.\ images & Median & $=0$ & $\le 4$ & $\le 6$ & $\le 8$ & $\le 8$ (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{l ccc ccc}
\toprule
\multicolumn{7}{l}{\textbf{(b) Sensitivity of Fruit-262 top-1 to removing near-duplicates of \texttt{adapt}}} \\
 & \multicolumn{3}{c}{ConvNeXt-T LP-FT} & \multicolumn{3}{c}{ResNet-50 LP-FT} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Method & Full & Filtered & $\Delta$ & Full & Filtered & $\Delta$ \\
\midrule
""" + "\n".join(rows2) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_table("appendix-a9-cross-leakage.tex", tex)
    print(pd.DataFrame(sens).round(3).to_string())


if __name__ == "__main__":
    check_seeds()
    table1()
    table2()
    table3()
    table4("inductive", "table4-unlabeled-target.tex", "tab:target")
    table4("transductive", "appendix-a7-tta-transductive.tex", "tab:app-target-trans")
    app_full()
    app_oracle()
    app_decomposition()
    app_cost()
    app_stat_tests()
    table8()
    table5()
    table6()
    table7()
    app_c4()
    app_leakage()
