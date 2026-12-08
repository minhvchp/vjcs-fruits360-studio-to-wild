"""Figure 5 (k-shot) redrawn with cnsplots (https://cnsplots.farid.one, BSD-3-Clause) (added 2026-12-07).

Same data and same filters as fig5() in figures.py (data/results.csv); only the presentation changes:
- no in-figure title (the information is in the caption), size matched to the 5 in text width of VJCS (120 x 78 mm, 7-8 pt text);
- the two curves that use target labels: mean ± standard deviation (band) over 3 seeds + per-seed points, with a legend;
- the reference lines are labelled directly in the right margin (ink-coloured text, not the line colour);
- Okabe-Ito palette (checked for colour-blind distinguishability), Arial font embedded as TrueType.

Run (separate environment because cnsplots pulls in many dependencies):
    .venv-figures/Scripts/python.exe paper/scripts/fig5_cnsplots.py
Output: paper/figures/fig5-k-shot-cns.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cnsplots as cns  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "paper" / "figures"
CNXT = "convnext_tiny.fb_in1k"
K = [1, 5, 10, 25, 50]
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"   # Okabe-Ito
INK, INK_LIGHT = "#222222", "#555555"              # text colours

d = pd.read_csv(ROOT / "data" / "results.csv")
d = d[d.split == "by-fruit"]
t = d[(d.family == "target-labeled") & (d.selection == "last")]
sv = d[d.selection == "source-val"]

# ---- long-format data for the two curves that use target labels ----
rows = []
for pre, name in (("Source+target", "Fruits-360 + $k$ labeled target images"),
                 ("Target-only", "$k$ labeled target images only")):
    for k in K:
        x = t[(t.method == f"{pre}-{k}shot") & (t.backbone == CNXT) & (t.finetune == "LP-FT")]
        assert len(x) == 3, (pre, k, len(x))
        rows += [dict(k=k, top1=v * 100, setting=name) for v in x.target_top1]
L = pd.DataFrame(rows)


def mean_of(method, setting=None, drop_tta=True):
    x = sv[(sv.method == method) & (sv.backbone == CNXT) & (sv.finetune == "LP-FT")]
    if setting:
        x = x[x.setting == setting]
    if drop_tta:
        x = x[x.family != "tta"]
    return x.target_top1.mean() * 100, x.target_top1.std(ddof=1) * 100, len(x)


lmmd, lmmd_sd, n_lmmd = mean_of("BG-Places+geom+LMMD", "inductive", drop_tta=False)
bg, _, n_bg = mean_of("BG-Places+geom")
erm, _, n_erm = mean_of("ERM")
clip = sorted(d[d.exp_id.str.startswith("C3-clip-b16-zeroshot")].drop_duplicates("exp_id").target_top1 * 100)
full = t[(t.method == "Target-only-full") & (t.backbone == CNXT)].target_top1.mean() * 100
# cross-check against the verified numbers in the manuscript
for got, expected in ((lmmd, 44.8), (bg, 35.9), (erm, 32.1), (clip[0], 71.3), (clip[1], 76.3), (full, 91.3)):
    assert round(got, 1) == expected, (got, expected)
assert (n_lmmd, n_bg, n_erm) == (10, 10, 10)

# ---- plotting ----
cns.settings.font_sans_serif = ["Arial", "Helvetica", "DejaVu Sans"]
cns.settings.pdf_fonttype = 42
cns.setup_matplotlib(color_cycle=[BLUE, ORANGE])
fig = cns.figure(125, 72, unit="mm")
ax = fig.gca() if fig.axes else fig.add_subplot(111)
fig.subplots_adjust(left=0.09, right=0.71, bottom=0.15, top=0.97)

# reference lines (drawn first so that they lie below the main curves)
ax.axhspan(clip[0], clip[1], color="#BBBBBB", alpha=0.35, lw=0, zorder=0)
ax.axhline(full, color=INK_LIGHT, lw=0.8, ls=(0, (6, 1.5, 1, 1.5)), zorder=1)
ax.axhspan(lmmd - lmmd_sd, lmmd + lmmd_sd, color=GREEN, alpha=0.18, lw=0, zorder=0)
ax.axhline(lmmd, color=GREEN, lw=1.2, zorder=1)
ax.axhline(bg, color=GREEN, lw=1.0, ls=(0, (4, 2)), zorder=1)
ax.axhline(erm, color=INK_LIGHT, lw=0.9, ls=(0, (1.5, 1.5)), zorder=1)

cns.lineplot(data=L, x="k", y="top1", hue="setting", style="setting", markers=["o", "s"], dashes=False,
             errorbar="sd", err_style="band", palette=[BLUE, ORANGE], lw=1.4, markersize=4.5, ax=ax, zorder=3)
for (name, g), color in zip(L.groupby("setting", sort=False), (BLUE, ORANGE)):
    ax.scatter(g.k * (0.97 if color == BLUE else 1.03), g.top1, s=6, color=color, alpha=0.55, lw=0, zorder=2)

ax.set_xscale("log")
ax.set_xticks(K, [str(k) for k in K])
ax.minorticks_off()
ax.set_xlim(0.85, 58)
ax.set_ylim(20, 100)
ax.set_yticks(range(20, 101, 20))
ax.set_xlabel("Labeled Fruit-262 images per species, $k$")
ax.set_ylabel("Fruit-262 test top-1 accuracy (%)")
ax.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=-1)
ax.set_axisbelow(True)

# direct labels in the right margin, ink-coloured text
annots = [
    (full, f"All labeled target\nimages (21,661): {full:.1f}%"),
    ((clip[0] + clip[1]) / 2, f"CLIP zero-shot\n{clip[0]:.1f}–{clip[1]:.1f}%"),
    (lmmd + 0.8, f"BG+geom+LMMD: {lmmd:.1f}%"),
    (bg + 1.2, f"BG+geom: {bg:.1f}%"),
    (erm - 1.8, f"ERM: {erm:.1f}%"),
]
tr = ax.get_yaxis_transform()
for y, s in annots:
    ax.text(1.02, y, s, transform=tr, ha="left", va="center", fontsize=6.5, linespacing=1.1, color=INK, clip_on=False)

from matplotlib.lines import Line2D  # noqa: E402

h = [Line2D([], [], color=m, marker=mk, ms=4, lw=1.4, mec="white", mew=0.6) for m, mk in ((BLUE, "o"), (ORANGE, "s"))]
lab = list(L.setting.unique())
ax.legend(h, lab, loc="lower right", frameon=False, fontsize=6.5, handlelength=2.2, markerscale=1.0, borderaxespad=0.3)

for ext in ("pdf", "png"):
    cns.savefig(str(FIGS / f"fig5-k-shot-cns.{ext}"), fig=fig, dpi=300, transparent=False)
print("->", FIGS / "fig5-k-shot-cns.pdf")
