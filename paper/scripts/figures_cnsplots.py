"""Supplementary Figures S1–S4 redrawn with cnsplots (https://cnsplots.farid.one, BSD-3-Clause), in the same style as
fig5_cnsplots.py (added 2026-12-07).

Same data and same filters as fig1()–fig4() in figures.py; only the presentation changes:
- sized exactly for inclusion in supplementary.tex (text width 7.1 in = 180 mm; Figure 1 is 100 mm wide), included without scaling,
  so the text in the figures prints at 6.5–7 pt; Arial font embedded as TrueType;
- long in-figure titles removed (only the panel labels (a)/(b)/(c) and short configuration names are kept; details are in the captions);
- Okabe-Ito palette, checked for colour-vision deficiency; Figure 1 changes ERM+RRC from pink to dark grey because the old pink/grey pair
  could not be distinguished under red-green colour blindness (ΔE 1.9);
- every number quoted in the captions is re-asserted here before plotting.
figures.py remains the place that produces the extra CSVs (checkpoint-selection.csv, per-species.csv) and the older versions of the figures.

Run (separate environment because cnsplots pulls in many dependencies):
    .venv-figures/Scripts/python.exe paper/scripts/figures_cnsplots.py
Output: paper/figures/fig{1,2,3,4}-*-cns.{pdf,png}
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import cnsplots as cns  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from common import BB_NAME, CONFIGS4, DATA, FIGS, OUT, history, load_results  # noqa: E402

# Okabe-Ito
BLUE, SKYBLUE, ORANGE, VERMILLION, GREEN = "#0072B2", "#56B4E9", "#E69F00", "#D55E00", "#009E73"
GREY, DARK_GREY = "#999999", "#555555"
INK, INK_LIGHT, GRID = "#222222", "#555555", "#E6E6E6"
FS, FS_SMALL = 7, 6.5

cns.settings.font_sans_serif = ["Arial", "Helvetica", "DejaVu Sans"]
cns.settings.pdf_fonttype = 42
cns.setup_matplotlib()
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS_SMALL,
                     "ytick.labelsize": FS_SMALL, "legend.fontsize": FS_SMALL, "legend.markerscale": 1.0,
                     "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.5,
                     "mathtext.default": "regular"})   # math text uses the Arial font itself

D = load_results()
SV = D[(D.selection == "source-val") & (D.split == "by-fruit")]


def save(fig, name):
    for ext in ("pdf", "png"):
        cns.savefig(str(FIGS / f"{name}.{ext}"), fig=fig, dpi=300, transparent=False)
    plt.close(fig)
    print("  ->", FIGS / f"{name}.pdf")


def panel_label(ax, letter, name, x=-0.02, y=1.04):
    """Journal-style panel label: bold (a) + short configuration name."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS, fontweight="bold", color=INK, ha="right", va="bottom")
    ax.text(x + 0.01, y, name, transform=ax.transAxes, fontsize=FS, color=INK, ha="left", va="bottom")


def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# ---------------- Figure S1: background / geometry ablation ----------------
def fig1():
    ms_ = [("ERM", "ERM", GREY), ("ERM-RRC0.08", "ERM + RRC 0.08–1", DARK_GREY), ("BG-Places-only", "BG only", SKYBLUE),
           ("geom-only", "geom only", ORANGE), ("BG-Places+geom", "BG + geom", BLUE)]
    fig = cns.figure(100, 64, unit="mm")
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.16, top=0.80)
    w = 0.155
    rng = np.random.default_rng(0)
    for i, (bb, ft) in enumerate(CONFIGS4):
        for j, (m, _, color) in enumerate(ms_):
            x = SV[(SV.method == m) & (SV.bb == bb) & (SV.finetune == ft) & (SV.family != "tta")]
            assert len(x) in (3, 10), (m, bb, ft, len(x))
            v = x.target_top1.to_numpy() * 100
            xp = i + (j - 2) * (w + 0.012)
            lp = int(x.lp_phase_pick.sum())
            ax.bar(xp, v.mean(), w, color=color, edgecolor="white" if not lp else INK, linewidth=0.4,
                   hatch="////" if lp else None, zorder=1)
            ax.errorbar(xp, v.mean(), yerr=v.std(ddof=1), color=INK, lw=0.7, capsize=1.5, capthick=0.7, zorder=3)
            ax.scatter(xp + rng.uniform(-0.035, 0.035, len(v)), v, s=2.5, color=INK, alpha=0.8, zorder=4, linewidths=0)
    ax.set_xticks(range(4), [f"{BB_NAME[b]}\n{f}" for b, f in CONFIGS4])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Fruit-262 top-1 accuracy (%)")
    ax.set_ylim(0, 40)
    ax.set_yticks(range(0, 41, 10))
    ygrid(ax)
    h = [Patch(facecolor=m, edgecolor="none") for _, _, m in ms_]
    h.append(Patch(facecolor="white", edgecolor=INK, hatch="////", linewidth=0.4))
    lab = [t for _, t, _ in ms_] + ["≥1 seed picked an\nLP-phase checkpoint"]
    ax.legend(h, lab, ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), columnspacing=1.0,
              handlelength=1.1, handleheight=0.9, handletextpad=0.4, borderaxespad=0.2)
    save(fig, "fig1-ablation-bg-geom-cns")


# ---------------- Figure S2: checkpoint selection ----------------
def fig2():
    fig = cns.figure(180, 66, unit="mm")
    axs = fig.subplots(1, 3, gridspec_kw=dict(width_ratios=[1, 1, 1.0], wspace=0.42))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.25, top=0.89)
    cases = [("E7-places-r50-LP-FT-byfruit", "(a)", "ResNet-50 LP-FT, BG only", 3),
             ("E6-lmmd-erm-cnxt-LP-FT-byfruit", "(b)", "ConvNeXt-T LP-FT, ERM + LMMD", 10)]
    for ax, (prefix, letter, title, n_expected) in zip(axs[:2], cases):
        ax.axvspan(500, 1500, color="#F0F0F0", lw=0, zorder=0)
        ax.text(1000, 52, "LP phase", ha="center", va="center", fontsize=FS_SMALL, color=INK_LIGHT)
        ax.text(2375, 52, "FT phase", ha="center", va="center", fontsize=FS_SMALL, color=INK_LIGHT)
        seeds = sorted(D[D.exp_id.str.fullmatch(prefix + r"-s\d+")].seed.unique())
        assert len(seeds) == n_expected, (prefix, seeds)
        for s in seeds:
            ls = history(f"{prefix}-s{s}")
            b = [h["step"] for h in ls]
            sv = [h["src_val"]["top1"] * 100 for h in ls]
            tg = [h["tgt_test"]["top1"] * 100 for h in ls]
            ov = [h["tgt_oracle_val"]["top1"] * 100 for h in ls]
            isv = max(range(4), key=lambda k: (sv[k], b[k]))
            iol = max(range(4), key=lambda k: (ov[k], b[k]))
            ax.plot(b, sv, color=BLUE, ls=(0, (3, 1.5)), lw=0.8, marker="o", ms=2, alpha=0.8, zorder=2)
            ax.plot(b, tg, color=VERMILLION, lw=0.8, marker="o", ms=2, alpha=0.8, zorder=2)
            ax.scatter(b[isv], tg[isv], s=34, facecolors="none", edgecolors=INK, lw=0.8, zorder=4)
            ax.scatter(b[iol], tg[iol], s=22, marker="D", facecolors="none", edgecolors=GREEN, lw=0.9, zorder=5)
        ax.set_xticks([750, 1500, 2250, 3000])
        ax.set_xlim(500, 3250)
        ax.set_ylim(0, 80)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Top-1 accuracy (%)")
        ygrid(ax)
        panel_label(ax, letter, f"{title} ({len(seeds)} seeds)", x=-0.14)
    h = [Line2D([], [], color=BLUE, ls=(0, (3, 1.5)), lw=0.8, marker="o", ms=2),
         Line2D([], [], color=VERMILLION, lw=0.8, marker="o", ms=2),
         Line2D([], [], ls="none", marker="o", ms=6, mfc="none", mec=INK, mew=0.8),
         Line2D([], [], ls="none", marker="D", ms=4.5, mfc="none", mec=GREEN, mew=0.9)]
    lab = ["Source validation", "Fruit-262 test", "Step picked by source validation", "Step picked by oracle-lite"]
    fig.legend(h, lab, ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0.045, 0.0), handlelength=2.2,
               columnspacing=1.6, markerscale=1.0)

    # (c) every by-fruit training run that uses no target labels (TTA excluded)
    x = D[(D.split == "by-fruit") & (~D.family.isin(["tta", "target-labeled", "foundation"]))]
    a = x[x.selection == "source-val"].set_index("exp_id")
    b = x[x.selection == "oracle-lite"].set_index("exp_id")
    a, b = a.align(b, join="inner", axis=0)
    df = pd.DataFrame({"family": a.family, "top1_sv": a.target_top1 * 100, "top1_ol": b.target_top1 * 100})
    assert len(df) == 277, len(df)
    df["group"] = np.where(df.family.isin(["erm", "erm-ablation"]), "erm", np.where(df.family == "uda", "uda", "e5"))
    ax = axs[2]
    ax.plot([0, 50], [0, 50], color=INK_LIGHT, lw=0.6, zorder=1)
    for k, name, color, mk in (("erm", "ERM", GREY, "o"), ("e5", "Data augmentation", BLUE, "s"), ("uda", "UDA", ORANGE, "^")):
        g = df[df.group == k]
        ax.scatter(g.top1_sv, g.top1_ol, s=8, color=color, marker=mk, alpha=0.85, linewidths=0.3, edgecolors="white",
                   label=f"{name} (n = {len(g)})", zorder=3)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 50)
    ax.set_xticks(range(0, 51, 10))
    ax.set_yticks(range(0, 51, 10))
    ax.set_aspect("equal")
    ax.set_xlabel("Fruit-262 top-1, source-val pick (%)")
    ax.set_ylabel("Fruit-262 top-1, oracle-lite pick (%)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.text(3, 47, "above the diagonal:\nlost under source validation", fontsize=FS_SMALL - 0.5, color=INK_LIGHT,
            va="top", linespacing=1.1)
    ax.legend(frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.1, fontsize=FS_SMALL - 0.5, markerscale=1.4)
    panel_label(ax, "(c)", f"All {len(df)} by-fruit training runs", x=-0.16)
    save(fig, "fig2-checkpoint-selection-cns")


# ---------------- Figure S3: per species ----------------
def fig3():
    c = pd.read_csv(DATA / "per-class.csv")
    c = c[c.selection == "source-val"]

    def g(prefix):
        x = c[c.exp_id.str.fullmatch(prefix + r"-s\d+")]
        assert x.exp_id.nunique() == 10, (prefix, x.exp_id.nunique())
        return x.groupby("species").target_acc.mean() * 100

    fig = cns.figure(180, 98, unit="mm")
    axs = fig.subplots(1, 2, gridspec_kw=dict(wspace=0.22))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.90)
    n_collapsed = {}
    for ax, bb, code, letter in zip(axs, ("CNXT", "R50"), ("cnxt", "r50"), ("(a)", "(b)")):
        t = pd.DataFrame({"ERM": g(f"E1-ERM-{code}-LP-FT-byfruit"), "BG+geom": g(f"E5-placesgeom-{code}-LP-FT-byfruit"),
                          "BG+geom+LMMD": g(f"E6-lmmd-placesgeom-{code}-LP-FT-byfruit")})
        assert len(t) == 54
        ax.axhspan(-3, 5, color="#F0F0F0", lw=0, zorder=0)
        ax.axvspan(-3, 5, color="#F0F0F0", lw=0, zorder=0)
        ax.plot([-3, 103], [-3, 103], color=INK_LIGHT, lw=0.6, zorder=1)
        for _, r in t.iterrows():
            ax.plot([r.ERM, r.ERM], [r["BG+geom"], r["BG+geom+LMMD"]], color="#C8C8C8", lw=0.5, zorder=1)
        ax.scatter(t.ERM, t["BG+geom"], s=12, facecolors="white", edgecolors=BLUE, lw=0.8, zorder=2,
                   label="BG + geom (no target data)")
        ax.scatter(t.ERM, t["BG+geom+LMMD"], s=13, marker="^", color=VERMILLION, lw=0, zorder=3,
                   label="BG + geom + LMMD (unlabeled target images)")
        d = t["BG+geom+LMMD"] - t.ERM
        for sp in list(d.nlargest(2).index) + list(d.nsmallest(2).index):
            ax.annotate(sp, (t.ERM[sp], t["BG+geom+LMMD"][sp]), xytext=(3, 2), textcoords="offset points",
                        fontsize=FS_SMALL - 0.5, color=INK)
        collapsed = t[(t < 5).all(axis=1)].index.tolist()
        n_collapsed[bb] = len(collapsed)
        rows = ",\n".join(", ".join(collapsed[i:i + 3]) for i in range(0, len(collapsed), 3))
        ax.text(100, 7, "Below 5% under all three:\n" + rows, ha="right", va="bottom", fontsize=FS_SMALL - 0.5,
                color=INK, linespacing=1.15, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", lw=0.5))
        n5 = {k: int((t[k] < 5).sum()) for k in t.columns}
        ax.text(-1, 101, f"species below 5%: ERM {n5['ERM']}, BG+geom {n5['BG+geom']}, BG+geom+LMMD "
                f"{n5['BG+geom+LMMD']}", fontsize=FS_SMALL - 0.5, color=INK_LIGHT, va="top")
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.set_xticks(range(0, 101, 20))
        ax.set_yticks(range(0, 101, 20))
        ax.set_aspect("equal")
        ax.set_xlabel("ERM per-species accuracy (%)")
        ax.set_ylabel("Per-species accuracy with the remedy (%)")
        panel_label(ax, letter, f"{BB_NAME[bb]} LP-FT (mean of ten seeds)", x=-0.06, y=1.02)
    assert n_collapsed == {"CNXT": 6, "R50": 7}, n_collapsed   # caption: "six species on ConvNeXt-T and seven on ResNet-50"
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), columnspacing=2.0, markerscale=1.6)
    save(fig, "fig3-per-species-cns")


# ---------------- Figure S4: Tent diagnosis ----------------
def fig4():
    t = pd.read_csv(OUT / "e6" / "tent_diagnosis.csv")
    name = {"E1-ERM-cnxt-LP-FT-byfruit-s0": ("ConvNeXt-T LP-FT, ERM (Tent-LN)", VERMILLION),
           "E5-placesgeom-cnxt-LP-FT-byfruit-s0": ("ConvNeXt-T LP-FT, BG+geom (Tent-LN)", ORANGE),
           "E1-ERM-r50-FT-byfruit-s0": ("ResNet-50 FT, ERM (Tent-BN)", BLUE)}
    n_batches = 27084 // 64   # the last batch has only 27084 - 423*64 = 12 images -> dropped from the per-batch plot
    # cross-check against the numbers in supplementary.tex (the "Tent-LN collapse..." paragraph and the caption)
    e = t[(t.checkpoint == "E1-ERM-cnxt-LP-FT-byfruit-s0")].sort_values("batch")
    e1, e0 = e[e.lr == 0.00025], e[e.lr == 0.0]
    # "falls from 1.634 to below 0.01 nats": the minimum is 0.0051 (batch 400); batch 420 rounds to exactly 0.0100
    assert round(e1.entropy_mean.iloc[0], 3) == 1.634 and e1.entropy_mean.min() < 0.01
    assert e1.n_pred_classes.iloc[0] == 28 and e1[e1.batch < n_batches].n_pred_classes.iloc[-1] == 1
    assert round(e1.acc_cumulative.iloc[-1] * 100, 1) == 10.6 and round(e0.acc_cumulative.iloc[-1] * 100, 1) == 31.9
    r = t[(t.checkpoint == "E1-ERM-r50-FT-byfruit-s0") & (t.lr == 0.0)].sort_values("batch")
    assert round(r.acc_cumulative.iloc[-1] * 100, 1) == 12.5

    fig = cns.figure(180, 60, unit="mm")
    axs = fig.subplots(1, 3, gridspec_kw=dict(wspace=0.34))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.19, top=0.75)
    cols = [("entropy_mean", "Mean prediction entropy (nats)"),
           ("n_pred_classes", "Distinct classes predicted\nper batch of 64"),
           ("acc_cumulative", "Cumulative top-1 accuracy (%)")]
    for ax, (c, groups), letter in zip(axs, cols, ("(a)", "(b)", "(c)")):
        for ck, (_, color) in name.items():
            for lr, ls, lw in ((0.0, (0, (3, 1.5)), 0.9), (0.00025, "-", 1.1)):
                g = t[(t.checkpoint == ck) & (t.lr == lr)].sort_values("batch")
                if c != "acc_cumulative":
                    g = g[g.batch < n_batches]
                ax.plot(g.batch, g[c] * (100 if c == "acc_cumulative" else 1), color=color, ls=ls, lw=lw)
        ax.set_xlabel("Test batch (64 images each)")
        ax.set_ylabel(groups)
        ax.set_xticks([0, 100, 200, 300, 400])
        ygrid(ax)
        ax.text(-0.02, 1.03, letter, transform=ax.transAxes, fontsize=FS, fontweight="bold", color=INK, ha="right",
                va="bottom")
    axs[0].set_ylim(bottom=0)
    axs[1].set_ylim(bottom=0)
    h = [Line2D([], [], color=m, lw=1.4) for _, m in name.values()]
    lab = [n for n, _ in name.values()]
    # columns 1-2: the three checkpoints (empty cell so that column 2 holds only ResNet-50); column 3: line styles
    h += [Line2D([], [], color="none"), Line2D([], [], color=INK, lw=1.1), Line2D([], [], color=INK, lw=0.9, ls=(0, (3, 1.5)))]
    lab += ["", r"Tent, lr = $2.5\times10^{-4}$", "lr = 0 (no update; implementation check)"]
    fig.legend(h, lab, ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0.04, 1.0), handlelength=2.4,
               columnspacing=1.8)
    save(fig, "fig4-tent-collapse-cns")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
