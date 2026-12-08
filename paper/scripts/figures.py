"""Generate figures (vector PDF + quick-look PNG) into paper/figures/. Every number comes from data/*.csv and experiments/outputs/.

F1 fig1-ablation-bg-geom : background/geometry ablation (E7a + E5 + E1), mean ± std + per-seed points.
F2 fig2-checkpoint-selection       : source-val vs oracle-lite (history over steps + scatter of all by-fruit runs).
F3 fig3-per-species             : per-species accuracy, ERM vs BG+geom vs BG+geom+LMMD (LP-FT).
F4 fig4-tent-collapse              : diagnosis of the Tent-LN entropy collapse (tent_diagnosis.csv); intended for the appendix.
F5 fig5-k-shot                : (2026-12-06, C2, USES TARGET LABELS) Fruit-262 top-1 vs k labelled images/species; reference lines are
                                 the best label-free method (BG+geom+LMMD), BG+geom, ERM and CLIP zero-shot.
Updated 2026-12-06: every figure uses all available seeds (10 for the C1 configurations); F1 adds C5; F2c drops the runs that use target labels
and the foundation models. Extra output: data/analysis/c2-k-shot.csv.
Okabe–Ito palette (colour-blind friendly); fonts embedded as TrueType (pdf.fonttype 42).
Extra outputs: data/analysis/per-species.csv (data of F3), data/analysis/checkpoint-selection.csv (data of F2c).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import BB_NAME, CONFIGS4, DATA, FIGS, OUT, ANALYSIS, LP_STEPS, history, load_results  # noqa: E402

OI = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "pink": "#CC79A7", "grey": "#999999"}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
D = load_results()
SV = D[(D.selection == "source-val") & (D.split == "by-fruit")]


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  ->", FIGS / f"{name}.pdf")


# ---------------- F1 ----------------
def fig1():
    """Updated 2026-12-06: uses every available seed (10 or 3) + adds the C5 column (ERM + RandomResizedCrop 0.08–1)."""
    ms_ = [("ERM", "ERM", OI["grey"]), ("ERM-RRC0.08", "ERM + RRC 0.08–1", OI["pink"]),
           ("BG-Places-only", "BG only", OI["skyblue"]),
           ("geom-only", "geom only", OI["orange"]), ("BG-Places+geom", "BG + geom", OI["blue"])]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    w = 0.16
    rng = np.random.default_rng(0)
    for i, (bb, ft) in enumerate(CONFIGS4):
        for j, (m, name, color) in enumerate(ms_):
            x = SV[(SV.method == m) & (SV.bb == bb) & (SV.finetune == ft) & (SV.family != "tta")]
            assert len(x) in (3, 10), (m, bb, ft, len(x))
            v = x.target_top1.to_numpy() * 100
            xp = i + (j - 2) * w
            lp = int(x.lp_phase_pick.sum())
            ax.bar(xp, v.mean(), w * 0.92, yerr=v.std(ddof=1), color=color, edgecolor="black", linewidth=0.4,
                   hatch="////" if lp else None, error_kw=dict(lw=0.7, capsize=1.2), label=name if i == 0 else None)
            ax.scatter(xp + rng.uniform(-0.035, 0.035, len(v)), v, s=3, color="black", zorder=3, linewidths=0)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{BB_NAME[b]}\n{f}" for b, f in CONFIGS4])
    ax.set_ylabel("Fruit-262 top-1 (%)")
    ax.set_ylim(0, 40)
    from matplotlib.patches import Patch
    h, l = ax.get_legend_handles_labels()
    h.append(Patch(facecolor="white", edgecolor="black", hatch="////", linewidth=0.4))
    l.append("≥1 seed: LP-phase ckpt")
    ax.legend(h, l, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.27), columnspacing=0.8,
              handlelength=1.2)
    save(fig, "fig1-ablation-bg-geom")


# ---------------- F2 ----------------
def fig2():
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 1.1], wspace=0.38))
    cases = [("E7-places-r50-LP-FT-byfruit", "(a) ResNet-50 LP-FT, BG only"),
             ("E6-lmmd-erm-cnxt-LP-FT-byfruit", "(b) ConvNeXt-T LP-FT, ERM + LMMD")]
    rows = []
    for ax, (prefix, title) in zip(axs[:2], cases):
        ax.axvspan(500, 1500, color=OI["grey"], alpha=0.15, lw=0)
        ax.axvline(1500, color="0.5", lw=0.6, ls=":")
        ax.text(1000, 81, "LP phase", ha="center", va="bottom", fontsize=6.5, color="0.35")
        ax.text(2375, 81, "FT phase", ha="center", va="bottom", fontsize=6.5, color="0.35")
        seeds = sorted(D[D.exp_id.str.fullmatch(prefix + r"-s\d+")].seed.unique())
        for s in seeds:
            ls = history(f"{prefix}-s{s}")
            b = [h["step"] for h in ls]
            sv = [h["src_val"]["top1"] * 100 for h in ls]
            tg = [h["tgt_test"]["top1"] * 100 for h in ls]
            ov = [h["tgt_oracle_val"]["top1"] * 100 for h in ls]
            isv = max(range(4), key=lambda k: (sv[k], b[k]))
            iol = max(range(4), key=lambda k: (ov[k], b[k]))
            ax.plot(b, sv, color=OI["blue"], ls="--", lw=0.9, marker="o", ms=2.2,
                    label="source val" if s == 0 else None)
            ax.plot(b, tg, color=OI["vermillion"], ls="-", lw=0.9, marker="o", ms=2.2, label="Fruit-262 test" if s == 0 else None)
            ax.scatter(b[isv], tg[isv], s=40, facecolors="none", edgecolors="black", lw=0.8, zorder=4,
                       label="picked by source val" if s == 0 else None)
            ax.scatter(b[iol], tg[iol], s=28, marker="D", facecolors="none", edgecolors=OI["green"], lw=0.9, zorder=4,
                       label="picked by oracle-lite" if s == 0 else None)
        ax.set_xticks([750, 1500, 2250, 3000])
        ax.set_xlim(500, 3250)
        ax.set_ylim(0, 80)
        ax.set_xlabel("training step")
        ax.set_ylabel("top-1 (%)")
        ax.set_title(f"{title}\n{len(seeds)} seeds", loc="left", pad=11)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0.06, -0.2), fontsize=6.5, handlelength=1.8)
    # (c) scatter of all by-fruit training runs (TTA excluded)
    x = D[(D.split == "by-fruit") & (~D.family.isin(["tta", "target-labeled", "foundation"]))]
    a = x[x.selection == "source-val"].set_index("exp_id")
    b = x[x.selection == "oracle-lite"].set_index("exp_id")
    a, b = a.align(b, join="inner", axis=0)
    df = pd.DataFrame({"exp_id": a.index, "method": a.method, "family": a.family, "bb": a.bb, "finetune": a.finetune,
                       "seed": a.seed, "step_sv": a.picked_step, "step_ol": b.picked_step,
                       "top1_sv": a.target_top1 * 100, "top1_ol": b.target_top1 * 100})
    df["regret_pp"] = df.top1_ol - df.top1_sv
    df.to_csv(ANALYSIS / "checkpoint-selection.csv", index=False, float_format="%.4f")
    ax = axs[2]
    groups = [("erm", "ERM", OI["grey"], "o"), ("e5", "E5/E7a/C5", OI["blue"], "s"),
          ("uda", "UDA", OI["orange"], "^")]
    df["group"] = np.where(df.family.isin(["erm", "erm-ablation"]), "erm", np.where(df.family == "uda", "uda", "e5"))
    for k, name, color, mk in groups:
        g = df[df.group == k]
        ax.scatter(g.top1_sv, g.top1_ol, s=9, color=color, marker=mk, alpha=0.85, linewidths=0, label=f"{name} (n={len(g)})")
    ax.plot([0, 50], [0, 50], color="black", lw=0.6)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 50)
    ax.set_aspect("equal")
    ax.set_xlabel("F262 top-1, source-val pick (%)")
    ax.set_ylabel("F262 top-1, oracle-lite pick (%)")
    ax.set_title(f"(c) all {len(df)} by-fruit training runs", loc="left", pad=11)
    ax.legend(frameon=False, loc="lower right", fontsize=5.8, handletextpad=0.2, borderaxespad=0.1)
    save(fig, "fig2-checkpoint-selection")
    return df


# ---------------- F3 ----------------
def fig3():
    c = pd.read_csv(DATA / "per-class.csv")
    c = c[c.selection == "source-val"]

    n_seed = {}

    def g(prefix):
        x = c[c.exp_id.str.fullmatch(prefix + r"-s\d+")]
        n_seed[prefix] = x.exp_id.nunique()
        assert n_seed[prefix] in (3, 10), prefix
        return x.groupby("species").target_acc.mean() * 100

    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.5), gridspec_kw=dict(wspace=0.3))
    for ax, bb, code in zip(axs, ("CNXT", "R50"), ("cnxt", "r50")):
        t = pd.DataFrame({"ERM": g(f"E1-ERM-{code}-LP-FT-byfruit"), "BG+geom": g(f"E5-placesgeom-{code}-LP-FT-byfruit"),
                          "BG+geom+LMMD": g(f"E6-lmmd-placesgeom-{code}-LP-FT-byfruit")})
        t.index.name = "species"
        tt = t.reset_index().assign(backbone=BB_NAME[bb], finetune="LP-FT")
        rows.append(tt)
        ax.axhspan(-3, 5, color=OI["grey"], alpha=0.12, lw=0)
        ax.axvspan(-3, 5, color=OI["grey"], alpha=0.12, lw=0)
        ax.plot([-3, 103], [-3, 103], color="black", lw=0.6)
        for i, r in t.iterrows():
            ax.plot([r.ERM, r.ERM], [r["BG+geom"], r["BG+geom+LMMD"]], color="0.75", lw=0.5, zorder=1)
        ax.scatter(t.ERM, t["BG+geom"], s=14, facecolors="none", edgecolors=OI["blue"], lw=0.8,
                   label="BG + geom (no target data)", zorder=2)
        ax.scatter(t.ERM, t["BG+geom+LMMD"], s=14, marker="^", color=OI["vermillion"], lw=0,
                   label="BG + geom + LMMD (unlabeled target)", zorder=3)
        d = (t["BG+geom+LMMD"] - t.ERM)
        lab = list(d.nlargest(2).index) + list(d.nsmallest(2).index)
        for sp in lab:
            ax.annotate(sp, (t.ERM[sp], t["BG+geom+LMMD"][sp]), xytext=(3, 2), textcoords="offset points", fontsize=6)
        collapsed = t[(t < 5).all(axis=1)].index.tolist()
        collapsed_text = ",\n".join(", ".join(collapsed[i:i + 3]) for i in range(0, len(collapsed), 3))
        ax.text(100, 7, "acc < 5% under all three:\n" + collapsed_text, ha="right", va="bottom", fontsize=5.8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", lw=0.5))
        n_sap = {k: int((t[k] < 5).sum()) for k in t.columns}
        ns = sorted({n_seed[k] for k in n_seed if f"-{code}-" in k})
        ax.set_title(f"{'(a)' if bb == 'CNXT' else '(b)'} {BB_NAME[bb]} LP-FT (mean of {'/'.join(map(str, ns))} seeds)\n"
                     f"species <5%: ERM {n_sap['ERM']}, BG+geom {n_sap['BG+geom']}, BG+geom+LMMD {n_sap['BG+geom+LMMD']}",
                     loc="left", fontsize=7)
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.set_aspect("equal")
        ax.set_xlabel("ERM per-species accuracy (%)")
        ax.set_ylabel("per-species accuracy with fix (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.04), fontsize=7)
    save(fig, "fig3-per-species")
    out = pd.concat(rows)
    out.to_csv(ANALYSIS / "per-species.csv", index=False, float_format="%.2f")
    return out


# ---------------- F4 ----------------
def fig4():
    t = pd.read_csv(OUT / "e6" / "tent_diagnosis.csv")
    name = {"E1-ERM-cnxt-LP-FT-byfruit-s0": ("ConvNeXt-T LP-FT, ERM (Tent-LN)", OI["vermillion"]),
           "E5-placesgeom-cnxt-LP-FT-byfruit-s0": ("ConvNeXt-T LP-FT, BG+geom (Tent-LN)", OI["orange"]),
           "E1-ERM-r50-FT-byfruit-s0": ("ResNet-50 FT, ERM (Tent-BN)", OI["blue"])}
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.1), gridspec_kw=dict(wspace=0.45))
    cols = [("entropy_mean", "mean prediction entropy (nats)"), ("n_pred_classes", "distinct classes predicted\nper batch of 64"),
           ("acc_cumulative", "cumulative top-1 (%)")]
    for ax, (c, groups) in zip(axs, cols):
        for ck, (exp, color) in name.items():
            for lr, ls in ((0.0, "--"), (0.00025, "-")):
                g = t[(t.checkpoint == ck) & (t.lr == lr)].sort_values("batch")
                if c != "acc_cumulative":   # the last batch has only 27084 - 423*64 = 12 images -> dropped from the per-batch plot
                    g = g[g.batch < 27084 // 64]
                y = g[c] * (100 if c == "acc_cumulative" else 1)
                ax.plot(g.batch, y, color=color, ls=ls, lw=1.0,
                        label=(f"{exp}" if lr > 0 else None) if c == "entropy_mean" else None)
        ax.set_xlabel("test batch (64 images each)")
        ax.set_ylabel(groups)
    from matplotlib.lines import Line2D
    h, l = axs[0].get_legend_handles_labels()
    h += [Line2D([], [], color="black", ls="-", lw=1), Line2D([], [], color="black", ls="--", lw=1)]
    l += ["Tent lr = 2.5e-4", "lr = 0 (no update; sanity check)"]
    fig.legend(h, l, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=6.5)
    save(fig, "fig4-tent-collapse")


# ---------------- F5 (C2: USES TARGET LABELS) ----------------
def fig5():
    t = D[(D.family == "target-labeled") & (D.selection == "last") & (D.split == "by-fruit")]
    K = [1, 5, 10, 25, 50]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    rows = []
    for pre, name, color, mk, dx in (("Source+target", "Fruits-360 + k labeled/species", OI["blue"], "o", 0.96),
                                  ("Target-only", "labeled target only, k/species", OI["vermillion"], "s", 1.04)):
        mu, sd = [], []
        for k in K:
            x = t[(t.method == f"{pre}-{k}shot") & (t.bb == "CNXT") & (t.finetune == "LP-FT")]
            assert len(x) == 3
            v = x.target_top1.to_numpy() * 100
            mu.append(v.mean())
            sd.append(v.std(ddof=1))
            ax.scatter(np.full(len(v), k * dx), v, s=5, color=color, alpha=0.6, linewidths=0, zorder=3)
            rows.append(dict(setting=pre, k=k, n=len(v), top1_mean=v.mean(), top1_sd=v.std(ddof=1)))
        ax.errorbar([k * dx for k in K], mu, yerr=sd, color=color, marker=mk, ms=3.5, lw=1.0, capsize=2, label=name, zorder=4)

    def mean_of(method, setting=None, fam_exclude="tta"):
        x = SV[(SV.method == method) & (SV.bb == "CNXT") & (SV.finetune == "LP-FT")]
        if setting:
            x = x[x.setting == setting]
        if fam_exclude:
            x = x[x.family != fam_exclude]
        return x.target_top1.mean() * 100, x.target_top1.std(ddof=1) * 100, len(x)
    m, s_, n = mean_of("BG-Places+geom+LMMD", "inductive", None)
    ax.axhspan(m - s_, m + s_, color=OI["green"], alpha=0.18, lw=0)
    ax.axhline(m, color=OI["green"], lw=1.1, label=f"best label-free (ours, unlabeled target): BG+geom+LMMD {m:.1f}% (n={n})")
    m2, _, n2 = mean_of("BG-Places+geom")
    ax.axhline(m2, color=OI["green"], lw=0.9, ls="--", label=f"best without target images: BG+geom {m2:.1f}% (n={n2})")
    m3, _, n3 = mean_of("ERM")
    ax.axhline(m3, color=OI["grey"], lw=0.9, ls=":", label=f"ERM {m3:.1f}% (n={n3})")
    f = D[D.exp_id.str.startswith("C3-clip-b16-zeroshot")]
    for _, r in f.iterrows():
        ax.axhline(r.target_top1 * 100, color="black", lw=0.7, ls="-.", alpha=0.6)
    ax.text(58, 58, f"dash-dot lines: CLIP ViT-B/16 zero-shot\n(P1 {f.target_top1.min() * 100:.1f}%, "
            f"P2 {f.target_top1.max() * 100:.1f}%; web pre-training)", fontsize=5.6, color="0.3", va="top", ha="right")
    full = t[(t.method == "Target-only-full") & (t.bb == "CNXT")]
    yf = full.target_top1.mean() * 100
    ax.axhline(yf, color=OI["vermillion"], lw=0.7, ls=(0, (1, 2)))
    ax.text(0.85, yf - 1.0, f"all 21,661 labeled adapt images (ConvNeXt-T FT): {yf:.1f}%", fontsize=5.6,
            color=OI["vermillion"], va="top")
    ax.set_xscale("log")
    ax.set_xticks(K)
    ax.set_xticklabels([str(k) for k in K])
    ax.minorticks_off()
    ax.set_xlim(0.8, 62)
    ax.set_ylim(0, 100)
    ax.set_xlabel("labeled Fruit-262 images per species, k (log scale)")
    ax.set_ylabel("Fruit-262 test top-1 (%)")
    ax.legend(frameon=False, loc="lower right", fontsize=5.4, handlelength=1.8, borderaxespad=0.2)
    ax.set_title("ConvNeXt-T LP-FT, last checkpoint, 3 seeds (uses target labels)", loc="left", fontsize=7)
    save(fig, "fig5-k-shot")
    pd.DataFrame(rows).to_csv(ANALYSIS / "c2-k-shot.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    fig1()
    df = fig2()
    print(f"  F2c: {len(df)} runs; regret (OL-SV) > 5 pp: {(df.regret_pp > 5).sum()}; "
          f"SV picks the same step as OL: {(df.step_sv == df.step_ol).sum()}; mean regret {df.regret_pp.mean():.2f}, "
          f"median {df.regret_pp.median():.2f}")
    fig3()
    fig4()
    fig5()
