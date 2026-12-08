"""Compare the test conclusions of the 2026-12-04 version (3 seeds; data/analysis/version-04-12/stat-tests.csv, saved before the re-run)
with the 2026-12-06 version (data/analysis/stat-tests.csv). READ-only; writes data/analysis/comparison-04-12.csv and prints a summary.
Also prints the summary numbers used in the write-up (P1, P7, P8, P9, ECE), so that no number in the write-up is typed by hand.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import ANALYSIS, load_results

KEY_COLS = ["family", "A", "B", "bb", "finetune", "setting_A"]


def main():
    old = pd.read_csv(ANALYSIS / "version-04-12" / "stat-tests.csv")
    new = pd.read_csv(ANALYSIS / "stat-tests.csv")
    old["seed_holm_sig"] = old.p_seed_t_holm < 0.05
    new["seed_holm_sig"] = new.p_seed_t_holm < 0.05
    m = old.merge(new, on=KEY_COLS, how="left", suffixes=("_old", "_new"), indicator=True)
    print(f"Comparisons in the 04/12 version: {len(old)}; found in the 06/12 version: {(m._merge == 'both').sum()}; "
          f"the 06/12 version has {len(new)} comparisons (new: {len(new) - (m._merge == 'both').sum()})")
    m = m[m._merge == "both"].copy()
    m["changed_concl_img"] = m.concl_img_old != m.concl_img_new
    m["changed_seed_holm"] = m.seed_holm_sig_old != m.seed_holm_sig_new
    m["changed_n_seed"] = m.n_seed > 3
    cols = KEY_COLS + ["n_seed", "acc_A_old", "acc_A_new", "acc_B_old", "acc_B_new", "delta_pp_old", "delta_pp_new",
                  "concl_img_old", "concl_img_new", "p_seed_t_old", "p_seed_t_new", "p_seed_t_holm_old",
                  "p_seed_t_holm_new", "p_seed_t_holm_primary", "n_seed_same_sign_old", "n_seed_same_sign_new",
                  "concl_2level", "changed_concl_img", "changed_seed_holm"]
    m[cols].to_csv(ANALYSIS / "comparison-04-12.csv", index=False, float_format="%.5g")
    print("  ->", ANALYSIS / "comparison-04-12.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print("\n[Per-image conclusion changed]")
    print(m[m.changed_concl_img][KEY_COLS + ["n_seed", "delta_pp_old", "delta_pp_new", "concl_img_old", "concl_img_new"]].round(3).to_string())
    print("\n[Per-seed significance changed after family-wide Holm]")
    print(m[m.changed_seed_holm][KEY_COLS + ["n_seed", "delta_pp_old", "delta_pp_new", "p_seed_t_holm_old", "p_seed_t_holm_new"]].round(4).to_string())
    print("\n[Comparisons with n=10 in the new version]")
    print(m[m.changed_n_seed][KEY_COLS + ["acc_A_old", "acc_A_new", "acc_B_old", "acc_B_new", "delta_pp_old", "delta_pp_new",
                                  "p_seed_t_holm_old", "p_seed_t_holm_new", "p_seed_t_holm_primary", "n_seed_same_sign_new",
                                  "concl_img_new", "concl_2level"]].round(4).to_string())
    print("\n[Summary of the 06/12 version]")
    print(" per image:", new.concl_img.value_counts().to_dict(), "| two-level:", new.concl_2level.value_counts().to_dict(),
          "| seed, family-wide Holm <0.05:", int((new.p_seed_t_holm < 0.05).sum()), "/", len(new),
          "| raw p_seed <0.05:", int((new.p_seed_t < 0.05).sum()))
    print(" ns per image:")
    print(new[new.concl_img == "ns"][KEY_COLS + ["n_seed", "delta_pp", "ci_lo_pp", "ci_hi_pp"]].round(3).to_string())
    differ = new[new.concl_img != new.concl_2level]
    print(f" sign differs between per-image and two-level: {len(differ)}")
    print(differ[KEY_COLS + ["n_seed", "delta_pp", "ci2_lo_pp", "ci2_hi_pp", "concl_img", "concl_2level"]].round(3).to_string())

    # ----- summary numbers for the write-up -----
    d = load_results()
    sv = d[(d.selection == "source-val") & (d.split == "by-fruit")]
    print("\n[P1/P2: ERM by-fruit, seeds 0-2 vs 0-9]")
    for (bb, ft), g in sv[(sv.method == "ERM") & (sv.family == "erm")].groupby(["bb", "finetune"]):
        g3 = g[g.seed <= 2]
        print(f"  {bb} {ft}: n={len(g)} top1 {g.target_top1.mean() * 100:.2f}±{g.target_top1.std(ddof=1) * 100:.2f} "
              f"(seed0-2 {g3.target_top1.mean() * 100:.2f}); src {g.source_acc.mean() * 100:.2f}; "
              f"gap {(g.source_acc - g.target_top1).mean() * 100:.2f}±{(g.source_acc - g.target_top1).std(ddof=1) * 100:.2f}; "
              f"coll {g.target_n_collapsed.mean():.1f}; LP-phase {int(g.lp_phase_pick.sum())}")
    print("\n[10-seed configurations: mean of seeds 0-2 vs 0-9, and seeds 3-9]")
    for (m_, bb, ft), g in sv[sv.family != "tta"].groupby(["method", "bb", "finetune"]):
        if g.seed.nunique() != 10:
            continue
        print(f"  {m_:22s} {bb:4s} {ft:5s}: 0-2 {g[g.seed <= 2].target_top1.mean() * 100:.2f} | 3-9 "
              f"{g[g.seed > 2].target_top1.mean() * 100:.2f} | 0-9 {g.target_top1.mean() * 100:.2f}±{g.target_top1.std(ddof=1) * 100:.2f}"
              f" | ECE {g.target_ece.mean() * 100:.1f}±{g.target_ece.std(ddof=1) * 100:.1f} | clean {g.target_clean_top1.mean() * 100:.1f}"
              f" | LP-phase {int(g.lp_phase_pick.sum())}/10")
    print("\n[P7: checkpoint selection, file checkpoint-selection.csv (F2c)]")
    c = pd.read_csv(ANALYSIS / "checkpoint-selection.csv")
    print(f"  {len(c)} runs; same step {int((c.step_sv == c.step_ol).sum())}; mean regret {c.regret_pp.mean():.2f}, "
          f"median {c.regret_pp.median():.2f}; >5pp {int((c.regret_pp > 5).sum())}")
    lp = c[c.finetune == "LP-FT"]
    from common import LP_STEPS
    print(f"  LP-FT: {len(lp)} runs; SV picks the LP phase {int(lp.step_sv.isin(LP_STEPS).sum())}; OL picks the LP phase {int(lp.step_ol.isin(LP_STEPS).sum())}")
    print(c[c.regret_pp > 5].groupby(["method", "bb", "finetune"]).regret_pp.agg(["size", "min", "max"]).round(1).to_string())
    from scipy import stats
    from common import history
    sv_all, tg_all, rho = [], [], []
    for e in c.exp_id:
        ls = history(e)
        a = [h["src_val"]["top1"] for h in ls]
        b = [h["tgt_test"]["top1"] for h in ls]
        sv_all += a
        tg_all += b
        if np.std(a) > 0 and np.std(b) > 0:
            rho.append(stats.spearmanr(a, b).statistic)
    rho = np.array(rho)
    print(f"  Spearman(source-val, F262) over {len(sv_all)} checkpoints: {stats.spearmanr(sv_all, tg_all).statistic:.3f}; "
          f"within each run: median {np.median(rho):.2f}, positive in {np.mean(rho > 0) * 100:.0f}% ({len(rho)} runs with variation)")
    print("\n[P8: per species (per-species.csv)]")
    t = pd.read_csv(ANALYSIS / "per-species.csv")
    for bb, g in t.groupby("backbone"):
        g = g.set_index("species")
        print(f"  {bb}: <5% ERM {int((g.ERM < 5).sum())}, BG+geom {int((g['BG+geom'] < 5).sum())}, "
              f"LMMD {int((g['BG+geom+LMMD'] < 5).sum())}; all three <5%: {sorted(g[(g[['ERM', 'BG+geom', 'BG+geom+LMMD']] < 5).all(1)].index)}")
        rescued = g[(g.ERM < 5) & (g["BG+geom+LMMD"] >= 20)]
        print(f"    rescued (ERM<5, LMMD>=20): {[(i, round(r.ERM, 1), round(r['BG+geom+LMMD'], 1)) for i, r in rescued.iterrows()]}")
        harmed = g[(g["BG+geom+LMMD"] - g.ERM) <= -20]
        print(f"    harmed ≥20pp: {[(i, round(r.ERM, 1), round(r['BG+geom+LMMD'], 1)) for i, r in harmed.iterrows()]}")
    tt = t.pivot_table(index="species", columns="backbone", values=["ERM", "BG+geom+LMMD"])
    improved = ((tt["BG+geom+LMMD"] - tt["ERM"]) > 0).all(1).sum()
    print(f"  species improved (LMMD > ERM) on both backbones: {int(improved)}/54")
    print("\n[P9: clean test]")
    x = sv[~sv.family.isin(["foundation"])]
    g = x.groupby(["method", "bb", "finetune", "setting"]).agg(a=("target_top1", "mean"), b=("target_clean_top1", "mean"))
    r = np.corrcoef(g.a, g.b)[0, 1]
    dd = (g.b - g.a) * 100
    print(f"  {len(g)} configurations (source-val, by-fruit, incl. C2/TTA/UDA): Pearson r = {r:.4f}; clean − full set mean {dd.mean():.2f} "
          f"(min {dd.min():.2f}, max {dd.max():.2f})")


if __name__ == "__main__":
    main()
