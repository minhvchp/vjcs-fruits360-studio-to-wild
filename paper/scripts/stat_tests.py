"""Statistical tests for the main comparisons.

Each comparison = (method A vs baseline B), same backbone / finetune / by-fruit split / seed, source-val checkpoint selection.
Input: per-image probabilities on Fruit-262 test (27,084 images) in experiments/outputs/<e>/<exp_id>/probs_source-val.npz.

Three levels of testing (all three are reported, none is cherry-picked):
 1. Over seeds (training variability): paired t-test over the 3 pairs (A_s, B_s), df = 2; very weak.
 2. Over images (test-set variability): Δ = mean over seeds of (acc_A,s − acc_B,s). Paired bootstrap with B = 2000 replicates,
    resampling CLUSTERS of near-duplicate images (pHash Hamming ≤ 6 within the same species, exactly the E0 rule; a single image = a 1-image cluster) so that
    near-identical images are not counted twice. Reports the 95% percentile CI and the two-sided p from the Wald statistic z = Δ / SE_boot.
    The same bootstrap index set is used for every comparison (common random numbers). A bootstrap CI is also reported for each seed.
 3. Exact McNemar test (binomial on the discordant pairs) for each seed.
Multiple-comparison correction: Holm over ALL comparisons in the file (a single family), separately for each kind of p
(p_img, p_seed_t, and the 3×n McNemar p-values).
Note: the per-image test only reflects the sampling error of the test set for 3 fixed models; it does NOT reflect the variability between
training runs; conclusions that generalise across seeds must also rely on level 1 and on the number of seeds with the same sign.
Outputs: data/analysis/stat-tests.csv, data/analysis/test-image-clusters.csv

Updated 2026-12-06 (Group C):
 - The number of seeds is not fixed: each comparison is paired over the seeds SHARED by A and B (n_seed = 10 when both have seeds 0–9 thanks to C1,
   otherwise 3). Levels 1–3 above generalise to n seeds (t-test df = n−1; McNemar per seed, Holm over every test).
 - Level 4 added: TWO-LEVEL bootstrap: each bootstrap replicate resamples the n seeds with replacement (A/B paired
   by seed) AND resamples the image clusters; reflects both training and test-set variability. Reports the 95% percentile CI + Wald p.
   With n = 3 the seed level has only 10 distinct combinations, so the two-level CI is very coarse; it should only be read for the n = 10 comparisons.
 - Added comparisons: C5 (ERM-RRC0.08 vs ERM; BG+geom vs ERM-RRC0.08), C6 (SAR/SHOT vs the base checkpoint),
   BG+geom vs the second-strongest target-free alternative of the same configuration (A2; chosen by mean top-1, i.e. chosen after
   seeing the data, stated explicitly).
 - Holm: (i) over ALL comparisons in the file as in the 2026-12-04 version (columns *_holm); (ii) separately within the "main family" = the comparisons in which
   both arms have 10 seeds (exactly the configurations selected for the C1 runs on 2026-12-04, BEFORE the seed 3–9 results existed)
   (columns *_holm_primary).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT, ANALYSIS, CONFIGS4, load_results, correct_per_image, image_order

B_BOOT = 2000
RNG_SEED = 2026
DUP_THR = 6


def test_image_clusters() -> np.ndarray:
    """Near-duplicate cluster ID for the 27,084 test images (npz order). Reproduces the E0 rule: union-find, Hamming ≤ 6, same species."""
    dd, y = image_order()
    sp = pd.read_csv(ROOT / "experiments" / "outputs" / "e0" / "split_f262.csv", usecols=["species", "phash", "part", "path"])
    sp = sp[sp["part"] == "test"].set_index("path")
    assert len(sp) == len(dd) and sp.index.isin(dd).all()
    sp = sp.loc[dd]
    h = np.array([int(x, 16) for x in sp["phash"]], dtype=np.uint64)
    cluster = np.arange(len(dd))
    for species, ix in sp.reset_index().groupby("species").indices.items():
        ix = np.asarray(ix)
        x = np.bitwise_xor(h[ix][:, None], h[ix][None, :])
        bits = np.unpackbits(x.view(np.uint8).reshape(len(ix), len(ix), 8), axis=2).sum(2)
        parent = list(range(len(ix)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        ii, jj = np.nonzero(np.triu(bits <= DUP_THR, 1))
        for a, b in zip(ii, jj):
            root_a, root_b = find(a), find(b)
            if root_a != root_b:
                parent[root_a] = root_b
        roots = np.array([find(a) for a in range(len(ix))])
        cluster[ix] = ix[roots]
    _, cluster = np.unique(cluster, return_inverse=True)
    pd.DataFrame({"path": dd, "cluster": cluster}).to_csv(ANALYSIS / "test-image-clusters.csv", index=False)
    return cluster


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    pv = p[ok]
    m = len(pv)
    cell = np.argsort(pv)
    adj = np.maximum.accumulate((m - np.arange(m)) * pv[cell])
    r = np.empty(m)
    r[cell] = np.minimum(adj, 1.0)
    q[ok] = r
    return q


NO_TARGET = ["ColorJitter", "WB-emulator", "AugMix-JSD", "BG-Places+geom", "MixStyle", "AmpMix-Places",
              "BG-Places-only", "geom-only", "ERM-RRC0.08"]


def runner_up(d, bb, ft):
    """The target-free alternative with the highest mean top-1 (source-val) after BG+geom, same backbone/finetune."""
    x = d[(d.bb == bb) & (d.finetune == ft) & (d.split == "by-fruit") & (d.selection == "source-val")
          & d.method.isin([m for m in NO_TARGET if m != "BG-Places+geom"]) & (d.family != "tta")]
    return x.groupby("method").target_top1.mean().idxmax()


def comparison_list(d: pd.DataFrame) -> list[dict]:
    """The main comparisons: (family, A, B, bb, ft, setting_A)."""
    S = []
    e5 = ["ColorJitter", "WB-emulator", "AugMix-JSD", "BG-Places+geom", "MixStyle", "AmpMix-Places"]
    for bb, ft in CONFIGS4:
        for m in e5:
            S.append(dict(family="E5 vs ERM", A=m, B="ERM", bb=bb, ft=ft, setA="na"))
    for bb, ft in CONFIGS4:
        S += [dict(family="E7a ablation", A="BG-Places-only", B="ERM", bb=bb, ft=ft, setA="na"),
              dict(family="E7a ablation", A="geom-only", B="ERM", bb=bb, ft=ft, setA="na"),
              dict(family="E7a ablation", A="BG-Places+geom", B="BG-Places-only", bb=bb, ft=ft, setA="na"),
              dict(family="E7a ablation", A="BG-Places+geom", B="geom-only", bb=bb, ft=ft, setA="na")]
    for bb, ft in CONFIGS4:   # C5: stronger geometry baseline
        S += [dict(family="C5 RRC", A="ERM-RRC0.08", B="ERM", bb=bb, ft=ft, setA="na"),
              dict(family="C5 RRC", A="BG-Places+geom", B="ERM-RRC0.08", bb=bb, ft=ft, setA="na")]
    for bb, ft in CONFIGS4:   # A2: BG+geom vs the second-strongest alternative (chosen after seeing the data)
        S.append(dict(family="BG+geom vs runner-up", A="BG-Places+geom", B=runner_up(d, bb, ft), bb=bb, ft=ft, setA="na"))
    for bb in ("CNXT", "R50"):
        S += [dict(family="UDA vs source", A="DANN", B="ERM", bb=bb, ft="LP-FT", setA="inductive"),
              dict(family="UDA vs source", A="LMMD", B="ERM", bb=bb, ft="LP-FT", setA="inductive"),
              dict(family="UDA vs source", A="BG-Places+geom+DANN", B="BG-Places+geom", bb=bb, ft="LP-FT", setA="inductive"),
              dict(family="UDA vs source", A="BG-Places+geom+LMMD", B="BG-Places+geom", bb=bb, ft="LP-FT", setA="inductive")]
    for base in ("ERM", "BG-Places+geom"):
        for tta in ("BN-adapt", "Tent", "T3A"):
            for bb, ft in CONFIGS4:
                if tta == "BN-adapt" and bb != "R50":
                    continue
                for st in ("inductive", "transductive"):
                    S.append(dict(family="TTA vs base", A=f"{base}+{tta}", B=base, bb=bb, ft=ft, setA=st))
    for uda in ("DANN", "LMMD", "BG-Places+geom+DANN", "BG-Places+geom+LMMD"):
        for bb in ("CNXT", "R50"):
            for st in ("inductive", "transductive"):
                S.append(dict(family="UDA+T3A vs UDA", A=f"{uda}+T3A", B=uda, bb=bb, ft="LP-FT", setA=st))
    for base in ("ERM", "BG-Places+geom"):   # C6
        for bb, ft in CONFIGS4:
            for st in ("inductive", "transductive"):
                S.append(dict(family="C6 SAR/SHOT vs base", A=f"{base}+SAR", B=base, bb=bb, ft=ft, setA=st))
        for bb in ("CNXT", "R50"):
            S.append(dict(family="C6 SAR/SHOT vs base", A=f"{base}+SHOT", B=base, bb=bb, ft="LP-FT", setA="inductive"))
    # C6 compared with the best TTA/UDA on the same base (to see whether SAR/SHOT beat T3A / LMMD)
    for base in ("ERM", "BG-Places+geom"):
        for bb, ft in CONFIGS4:
            S.append(dict(family="C6 SAR/SHOT vs base", A=f"{base}+SAR", B=f"{base}+T3A", bb=bb, ft=ft, setA="inductive"))
    for bb in ("CNXT", "R50"):
        S.append(dict(family="C6 SAR/SHOT vs base", A="BG-Places+geom+SHOT", B="BG-Places+geom+LMMD", bb=bb, ft="LP-FT",
                      setA="inductive"))
    # drop duplicate comparisons (e.g. the "rank 2" of ConvNeXt-T FT is exactly BG+geom vs BG-only, already in E7a) so that Holm does not count them twice
    seen, S2 = set(), []
    for x in S:
        key = (x["A"], x["B"], x["bb"], x["ft"], x["setA"])
        if key not in seen:
            seen.add(key)
            S2.append(x)
    return S2


def select_rows(d, method, bb, ft, setting=None):
    x = d[(d.method == method) & (d.bb == bb) & (d.finetune == ft) & (d.split == "by-fruit") & (d.selection == "source-val")]
    if setting is not None:
        x = x[x.setting == setting]
    x = x.sort_values("seed")
    assert list(x.seed) in ([0, 1, 2], list(range(10))), (method, bb, ft, setting, list(x.seed))
    return x


def main():
    d = load_results()
    cluster = test_image_clusters()
    K = cluster.max() + 1
    n_c = np.bincount(cluster, minlength=K).astype(np.float32)
    print(f"Fruit-262 test: {len(cluster)} images, {K} clusters (clusters >1 image: {(n_c > 1).sum()}, images in clusters >1: {int(n_c[n_c > 1].sum())})")
    rng = np.random.default_rng(RNG_SEED)
    W = np.empty((B_BOOT, K), dtype=np.float32)       # number of times each cluster is drawn in each bootstrap replicate
    for b in range(B_BOOT):
        W[b] = np.bincount(rng.integers(0, K, K), minlength=K)
    Wn = W @ n_c
    # resampled seed indices for the two-level bootstrap (fixed per n so that all comparisons with the same n share the random numbers)
    SEED_IDX = {n: np.random.default_rng(RNG_SEED + n).integers(0, n, (B_BOOT, n)) for n in (3, 10)}

    rows = []
    cache = {}

    def acc_vec(e):
        if e not in cache:
            cache[e] = correct_per_image(e).astype(np.float32)
        return cache[e]

    for s in comparison_list(d):
        tta_like = s["family"] in ("TTA vs base", "UDA+T3A vs UDA", "C6 SAR/SHOT vs base")
        a = select_rows(d, s["A"], s["bb"], s["ft"], s["setA"] if tta_like else None)
        b = select_rows(d, s["B"], s["bb"], s["ft"], s["setA"] if (tta_like and "+" in s["B"] and s["B"].split("+")[-1]
                                                                  in ("T3A", "SAR", "SHOT", "Tent", "BN-adapt")) else None)
        b = b if (tta_like and s["B"].split("+")[-1] in ("T3A", "SAR", "SHOT", "Tent", "BN-adapt")) else b[b.family != "tta"]
        shared_seeds = sorted(set(a.seed) & set(b.seed))
        a = a[a.seed.isin(shared_seeds)].sort_values("seed")
        b = b[b.seed.isin(shared_seeds)].sort_values("seed")
        n = len(shared_seeds)
        assert n in (3, 10) and list(a.seed) == list(b.seed) == shared_seeds
        ca = np.stack([acc_vec(e) for e in a.exp_id])
        cb = np.stack([acc_vec(e) for e in b.exp_id])
        diff = ca - cb                                   # n × N
        D = np.zeros((K, n + 1), np.float32)
        for k in range(n):
            D[:, k] = np.bincount(cluster, weights=diff[k], minlength=K)
        D[:, n] = D[:, :n].mean(1)
        boot = (W @ D) / Wn[:, None]                      # B × (n+1)
        est = diff.mean(1).tolist() + [diff.mean()]
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        se = boot.std(0, ddof=1)
        # two-level: resample seeds (rows), then average the columns over the seeds of the same cluster-bootstrap replicate
        boot2 = np.take_along_axis(boot[:, :n], SEED_IDX[n], axis=1).mean(1)
        lo2, hi2 = np.percentile(boot2, [2.5, 97.5])
        se2 = boot2.std(ddof=1)
        # over seeds: use the numbers in results.csv (same as the tables)
        da, db = a.target_top1.to_numpy(), b.target_top1.to_numpy()
        dseed = da - db
        tp = stats.ttest_rel(da, db).pvalue if np.std(dseed) > 0 else np.nan
        wp = stats.wilcoxon(da, db).pvalue if (n >= 6 and np.any(dseed != 0)) else np.nan
        mcn = []
        for k in range(n):
            n10 = int(((ca[k] == 1) & (cb[k] == 0)).sum())
            n01 = int(((ca[k] == 0) & (cb[k] == 1)).sum())
            mcn.append((n10, n01, stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0))
        z = est[n] / se[n] if se[n] > 0 else np.nan
        z2 = est[n] / se2 if se2 > 0 else np.nan
        r = dict(family=s["family"], A=s["A"], B=s["B"], bb=s["bb"], finetune=s["ft"], setting_A=s["setA"], n_seed=n,
                 exp_A=";".join(a.exp_id), exp_B=";".join(b.exp_id),
                 acc_A=da.mean() * 100, acc_B=db.mean() * 100,
                 delta_pp=est[n] * 100, delta_csv_pp=dseed.mean() * 100, sd_seed_pp=dseed.std(ddof=1) * 100,
                 ci_lo_pp=lo[n] * 100, ci_hi_pp=hi[n] * 100, se_boot_pp=se[n] * 100, z=z,
                 p_img=2 * stats.norm.sf(abs(z)) if not np.isnan(z) else np.nan,
                 ci2_lo_pp=lo2 * 100, ci2_hi_pp=hi2 * 100, se2_boot_pp=se2 * 100,
                 p_2level=2 * stats.norm.sf(abs(z2)) if not np.isnan(z2) else np.nan,
                 p_seed_t=tp, p_seed_wilcoxon=wp,
                 n_seed_same_sign=int((np.sign(dseed) == np.sign(est[n])).sum()) if est[n] != 0 else 0,
                 A_lp_phase_picks=int(a.lp_phase_pick.sum()), B_lp_phase_picks=int(b.lp_phase_pick.sum()),
                 identical_per_image=bool(np.all(diff == 0)))
        for k, sd in enumerate(shared_seeds):
            r[f"delta_s{sd}_pp"] = est[k] * 100
            r[f"ci_s{sd}_lo_pp"] = lo[k] * 100
            r[f"ci_s{sd}_hi_pp"] = hi[k] * 100
            r[f"mcn_s{sd}_n10"], r[f"mcn_s{sd}_n01"], r[f"mcn_s{sd}_p"] = mcn[k]
        rows.append(r)
    k = pd.DataFrame(rows)
    k["primary"] = k.n_seed == 10
    k["p_img_holm"] = holm(k.p_img.to_numpy())
    k["p_seed_t_holm"] = holm(k.p_seed_t.to_numpy())
    k["p_2level_holm"] = holm(k.p_2level.to_numpy())
    for c in ("p_img", "p_seed_t", "p_seed_wilcoxon", "p_2level"):
        k[f"{c}_holm_primary"] = np.nan
        k.loc[k.primary, f"{c}_holm_primary"] = holm(k.loc[k.primary, c].to_numpy())
    mcn_cols = [c for c in k.columns if c.startswith("mcn_s") and c.endswith("_p")]
    v = np.concatenate([k[c].to_numpy() for c in mcn_cols])
    mp = holm(v)          # holm() skips NaN (missing seeds)
    for i, c in enumerate(mcn_cols):
        k[c + "_holm"] = mp[i * len(k):(i + 1) * len(k)]
    k["mcn_n_seed_sig"] = sum((k[c + "_holm"] < 0.05).astype(int) for c in mcn_cols)

    def kl(r, p, lo, hi):
        if r[p] < 0.05 and (r[lo] > 0 or r[hi] < 0):
            return "+" if r.delta_pp > 0 else "-"
        return "ns"
    k["concl_img"] = k.apply(lambda r: kl(r, "p_img_holm", "ci_lo_pp", "ci_hi_pp"), axis=1)
    k["concl_2level"] = k.apply(lambda r: kl(r, "p_2level_holm", "ci2_lo_pp", "ci2_hi_pp"), axis=1)
    k["concl_seed"] = np.where(k.p_seed_t_holm < 0.05, np.where(k.delta_pp > 0, "+", "-"), "ns")
    k.to_csv(ANALYSIS / "stat-tests.csv", index=False, float_format="%.6g")
    print("  ->", ANALYSIS / "stat-tests.csv", f"({len(k)} comparisons; Holm over {len(k)} p_img; main family {int(k.primary.sum())})")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(k[["family", "A", "B", "bb", "finetune", "setting_A", "n_seed", "acc_A", "acc_B", "delta_pp", "ci_lo_pp", "ci_hi_pp",
             "ci2_lo_pp", "ci2_hi_pp", "p_img_holm", "p_2level_holm", "p_seed_t", "p_seed_t_holm", "n_seed_same_sign",
             "mcn_n_seed_sig", "concl_img", "concl_2level"]].round(4).to_string())


if __name__ == "__main__":
    main()
