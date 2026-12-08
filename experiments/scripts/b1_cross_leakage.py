"""B1/B2: cross-leakage check with pHash (CPU, no model).

B1: for each Fruit-262 'test' image, the smallest Hamming distance to the 'adapt' and 'oracle_val' images
    (ALL species, not only the same species, because the split groups clusters only within a species).
B2: for each Fruit-262 'test' image, the smallest Hamming distance to every Fruits-360 image (train/val/test, every split).
Near-duplicate threshold used for the split: 6/64 bits. Rates are reported at thresholds 0, ≤4, ≤6, ≤8, ≤10.
Outputs: data/analysis/cross-leakage.csv (summary) and cross-leakage-pairs.csv (pairs ≤ 10 bits).
"""
import csv
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
E0 = EXP_DIR / "outputs" / "e0"
THRESHOLDS = (0, 4, 6, 8, 10)
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_min(a: np.ndarray, b: np.ndarray, bs: int = 256):
    """Returns (smallest distance, index of the nearest neighbour in b) for each element of a."""
    bb = b.view(np.uint8).reshape(len(b), 8)
    dmin = np.empty(len(a), dtype=np.int16)
    imin = np.empty(len(a), dtype=np.int64)
    for s in range(0, len(a), bs):
        x = np.bitwise_xor(a[s:s + bs, None], b[None, :]).view(np.uint8).reshape(-1, len(b), 8)
        d = POPCOUNT[x].sum(axis=2, dtype=np.int16)
        imin[s:s + bs] = d.argmin(1)
        dmin[s:s + bs] = d[np.arange(len(d)), imin[s:s + bs]]
    return dmin, imin


def doc(p, part_col):
    rs = [r for r in csv.DictReader(open(p, encoding="utf-8")) if r["phash"]]
    return rs, np.array([int(r["phash"], 16) for r in rs], dtype=np.uint64)


f262, h262 = doc(E0 / "split_f262.csv", "part")
f360, h360 = doc(E0 / "split_f360.csv", "split_byfruit")
part = np.array([r["part"] for r in f262])
species = np.array([r["species"] for r in f262])
te = np.where(part == "test")[0]
summary, pairs = [], []
for name, tgt_idx in (("B1 test→adapt", np.where(part == "adapt")[0]), ("B1 test→oracle_val", np.where(part == "oracle_val")[0]),
                  ("B2 test→Fruits-360", None)):
    hb = h360 if tgt_idx is None else h262[tgt_idx]
    d, i = hamming_min(h262[te], hb)
    rows = {"check": name, "n_test": len(te), "n_ref": len(hb), "hamming_median": float(np.median(d))}
    for t in THRESHOLDS:
        rows[f"n_le_{t}"] = int((d <= t).sum())
        rows[f"frac_le_{t}"] = round(float((d <= t).mean()), 5)
    if tgt_idx is not None:
        same = species[tgt_idx][i] == species[te]
        rows["n_le_6_same_species"] = int(((d <= 6) & same).sum())
        rows["n_le_6_other_species"] = int(((d <= 6) & ~same).sum())
    summary.append(rows)
    print(rows)
    for k in np.where(d <= 10)[0]:
        nb = f360[i[k]] if tgt_idx is None else f262[tgt_idx[i[k]]]
        pairs.append({"check": name, "test_image": f262[te[k]]["path"], "test_species": species[te[k]], "hamming": int(d[k]),
                    "neighbour": nb.get("path", ""), "neighbour_species": nb["species"]})
out = ROOT / "data" / "analysis"
cols = list(dict.fromkeys(k for r in summary for k in r))
with open(out / "cross-leakage.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(summary)
with open(out / "cross-leakage-pairs.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(pairs[0]) if pairs else ["check"])
    w.writeheader()
    w.writerows(pairs)
print("number of pairs ≤10 bits:", len(pairs))
