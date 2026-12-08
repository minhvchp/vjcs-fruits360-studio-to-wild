"""Metrics on the CLEAN test set (2,156 images) for the results.csv rows not yet in data/results-clean-test.csv
(the Group C runs, 2026-12-06). Does NOT overwrite the original file in data/; writes to
data/analysis/results-clean-test-supplement.csv.

Computed exactly as in experiments/scripts/eval_clean_test.py (same compute_metrics function, same list of clean images), reading
the saved probs_<selection>.npz. Before computing the new rows, the script recomputes all 540 old rows and checks that they match
results-clean-test.csv (the maximum absolute deviation is printed; stops if > 1e-5).
Run with the python of experiments/.venv (needs torch, CPU only).
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

from common import ROOT, DATA, OUT, ANALYSIS

sys.path.insert(0, str(ROOT / "experiments" / "scripts"))
from train import compute_metrics  # noqa: E402

COLS = ["target_clean_top1", "target_clean_macro_acc", "target_clean_worst_class_acc", "target_clean_worst5_acc",
       "target_clean_n_collapsed", "target_clean_ece"]


def compute(f: str, clean: set) -> dict:
    z = np.load(f)
    m = np.array([x in clean for x in z["path"]])
    p = torch.from_numpy(z["probs"][m].astype(np.float32))
    y = torch.from_numpy(z["y"][m])
    k = compute_metrics(torch.log(p.clamp_min(1e-8)), y, p.shape[1])
    return {"n_clean_test": int(m.sum()), "target_clean_top1": round(k["top1"], 5),
            "target_clean_macro_acc": round(k["macro_acc"], 5), "target_clean_worst_class_acc": round(k["worst_class_acc"], 5),
            "target_clean_worst5_acc": round(k["worst5_acc"], 5), "target_clean_n_collapsed": k["n_collapsed"],
            "target_clean_ece": round(k["ece"], 5)}


def main():
    candidates = [r["path"] for r in csv.DictReader(open(OUT / "e0" / "clean_test_candidates.csv", encoding="utf-8"))]
    excluded = {r["path"] for r in csv.DictReader(open(DATA / "clean-test-excluded.csv", encoding="utf-8"))
               if r.get("decision", "exclude") == "exclude"}
    clean = set(candidates) - excluded
    npz = {}
    for f in glob.glob(str(OUT / "*" / "*" / "probs_*.npz")):
        npz[(os.path.basename(os.path.dirname(f)), os.path.basename(f)[6:-4])] = f
    res = pd.read_csv(DATA / "results.csv")
    old = pd.read_csv(DATA / "results-clean-test.csv")
    # 1) reproducibility check on the old rows
    dev_max = 0.0
    for _, r in old.iterrows():
        t = compute(npz[(r.exp_id, r.selection)], clean)
        assert t["n_clean_test"] == r.n_clean_test
        dev_max = max(dev_max, max(abs(t[c] - r[c]) for c in COLS))
    print(f"  reproduced {len(old)} old clean-test rows: max absolute deviation {dev_max:.2e}")
    assert dev_max <= 1e-5
    # 2) new rows
    seen = set(zip(old.exp_id, old.selection))
    rows = []
    for _, r in res.iterrows():
        if (r.exp_id, r.selection) in seen:
            continue
        t = compute(npz[(r.exp_id, r.selection)], clean)
        rows.append({"exp_id": r.exp_id, "selection": r.selection, "n_clean_test": t["n_clean_test"],
                     "n_excluded": len(excluded), **{c: t[c] for c in COLS}})
    out = pd.DataFrame(rows)
    out.to_csv(ANALYSIS / "results-clean-test-supplement.csv", index=False)
    print(f"  -> {ANALYSIS / 'results-clean-test-supplement.csv'} ({len(out)} new rows; clean test {len(clean)} images)")


if __name__ == "__main__":
    main()
