"""Compute metrics on the CLEAN Fruit-262 test set from the saved probabilities (probs_<selection>.npz), without re-running the models.

clean_test (clean test) = the candidate images (experiments/outputs/e0/clean_test_candidates.csv, 40 images/species taken from the test part)
            minus the images marked as excluded during manual review in data/clean-test-excluded.csv.
Output: data/results-clean-test.csv (overwritten on every run):
  exp_id, selection, n_clean_test, n_excluded, target_clean_top1, target_clean_macro_acc, target_clean_worst_class_acc, target_clean_worst5_acc, target_clean_n_collapsed, target_clean_ece
Usage: python eval_clean_test.py [experiment ...]   (default: e1)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train import ROOT, E0, EXP_DIR, compute_metrics  # noqa: E402

exps = sys.argv[1:] or ["e1"]
candidates = [r["path"] for r in csv.DictReader(open(E0 / "clean_test_candidates.csv", encoding="utf-8"))]
excluded = {r["path"] for r in csv.DictReader(open(ROOT / "data" / "clean-test-excluded.csv", encoding="utf-8"))
           if r.get("decision", "exclude") == "exclude"}
clean = set(candidates) - excluded
rows = []
for exp in exps:
    for f in sorted((EXP_DIR / "outputs" / exp).glob("*/probs_*.npz")):
        z = np.load(f)
        dd = z["path"]
        m = np.array([x in clean for x in dd])
        p = torch.from_numpy(z["probs"][m].astype(np.float32))
        y = torch.from_numpy(z["y"][m])
        k = compute_metrics(torch.log(p.clamp_min(1e-8)), y, p.shape[1])  # log-probabilities → softmax gives back exactly p
        rows.append({"exp_id": f.parent.name, "selection": f.stem[6:], "n_clean_test": int(m.sum()),
                     "n_excluded": len(excluded), "target_clean_top1": round(k["top1"], 5),
                     "target_clean_macro_acc": round(k["macro_acc"], 5),
                     "target_clean_worst_class_acc": round(k["worst_class_acc"], 5),
                     "target_clean_worst5_acc": round(k["worst5_acc"], 5),
                     "target_clean_n_collapsed": k["n_collapsed"], "target_clean_ece": round(k["ece"], 5)})
with open(ROOT / "data" / "results-clean-test.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} rows; clean test {len(clean)} images (excluded {len(excluded)}/{len(candidates)})")
