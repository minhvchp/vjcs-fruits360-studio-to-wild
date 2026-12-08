"""Fill in the columns target_worst5_acc (mean of the 5 worst classes) and target_n_collapsed (number of species with acc < 5%) in data/results.csv for rows written before these columns existed.
Computed from data/per-class.csv (same exp_id + selection). Safe to re-run (idempotent).
Run ONLY when no training process is writing to results.csv.
"""
import csv
from collections import defaultdict
from pathlib import Path

DL = Path(__file__).resolve().parents[2] / "data"
acc = defaultdict(list)
for r in csv.DictReader(open(DL / "per-class.csv", encoding="utf-8")):
    if int(r["n_target"]) > 0:
        acc[(r["exp_id"], r["selection"])].append(float(r["target_acc"]))
rows = list(csv.DictReader(open(DL / "results.csv", encoding="utf-8")))
cols = list(rows[0].keys())
if "target_worst5_acc" not in cols:
    cols.insert(cols.index("target_worst_class_acc") + 1, "target_worst5_acc")
if "target_n_collapsed" not in cols:
    cols.insert(cols.index("target_worst5_acc") + 1, "target_n_collapsed")
missing = 0
for r in rows:
    a = sorted(acc.get((r["exp_id"], r["selection"]), []))
    if len(a) < 5:
        missing += 1
        continue
    if not r.get("target_worst5_acc"):
        r["target_worst5_acc"] = round(sum(a[:5]) / 5, 5)
    if r.get("target_n_collapsed") in (None, ""):
        r["target_n_collapsed"] = sum(x < 0.05 for x in a)
with open(DL / "results.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f"Filled in worst5 + n_collapsed for {len(rows) - missing}/{len(rows)} rows; missing per-class data: {missing}")
