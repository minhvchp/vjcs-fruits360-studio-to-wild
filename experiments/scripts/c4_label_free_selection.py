"""C4: checkpoint selection WITHOUT target labels. Recomputed from preds_per_step.npz only, no GPU needed.

Every run that has this file (all runs after 2026-12-04): at each evaluation step (750/1500/2250/3000), computed on a fixed set of 5,000
'adapt' images (NO labels):
  entropy  : mean prediction entropy (choose the SMALLEST);
  IM       : mean entropy − entropy of the mean prediction (choose the SMALLEST; = −mutual information);
  SND      [saito2021tune]: L2-normalised softmax probabilities → S = f fᵀ, diagonal removed, row-wise softmax with τ = 0.05,
             mean entropy of the neighbour distribution (choose the LARGEST).
Compared with source-val (the main selection), oracle-lite (oracle_val labels) and the final checkpoint, using top-1 on Fruit-262 test.
Output: data/analysis/c4-label-free-selection.csv (one row per run × criterion).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent


def snd(p: torch.Tensor, tau: float = 0.05) -> float:
    f = torch.nn.functional.normalize(p.double(), dim=1)
    s = f @ f.T / tau
    s.fill_diagonal_(-float("inf"))
    q = s.softmax(1)
    return float(-(q * torch.log(q + 1e-12)).sum(1).mean())


def index(p: np.ndarray) -> dict:
    t = torch.from_numpy(p.astype(np.float32)).clamp_min(1e-12)
    t = t / t.sum(1, keepdim=True)
    ent = float(-(t * t.log()).sum(1).mean())
    pm = t.mean(0)
    return {"entropy": ent, "IM": ent - float(-(pm * pm.log()).sum()), "SND": snd(t)}


rows = []
for f in sorted(EXP_DIR.glob("outputs/*/*/preds_per_step.npz")):
    z = np.load(f)
    res = json.loads((f.parent / "result.json").read_text(encoding="utf-8"))
    step = list(z["step"])
    acc = (z["pred"] == z["y"][None]).mean(1)
    cs = [index(z["probs_adapt"][i]) for i in range(len(step))]
    picks = {"source-val": res["selected_steps"]["source-val"], "oracle-lite": res["selected_steps"]["oracle-lite"], "last": step[-1],
            "entropy": step[int(np.argmin([c["entropy"] for c in cs]))],
            "IM": step[int(np.argmin([c["IM"] for c in cs]))],
            "SND": step[int(np.argmax([c["SND"] for c in cs]))]}
    r = res["result_rows"][0]
    for aug, b in picks.items():
        rows.append({"exp_id": res["exp_id"], "method": r["method"], "backbone": r["backbone"], "finetune": r["finetune"],
                     "seed": r["seed"], "family": r["family"], "criterion": aug, "picked_step": int(b),
                     "target_top1": round(float(acc[step.index(b)]), 5), "oracle_top1_best": round(float(acc.max()), 5),
                     **{f"{k}@{bb}": round(c[k], 5) for bb, c in zip(step, cs) for k in c}})
d = pd.DataFrame(rows)
d.to_csv(ROOT / "data" / "analysis" / "c4-label-free-selection.csv", index=False)
d["loss"] = d["oracle_top1_best"] - d["target_top1"]
print(d.groupby(["method", "backbone", "finetune", "criterion"]).agg(n=("seed", "size"), top1=("target_top1", "mean"),
                                                                    loss=("loss", "mean")).round(4).to_string())
