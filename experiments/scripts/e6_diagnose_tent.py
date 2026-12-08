"""Diagnosis of the Tent-LN collapse on ConvNeXt-T (E6). Diagnostic only, NOT a main result; lr is not chosen using target labels.

Runs transductive Tent (exactly the E6 configuration) on 1 ConvNeXt checkpoint and tracks, per batch:
mean entropy, number of distinct predicted classes, fraction of the batch predicted as the most frequent class, cumulative accuracy.
Implementation check: lr = 0 must reproduce exactly the accuracy of the base model.
Output: outputs/e6/tent_diagnosis.csv
"""
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import e6_tta as T  # noqa: E402

CK = ["E5-placesgeom-cnxt-LP-FT-byfruit-s0", "E1-ERM-cnxt-LP-FT-byfruit-s0", "E1-ERM-r50-FT-byfruit-s0"]
d = T.load_target()
xt, yt = d["test"]
rows = []
for ck in CK:
    run_dir = next(p for p in (T.EXP_DIR / "outputs").glob(f"*/{ck}") if (p / "model_source-val.pt").exists())
    for lr in (0.0, 0.00025):
        model, cfg = T.build_model(run_dir, len(d["classes"]))
        opt = T.configure_tent(model, cfg["config"]["backbone"])
        for g in opt.param_groups:
            g["lr"] = lr
        correct = total = 0
        for b, ix in enumerate(T.stream(len(xt))):
            lg = T.tent_step(model, opt, T.batch(xt, ix))
            pred = lg.argmax(1).cpu()
            correct += (pred == yt[ix]).sum().item()
            total += len(ix)
            if b % 20 == 0 or b == len(xt) // T.BS:
                count = torch.bincount(pred, minlength=len(d["classes"]))
                rows.append({"checkpoint": ck, "lr": lr, "batch": b, "entropy_mean": round(T.entropy(lg).mean().item(), 4),
                             "n_pred_classes": int((count > 0).sum()), "dominant_class_frac": round(count.max().item() / len(ix), 3),
                             "acc_cumulative": round(correct / total, 4)})
        print(ck, lr, rows[-1])
with open(T.OUT_DIR / "tent_diagnosis.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
