"""Quick diagnosis (does not write to data/): Fruit-262 test accuracy of one ERM checkpoint
  (a) as it is after training (source BN statistics)
  (b) after recomputing the BN statistics on the 'adapt' part of Fruit-262 (no labels used), i.e. BN-adapt (TTA/UDA family).
Usage: python diagnose_bn.py <exp_id> [experiment=e1]
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train import BACKBONE, CACHE, E0, EXP_DIR, normalize_img, compute_metrics, predict, load_data, to_224  # noqa: E402

exp_id = sys.argv[1]
exp = sys.argv[2] if len(sys.argv) > 2 else "e1"
out = EXP_DIR / "outputs" / exp / exp_id
cfg = json.loads((out / "result.json").read_text(encoding="utf-8"))["config"]
d = load_data(cfg["split"])
model = timm.create_model(BACKBONE[cfg["backbone"]], pretrained=False, num_classes=len(d["classes"])).cuda()
model.load_state_dict(torch.load(out / "model_source-val.pt", map_location="cuda"))
model = model.to(memory_format=torch.channels_last)

lg, _ = predict(model, d["tgt_test"][0])
print("(a) source BN      :", round(compute_metrics(lg, d["tgt_test"][1], len(d["classes"]))["top1"], 4))

f262 = list(csv.DictReader(open(E0 / "split_f262.csv", encoding="utf-8")))
ix = np.array([i for i, r in enumerate(f262) if r["part"] == "adapt"])
x_ad = torch.from_numpy(np.ascontiguousarray(np.load(CACHE / "f262_224.npy", mmap_mode="r")[ix]))
bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
if not bns:
    print("Backbone has no BN; skipping (b).")
    sys.exit()
for m in bns:
    m.reset_running_stats()
    m.momentum = None  # cumulative average
model.train()
with torch.no_grad():
    perm = torch.randperm(len(x_ad), generator=torch.Generator().manual_seed(0))
    for i in range(0, len(x_ad), 256):
        xb = normalize_img(to_224(x_ad[perm[i:i + 256]].cuda()))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(xb)
lg, _ = predict(model, d["tgt_test"][0])
print("(b) BN-adapt (adapt):", round(compute_metrics(lg, d["tgt_test"][1], len(d["classes"]))["top1"], 4))
