"""Group C: additional GPU experiments (run from 2026-12-04).

Order (cheap runs, and runs needed for the manuscript revision, first):
  C5  ERM with strong RandomResizedCrop (area 0.08–1) × {cnxt, r50} × {FT, LP-FT} × seed 0–2         (12 runs)
  C2  Using target labels (REFERENCE POINT, reported separately; labels come from the 'adapt' part, 'test' is NOT touched):
      (i)  upper bound: labelled target images only, the whole of 'adapt' × {cnxt, r50} × FT × seed 0–2       (6)
      (ii) joint k-shot: Fruits-360 + k target images/species, k ∈ {1,5,10,25,50}, cnxt LP-FT, seed 0–2     (15)
      (iii) target-only k-shot: k ∈ {1,5,10,25,50}, cnxt LP-FT, seed 0–2                                   (15)
  C1  Seeds 3–9 added (10 seeds in total) for the main configurations, same protocol and exp_id as the originals:
      ERM (E1) and BG-Places+geom (E5) × {cnxt, r50} × {FT, LP-FT}; BG+geom+LMMD and LMMD-ERM (E6) × {cnxt, r50} × LP-FT;
      BG-only, geom-only (E7) × cnxt × {FT, LP-FT}                                                          (112)
Every new run also saves preds_per_step.npz (for C4: label-free checkpoint selection, computed later on CPU).
C3 (CLIP/DINOv2), C6 (SAR/SHOT) and C8 (FruitNet) are in separate scripts.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train import EXP_DIR, run, get_args  # noqa: E402

JOBS = []  # (group label, argv)


def add(group, exp, exp_id, *argv):
    JOBS.append((group, ["--experiment", exp, "--split", "byfruit", "--exp-id", exp_id, *argv]))


for s in (0, 1, 2):
    for bb in ("cnxt", "r50"):
        for ft in ("FT", "LP-FT"):
            add("C5", "c5", f"C5-ERM-rrc008-{bb}-{ft}-byfruit-s{s}", "--family", "geometry-baseline",
                 "--method", "ERM-RRC0.08", "--rrc-min", "0.08", "--backbone", bb, "--finetune", ft, "--seed", str(s))
for s in (0, 1, 2):
    for bb in ("cnxt", "r50"):
        add("C2", "c2", f"C2-tgtonly-full-{bb}-FT-byfruit-s{s}", "--family", "target-labeled", "--method",
             "Target-only-full", "--setting", "target-labeled", "--target-labels", "-1", "--target-only", "1",
             "--backbone", bb, "--finetune", "FT", "--seed", str(s))
    for k in (1, 5, 10, 25, 50):
        add("C2", "c2", f"C2-srctgt-k{k}-cnxt-LP-FT-byfruit-s{s}", "--family", "target-labeled", "--method",
             f"Source+target-{k}shot", "--setting", "target-labeled", "--target-labels", str(k),
             "--backbone", "cnxt", "--finetune", "LP-FT", "--seed", str(s))
        add("C2", "c2", f"C2-tgtonly-k{k}-cnxt-LP-FT-byfruit-s{s}", "--family", "target-labeled", "--method",
             f"Target-only-{k}shot", "--setting", "target-labeled", "--target-labels", str(k), "--target-only", "1",
             "--backbone", "cnxt", "--finetune", "LP-FT", "--seed", str(s))
for s in range(3, 10):
    for bb in ("cnxt", "r50"):
        for ft in ("FT", "LP-FT"):
            add("C1", "e1", f"E1-ERM-{bb}-{ft}-byfruit-s{s}", "--family", "erm", "--method", "ERM",
                 "--backbone", bb, "--finetune", ft, "--seed", str(s))
            add("C1", "e5", f"E5-placesgeom-{bb}-{ft}-byfruit-s{s}", "--family", "background", "--method",
                 "BG-Places+geom", "--augment", "placesgeom", "--backbone", bb, "--finetune", ft, "--seed", str(s))
        for aug, name in (("placesgeom", "BG-Places+geom+LMMD"), ("none", "LMMD")):
            add("C1", "e6", f"E6-lmmd-{'erm' if aug == 'none' else aug}-{bb}-LP-FT-byfruit-s{s}", "--family", "uda",
                 "--method", name, "--setting", "inductive", "--uda", "lmmd", "--uda-w", "0.5", "--augment", aug,
                 "--backbone", bb, "--finetune", "LP-FT", "--seed", str(s))
    for aug, name in (("places", "BG-Places-only"), ("geom", "geom-only")):
        for ft in ("FT", "LP-FT"):
            add("C1", "e7", f"E7-{aug}-cnxt-{ft}-byfruit-s{s}", "--family", "background", "--method", name,
                 "--augment", aug, "--backbone", "cnxt", "--finetune", ft, "--seed", str(s))

if __name__ == "__main__":
    print(len(JOBS), "runs;", {g: sum(1 for v in JOBS if v[0] == g) for g in ("C5", "C2", "C1")}, flush=True)
    for _, argv in JOBS:
        run(get_args(argv))
    print("GROUP C COMPLETE")
