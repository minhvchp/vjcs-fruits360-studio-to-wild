"""E6: UDA + TTA (run from 2026-12-04). Uses UNLABELLED Fruit-262 images → reported separately from E5.

  (a) TTA: e6_tta.py: BN-adapt (R50 only), Tent, T3A × inductive/transductive on 24 checkpoints
      {ERM (E1), BG-Places+geom (E5)} × {ConvNeXt-T, ResNet-50} × {FT, LP-FT} × 3 seeds, by-fruit split.
  (b) UDA (inductive: adapt on 'adapt', evaluate on 'test'): {DANN, LMMD} × {no augmentation, background+geometry}
      × {ConvNeXt-T, ResNet-50} × LP-FT × 3 seeds = 24 runs. Transductive UDA is not run (budget limit); stated in the paper.
UDA order: seed in the outermost loop.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import e6_tta  # noqa: E402
from train import run, get_args  # noqa: E402


e6_tta.main()

UDA = {"dann": ("DANN", 1.0), "lmmd": ("LMMD", 0.5)}
TC = {"none": "", "placesgeom": "BG-Places+geom+"}
for seed in (0, 1, 2):
    for u, (name, w) in UDA.items():
        for aug, prefix in TC.items():
            for bb in ("cnxt", "r50"):
                run(get_args(["--experiment", "e6", "--family", "uda", "--method", prefix + name, "--setting", "inductive",
                              "--uda", u, "--uda-w", str(w), "--augment", aug, "--backbone", bb, "--finetune", "LP-FT",
                              "--split", "byfruit", "--seed", str(seed),
                              "--exp-id", f"E6-{u}-{'erm' if aug == 'none' else aug}-{bb}-LP-FT-byfruit-s{seed}"]))
print("E6 COMPLETE")
