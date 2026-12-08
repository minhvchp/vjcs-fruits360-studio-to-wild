"""E7: ablation (run from 2026-12-04).

  (a) Components of BG-Places+geom (uses NO target images, reported in the same table as E5):
      'places'      = BG-Places-only: Places background replacement, fruit position/size unchanged (1 fruit);
      'geom' = geom-only: 1–3 copies of the fruit with random scale/position/flip on a WHITE BACKGROUND.
      Everything else (mask, p(keep original image) 0.2, Places training pool) is identical to E5 'placesgeom'.
      × {ConvNeXt-T, ResNet-50} × {FT, LP-FT} × 3 seeds, split 'byfruit' = 24 runs.
  (b) T3A (inductive + transductive) on top of the 24 E6 UDA checkpoints (DANN/LMMD × ERM/BG+geom) → 48
      adaptation runs. Uses unlabelled Fruit-262 images → reported separately, like E6.
Order: (b) first (cheap), then (a) with seed in the outermost loop.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import e6_tta  # noqa: E402
from train import EXP_DIR, run, get_args  # noqa: E402


e6_tta.main(pattern=r"^E6-(dann|lmmd)-(erm|placesgeom)-(cnxt|r50)-LP-FT-byfruit-s\d$", exps=("e6",), ttas=("t3a",),
            prefix="E7", out_root=EXP_DIR / "outputs" / "e7")

METHODS = {"places": "BG-Places-only", "geom": "geom-only"}
for seed in (0, 1, 2):
    for aug, name in METHODS.items():
        for bb in ("cnxt", "r50"):
            for ft in ("FT", "LP-FT"):
                exp_id = f"E7-{aug}-{bb}-{ft}-byfruit-s{seed}"
                if (EXP_DIR / "outputs" / "e7" / exp_id / "result.json").exists():
                    continue
                run(get_args(["--experiment", "e7", "--family", "background", "--method", name, "--augment", aug,
                              "--backbone", bb, "--finetune", ft, "--split", "byfruit", "--seed", str(seed),
                              "--exp-id", exp_id]))
print("E7 COMPLETE")
