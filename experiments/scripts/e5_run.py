"""E5: comparison of the remedy families that use NO target images (run from 2026-12-03).

Grid: 6 methods × {ConvNeXt-T, ResNet-50} × {FT, LP-FT} × 3 seeds, split 'byfruit' (by-fruit) = 72 runs.
Everything else follows the E1 protocol (train.py); compared with the E1 ERM run of the same backbone/finetune/split/seed.
Family (4) LP/LP-FT is already covered by E1 (ERM + LP, LP-FT). Separating background vs geometry → ablation in E7.
Order: seed in the outermost loop, so that after each round every method is available for one seed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train import run, get_args  # noqa: E402

# augment (augmentation) key → (family, method name in data/results.csv)
METHODS = {
    "cj": ("color-light", "ColorJitter"),
    "wb": ("color-light", "WB-emulator"),
    "augmix": ("color-light", "AugMix-JSD"),
    "placesgeom": ("background", "BG-Places+geom"),
    "mixstyle": ("style-fourier", "MixStyle"),
    "ampmix": ("style-fourier", "AmpMix-Places"),
}
for seed in (0, 1, 2):
    for aug, (family, name) in METHODS.items():
        for bb in ("cnxt", "r50"):
            for ft in ("FT", "LP-FT"):
                run(get_args(["--experiment", "e5", "--family", family, "--method", name, "--augment", aug,
                              "--backbone", bb, "--finetune", ft, "--split", "byfruit", "--seed", str(seed),
                              "--exp-id", f"E5-{aug}-{bb}-{ft}-byfruit-s{seed}"]))
print("E5 COMPLETE")
