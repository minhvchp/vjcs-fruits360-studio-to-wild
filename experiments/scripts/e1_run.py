"""E1: ERM baseline: 3 backbones × {original split, by-fruit ('byfruit') split} × 3 seeds, full fine-tuning (FT).
Runs sequentially; configurations that already have outputs/e1/<exp_id>/result.json are skipped (can be resumed after an interruption).
Order: seed first, so that a complete round of the 6 configurations is available as early as possible.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train import run, get_args  # noqa: E402

for seed in (0, 1, 2):
    for bb in ("r50", "cnxt", "deit"):
        for split in ("byfruit", "orig"):
            run(get_args(["--backbone", bb, "--split", split, "--seed", str(seed)]))
print("E1 COMPLETE")
