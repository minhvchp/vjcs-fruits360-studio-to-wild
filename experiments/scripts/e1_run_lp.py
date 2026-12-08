"""E1 extension (merged with E8): LP and LP-FT axis for 3 backbones × 2 splits × 3 seeds, same protocol as E1-FT.
Rationale (2026-12-02): diagnostics showed that ResNet-50 FT collapses on Fruit-262 (3.8%) while LP keeps 27.4%
at a comparable source accuracy → the fine-tuning axis is a major factor and must be measured with all seeds.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train import run, get_args  # noqa: E402

for ft in ("LP", "LP-FT"):
    for seed in (0, 1, 2):
        for bb in ("r50", "cnxt", "deit"):
            for split in ("byfruit", "orig"):
                run(get_args(["--backbone", bb, "--split", split, "--seed", str(seed), "--finetune", ft]))
print("E1-LP COMPLETE")
