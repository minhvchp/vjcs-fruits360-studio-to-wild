"""E1b: ResNet-50 FT ablation (because FT collapses on Fruit-262 in E1):
  (1) ERM-bnfrozen : FT, but BN keeps the ImageNet statistics (eval mode); gamma/beta are still learned → tests the BN-statistics hypothesis
  (2) ERM-lr1e-5   : FT with lr 1e-5 (head 1e-4)                                                    → answers "is the baseline badly configured?"
2 splits × 3 seeds per variant; same protocol as E1 for everything else.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train import run, get_args  # noqa: E402

VARIANTS = {"ERM-bnfrozen": ["--bn-frozen", "1"], "ERM-lr1e-5": ["--lr", "1e-5"]}
for seed in (0, 1, 2):
    for name, add in VARIANTS.items():
        for split in ("byfruit", "orig"):
            run(get_args(["--experiment", "e1b", "--family", "erm-ablation", "--method", name, "--backbone", "r50",
                          "--split", split, "--seed", str(seed)] + add))
print("E1b COMPLETE")
