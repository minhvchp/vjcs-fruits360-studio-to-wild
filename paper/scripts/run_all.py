"""Re-run the whole result analysis (no training, no GPU, ~2 minutes).

    PYTHONIOENCODING=utf-8 experiments/.venv/Scripts/python.exe paper/scripts/run_all.py

Order: clean_test_supplement.py (data/analysis/results-clean-test-supplement.csv, for the Group C runs)
     -> stat_tests.py (data/analysis/stat-tests.csv) -> tables.py (paper/tables/*.tex) -> figures.py (paper/figures/*)
     -> compare_04_12.py (data/analysis/comparison-04-12.csv + printed summary numbers for the write-up).
The bootstrap uses the fixed seed 2026, so a re-run gives exactly the same numbers. Updated 2026-12-06 (Group C).
[Public release] clean_test_supplement.py needs the full probability files probs_*.npz (not released); if they are missing, this step is skipped and
the bundled results-clean-test-supplement.csv is used. The remaining steps use the compact bundle outputs/preds_compact.npz (see common.py).
"""
import runpy
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from common import has_full_npz  # noqa: E402

for f in ("clean_test_supplement.py", "stat_tests.py", "tables.py", "figures.py", "compare_04_12.py"):
    if f == "clean_test_supplement.py" and not has_full_npz():
        print(f"=== {f}: SKIPPED (full probs_*.npz not available; using the bundled data/analysis/results-clean-test-supplement.csv)")
        continue
    print(f"=== {f}")
    runpy.run_path(str(SCRIPT_DIR / f), run_name="__main__")
