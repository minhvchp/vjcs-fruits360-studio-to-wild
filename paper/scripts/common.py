"""Shared helpers for the result analysis. Only READS data in data/ and experiments/outputs/.

Run everything: experiments/.venv/Scripts/python.exe paper/scripts/run_all.py
(order: clean_test_supplement.py -> stat_tests.py -> tables.py -> figures.py). No training, no GPU needed.
Updated 2026-12-06 (Group C): the number of seeds per configuration is no longer fixed at 3 (C1: seeds 0–9 for the main configurations);
the clean-test metrics of the new runs come from data/analysis/results-clean-test-supplement.csv (computed by clean_test_supplement.py).
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "experiments" / "outputs"
TABLES = ROOT / "paper" / "tables"
FIGS = ROOT / "paper" / "figures"
ANALYSIS = DATA / "analysis"          # intermediate CSVs + reports (new files; the original CSVs are never modified)
for p in (TABLES, FIGS, ANALYSIS):
    p.mkdir(parents=True, exist_ok=True)

BB = {"resnet50.tv2_in1k": "R50", "convnext_tiny.fb_in1k": "CNXT", "deit_small_patch16_224.fb_in1k": "DeiT",
      "ViT-B-16.openai (open_clip)": "CLIP-B16", "vit_base_patch14_dinov2.lvd142m": "DINOv2-B14"}
BB_NAME = {"R50": "ResNet-50", "CNXT": "ConvNeXt-T", "DeiT": "DeiT-S"}
CONFIGS4 = [("CNXT", "FT"), ("CNXT", "LP-FT"), ("R50", "FT"), ("R50", "LP-FT")]
LP_STEPS = {750, 1500}   # LP-FT: 3000 steps, the first half (step <= 1500) is the LP phase
METRICS = ["source_acc", "target_top1", "target_macro_acc", "target_worst5_acc", "target_n_collapsed", "target_ece",
          "target_clean_top1", "train_gpu_hours", "infer_ms_per_img"]


def load_results() -> pd.DataFrame:
    """results.csv joined with results-clean-test.csv (+ the supplement for the Group C runs) on exp_id+selection, 1:1
    + extra columns: bb, picked_step, lp_phase_pick."""
    d = pd.read_csv(DATA / "results.csv")
    t = pd.read_csv(DATA / "results-clean-test.csv")
    f_bs = ANALYSIS / "results-clean-test-supplement.csv"
    if f_bs.exists():
        t = pd.concat([t, pd.read_csv(f_bs)], ignore_index=True)
    assert not t.duplicated(["exp_id", "selection"]).any()
    d = d.merge(t, on=["exp_id", "selection"], how="left", validate="1:1")
    assert d["target_clean_top1"].notna().all()
    d["bb"] = d["backbone"].map(BB)
    step = picked_step()
    # selected step of the training checkpoint; for TTA, that of the base checkpoint (source-val)
    def _picked(r):
        if r["family"] == "tta":
            base = tta_base(r["exp_id"])
            return step.get((base, "source-val"), np.nan)
        return step.get((r["exp_id"], r["selection"]), np.nan)
    d["picked_step"] = d.apply(_picked, axis=1)
    d["lp_phase_pick"] = (d["finetune"] == "LP-FT") & d["picked_step"].isin(LP_STEPS)
    return d


def tta_base(exp_id: str) -> str:
    """E6-t3a-ind-E1-ERM-r50-FT-byfruit-s0 -> E1-ERM-r50-FT-byfruit-s0 ; E7-t3a-tra-E6-lmmd-... -> E6-lmmd-..."""
    p = exp_id.split("-")
    return "-".join(p[3:])


_STEPS = None


def picked_step() -> dict:
    """{(exp_id, selection): step} from result.json (key 'selected_steps') of every training run."""
    global _STEPS
    if _STEPS is None:
        _STEPS = {}
        for f in glob.glob(str(OUT / "*" / "*" / "result.json")):
            j = json.load(open(f, encoding="utf-8"))
            if "selected_steps" in j and j["selected_steps"]:
                e = j["exp_id"] or os.path.basename(os.path.dirname(f))
                for s, b in j["selected_steps"].items():
                    _STEPS[(e, s)] = b
    return _STEPS


def history(exp_id: str) -> list[dict]:
    f = glob.glob(str(OUT / "*" / exp_id / "result.json"))
    assert len(f) == 1, exp_id
    return json.load(open(f[0], encoding="utf-8"))["history"]


_NPZ = None


def npz_path(exp_id: str, selection: str) -> str:
    global _NPZ
    if _NPZ is None:
        _NPZ = {}
        for f in glob.glob(str(OUT / "*" / "*" / "probs_*.npz")):
            _NPZ[(os.path.basename(os.path.dirname(f)), os.path.basename(f)[6:-4])] = f
    return _NPZ[(exp_id, selection)]


# [Public release] If the full probs_*.npz files are not available (not released, ~2.4 GB), read the compact bundle outputs/preds_compact.npz
# (argmax of exactly those files; created with experiments/scripts/export_compact_preds.py). The results are identical.
COMPACT_NPZ = OUT / "preds_compact.npz"
_COMPACT = None


_FULL = None


def has_full_npz() -> bool:
    global _FULL
    if _FULL is None:
        _FULL = bool(glob.glob(str(OUT / "*" / "*" / "probs_*.npz")))
    return _FULL


def _compact() -> dict:
    global _COMPACT
    if _COMPACT is None:
        z = np.load(COMPACT_NPZ)
        _COMPACT = {"ix": {tuple(k.split("|", 1)): i for i, k in enumerate(z["keys"])}, "pred": z["pred"],
                "y": z["y"].astype(np.int64), "path": z["path"]}
    return _COMPACT


def correct_per_image(exp_id: str, selection: str = "source-val") -> np.ndarray:
    """Boolean correct/incorrect vector per image on Fruit-262 test (27,084 images, fixed order as in the npz)."""
    if not has_full_npz():
        g = _compact()
        return g["pred"][g["ix"][(exp_id, selection)]] == g["y"]
    z = np.load(npz_path(exp_id, selection))
    return z["probs"].argmax(1) == z["y"]


def image_order() -> tuple[np.ndarray, np.ndarray]:
    if not has_full_npz():
        g = _compact()
        return g["path"], g["y"]
    z = np.load(npz_path("E1-ERM-r50-FT-byfruit-s0", "source-val"))
    return z["path"], z["y"]


# ---------- formatting ----------
def ms(x: pd.Series, pct: bool = True, nd: int = 1) -> tuple[float, float]:
    k = 100.0 if pct else 1.0
    return float(x.mean() * k), float(x.std(ddof=1) * k)


def fmt(m: float, s: float, nd: int = 1, bold: bool = False) -> str:
    if np.isnan(m):
        return "--"
    v = f"{m:.{nd}f}"
    if bold:
        v = r"\textbf{" + v + "}"
    return f"{v}$\\pm${s:.{nd}f}"


def write_table(name: str, content: str) -> None:
    (TABLES / name).write_text(content, encoding="utf-8")
    print("  ->", TABLES / name)
