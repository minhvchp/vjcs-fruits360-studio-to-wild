"""Export the COMPACT prediction bundle for the public release: experiments/outputs/preds_compact.npz.

The full version (not released, ~2.4 GB) consists of experiments/outputs/<experiment>/<exp_id>/probs_<selection>.npz: float16 probabilities
(27,084 Fruit-262 test images × 54 classes) for each (exp_id, selection). The analysis scripts in paper/scripts/ only need
the predicted class (argmax) of each image, so the compact bundle stores:
  keys       : string array "<exp_id>|<selection>" (N entries)
  pred       : uint8 (N × 27,084) = probs.argmax(1)
  step       : int64 (N) step of the checkpoint
  y          : int16 (27,084) true labels (identical in every file; checked by the script)
  path       : string (27,084) relative image paths (fixed order, identical in every file)

Run (on a machine with the full version):
  python experiments/scripts/export_compact_preds.py --src <full outputs directory>
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(EXP_DIR / "outputs"), help="outputs directory containing probs_*.npz")
    ap.add_argument("--out", default=str(EXP_DIR / "outputs" / "preds_compact.npz"))
    a = ap.parse_args()
    fname = sorted(glob.glob(os.path.join(a.src, "*", "*", "probs_*.npz")))
    assert fname, "no probs_*.npz found"
    keys, preds, step = [], [], []
    y0 = paths0 = None
    for f in fname:
        z = np.load(f)
        if y0 is None:
            y0, paths0 = z["y"], z["path"]
        assert np.array_equal(z["y"], y0) and np.array_equal(z["path"], paths0), f
        keys.append(f"{os.path.basename(os.path.dirname(f))}|{os.path.basename(f)[6:-4]}")
        preds.append(z["probs"].argmax(1).astype(np.uint8))
        step.append(int(z["step"]))
    assert len(set(keys)) == len(keys)
    np.savez_compressed(a.out, keys=np.array(keys), pred=np.stack(preds), step=np.array(step, dtype=np.int64),
                        y=y0.astype(np.int16), path=paths0)
    print(f"{len(keys)} entries -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
