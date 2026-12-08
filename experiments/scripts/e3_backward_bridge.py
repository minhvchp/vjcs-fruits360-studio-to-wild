"""E3: backward bridge: bring Fruit-262 images (CLEAN test set, 2,156 manually reviewed images) back to the "Fruits-360 style"
and measure how much accuracy is recovered. Inference only.

Levels (cumulative):
  L0 orig         : images as in the E1 evaluation (short side 224 + centre crop)
  L1 white-bg    : foreground segmentation with rembg (model 'isnet-general-use', used instead of SAM from the original plan because it needs no
                   prompt), then the background is replaced with white; framing kept as in L0
  L2 tight-crop : + tight square crop around the foreground bounding box (6% margin), white background → the fruit nearly fills the frame as in Fruits-360
  L3 resolution: + downscale to 100×100 (Fruits-360 resolution), then upscale back to 224
Models: all E1 checkpoints (both original and by-fruit splits). Note: the automatic mask can be wrong for images with many fruits/fruit on the plant;
the mask is binarised at 0.5 and its edge softened by ~1 px; the area and the fraction of intermediate alpha are saved to filter
a robustness analysis (mask_ok = 2% ≤ area ≤ 95% and intermediate region < 50% of the foreground area).
Outputs: cache/e3_backward.npy (4×N×224×224×3), outputs/e3/e3_sample.csv, outputs/e3/preview_e3.jpg,
        data/decomposition.csv (bridge = 'E3-backward', factor_set = level; plus rows factor_set='<level>|mask_ok' for the good-mask subset)
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
E0 = EXP_DIR / "outputs" / "e0"
OUT_DIR = EXP_DIR / "outputs" / "e3"
CACHE = EXP_DIR / "cache"
S = 224
LEVELS = ["L0-orig", "L1-white-bg", "L2-tight-crop", "L3-100px"]


def center_crop(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    k = S / min(h, w)
    nh, nw = max(S, round(h * k)), max(S, round(w * k))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    y, x = (nh - S) // 2, (nw - S) // 2
    return img[y:y + S, x:x + S]


def render_images() -> None:
    from PIL import Image
    from rembg import new_session, remove

    dst = CACHE / "e3_backward.npy"
    if dst.exists():
        print("Already exists:", dst)
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = list(csv.DictReader(open(E0 / "clean_test_candidates.csv", encoding="utf-8")))
    excluded = {r["path"] for r in csv.DictReader(open(ROOT / "data" / "clean-test-excluded.csv", encoding="utf-8"))}
    sample = [r for r in candidates if r["path"] not in excluded]
    ses = new_session("isnet-general-use")
    out = np.lib.format.open_memmap(CACHE / "e3_backward.tmp.npy", mode="w+", dtype=np.uint8, shape=(4, len(sample), S, S, 3))
    rows = []
    for j, r in enumerate(sample):
        im = np.asarray(Image.open(EXP_DIR / "data" / r["path"]).convert("RGB"))
        a_mem = np.asarray(remove(Image.fromarray(im), session=ses, only_mask=True), dtype=np.float32) / 255
        fg_frac = float((a_mem > 0.5).mean())
        ambiguous = float(((a_mem > 0.1) & (a_mem < 0.9)).mean()) / max(fg_frac, 1e-6)  # intermediate-alpha region / foreground
        # binarise + soften the edge by ~1 px (avoids semi-transparent "ghost" fruit in crowded scenes)
        k = max(1.0, min(im.shape[:2]) / 224)
        a = cv2.GaussianBlur((a_mem > 0.5).astype(np.float32), (0, 0), k)[..., None]
        white = (a * im + (1 - a) * 255).clip(0, 255).astype(np.uint8)
        out[0, j] = center_crop(im)
        out[1, j] = center_crop(white)
        ys, xs = np.where(a[..., 0] > 0.5)
        if len(ys):
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            c = int(max(y1 - y0, x1 - x0) * 1.12)
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            bg = np.full((c, c, 3), 255, np.uint8)
            top0, left0 = cy - c // 2, cx - c // 2
            sy0, sx0 = max(0, top0), max(0, left0)
            sy1, sx1 = min(im.shape[0], top0 + c), min(im.shape[1], left0 + c)
            dy, dx = sy0 - top0, sx0 - left0
            bg[dy:dy + sy1 - sy0, dx:dx + sx1 - sx0] = white[sy0:sy1, sx0:sx1]
            l2 = cv2.resize(bg, (S, S), interpolation=cv2.INTER_AREA if c > S else cv2.INTER_CUBIC)
        else:
            l2 = out[1, j]
        out[2, j] = l2
        out[3, j] = cv2.resize(cv2.resize(l2, (100, 100), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_LINEAR)
        rows.append({"path": r["path"], "species": r["species"], "mask_area": round(fg_frac, 4),
                     "ambiguous_frac": round(ambiguous, 4), "mask_ok": int(0.02 <= fg_frac <= 0.95 and ambiguous < 0.5)})
        if (j + 1) % 200 == 0:
            print(f"  {j + 1}/{len(sample)}", flush=True)
    out.flush()
    del out
    (CACHE / "e3_backward.tmp.npy").rename(dst)
    with open(OUT_DIR / "e3_sample.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"E3: {len(rows)} images; good masks: {sum(d['mask_ok'] for d in rows)}")


def make_preview() -> None:
    X = np.load(CACHE / "e3_backward.npy", mmap_mode="r")
    rng = random.Random(3)
    row = [np.concatenate([X[k, j] for k in range(4)], 1) for j in rng.sample(range(X.shape[1]), 10)]
    cv2.imwrite(str(OUT_DIR / "preview_e3.jpg"), cv2.cvtColor(np.concatenate(row, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def evaluate() -> None:
    import timm
    import torch
    from train import BACKBONE, SPLIT_NAMES, compute_metrics, predict

    classes = json.loads((CACHE / "classes.json").read_text(encoding="utf-8"))
    code = {l: i for i, l in enumerate(classes)}
    sample = list(csv.DictReader(open(OUT_DIR / "e3_sample.csv", encoding="utf-8")))
    y = torch.tensor([code[r["species"]] for r in sample])
    ok = torch.tensor([r["mask_ok"] == "1" for r in sample])
    X = np.load(CACHE / "e3_backward.npy", mmap_mode="r")
    rows = []
    xs = [torch.from_numpy(np.ascontiguousarray(X[k])) for k in range(4)]
    for p in sorted(p.parent for p in (EXP_DIR / "outputs" / "e1").glob("*/model_source-val.pt")):
        cfg = json.loads((p / "result.json").read_text(encoding="utf-8"))["config"]
        net = timm.create_model(BACKBONE[cfg["backbone"]], pretrained=False, num_classes=len(classes)).cuda()
        net.load_state_dict(torch.load(p / "model_source-val.pt", map_location="cuda"))
        net = net.to(memory_format=torch.channels_last).eval()
        for k in range(4):
            lg, _ = predict(net, xs[k])
            for name, m_sel in ((LEVELS[k], torch.ones_like(ok)), (LEVELS[k] + "|mask_ok", ok)):
                m = compute_metrics(lg[m_sel], y[m_sel], len(classes))
                rows.append({"exp_id": p.name, "backbone": BACKBONE[cfg["backbone"]], "finetune": cfg["finetune"],
                             "split": SPLIT_NAMES[cfg["split"]], "seed": cfg["seed"], "bridge": "E3-backward", "factor_set": name,
                             "n": int(m_sel.sum()), "top1": round(m["top1"], 5), "macro_acc": round(m["macro_acc"], 5)})
        del net
        torch.cuda.empty_cache()
    p = ROOT / "data" / "decomposition.csv"
    keep = [r for r in csv.DictReader(open(p, encoding="utf-8"))] if p.exists() else []
    keep = [r for r in keep if r["bridge"] != "E3-backward"]
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(keep + rows)
    print(f"Wrote {len(rows)} E3 rows to data/decomposition.csv")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("generate", "all"):
        render_images()
        make_preview()
    if step in ("evaluate", "all"):
        evaluate()
