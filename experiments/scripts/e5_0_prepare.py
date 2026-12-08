"""E5: one-off preprocessing for the GPU augmentations (uses only SOURCE images + external images, no target images).

Writes to experiments/cache/:
  f360_mask_100.npy  (N×100×100 uint8 0/1)  fruit mask of every Fruits-360 image (same order as split_f360.csv),
                     same mask() function as E2 (threshold 235, morphological opening, small fragments removed, border-connected holes filled).
  f360_wb_map.npy    (N×10×9×3 float16)      10 WB/photo-finishing mapping functions of the WB emulator [afifi2019what]
                     for each image (KNN on the RGB-uv histogram, K=25, sigma=0.25 as in the original code); during training only
                     the degree-2 polynomial multiplication (kernelP9) remains, on the GPU.
  places_train_256.npy (M×256×256×3 uint8)   Places365 TRAINING background pool (odd half, food/plant categories
                     removed), disjoint from the E2 diagnostic pool (even half).
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import e2_forward_bridge as e2  # noqa: E402

CACHE = e2.CACHE


def _one_chunk(args):
    a0, a1 = args
    X = np.load(CACHE / "f360_100.npy", mmap_mode="r")
    if e2._WB is None:
        e2._init_wb()
    W = e2._WB
    nn = np.einsum("ij,ij->i", W.features, W.features)[:, None]
    mask = np.empty((a1 - a0, 100, 100), np.uint8)
    wb = np.empty((a1 - a0, 10, 9, 3), np.float16)
    for j, i in enumerate(range(a0, a1)):
        im = np.asarray(X[i])
        mask[j] = e2.mask(im)
        I = im.astype(np.float64) / 255
        feat = W.encode(W.rgbuv_hist(I))
        D = nn + np.einsum("ij,ij->i", feat, feat) - 2 * W.features.dot(feat.T)
        idH = D.argpartition(W.K, axis=0)[:W.K]
        dH = np.sqrt(np.take_along_axis(D, idH, axis=0))
        w = np.exp(-(dH ** 2) / (2 * W.sigma ** 2))
        w = w / w.sum()
        for kind in range(10):
            mf = sum(np.reshape(np.tile(w, (1, 27)), (W.K, 1, 9, 3)) * W.mappingFuncs[(idH - 1) * 10 + kind, :])
            wb[j, kind] = mf.reshape(9, 3, order="F")
    return a0, mask, wb


def mask_and_wb() -> None:
    if (CACHE / "f360_mask_100.npy").exists() and (CACHE / "f360_wb_map.npy").exists():
        print("Masks + WB already exist")
        return
    n = np.load(CACHE / "f360_100.npy", mmap_mode="r").shape[0]
    M = np.lib.format.open_memmap(CACHE / "f360_mask_100.tmp.npy", mode="w+", dtype=np.uint8, shape=(n, 100, 100))
    W = np.lib.format.open_memmap(CACHE / "f360_wb_map.tmp.npy", mode="w+", dtype=np.float16, shape=(n, 10, 9, 3))
    chunk = [(a, min(n, a + 2000)) for a in range(0, n, 2000)]
    with ProcessPoolExecutor(10) as ex:
        for k, (a0, m, w) in enumerate(ex.map(_one_chunk, chunk)):
            M[a0:a0 + len(m)] = m
            W[a0:a0 + len(w)] = w
            print(f"  {k + 1}/{len(chunk)} blocks", flush=True)
    M.flush()
    W.flush()
    del M, W
    (CACHE / "f360_mask_100.tmp.npy").rename(CACHE / "f360_mask_100.npy")
    (CACHE / "f360_wb_map.tmp.npy").rename(CACHE / "f360_wb_map.npy")


def places() -> None:
    out = CACHE / "places_train_256.npy"
    if out.exists():
        print("Already exists:", out)
        return
    _, ds, _ = e2.bg_pool()
    P = np.lib.format.open_memmap(CACHE / "places_train_256.tmp.npy", mode="w+", dtype=np.uint8, shape=(len(ds), 256, 256, 3))
    for i, p in enumerate(ds):
        b = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        if b.shape[:2] != (256, 256):
            b = cv2.resize(b, (256, 256), interpolation=cv2.INTER_AREA)
        P[i] = b
    P.flush()
    del P
    (CACHE / "places_train_256.tmp.npy").rename(out)
    with open(e2.EXP_DIR / "outputs" / "e5_places_train.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "file"])
        w.writerows((i, p.name) for i, p in enumerate(ds))
    print("Places365 training pool:", len(ds), "images")


if __name__ == "__main__":
    places()
    mask_and_wb()
