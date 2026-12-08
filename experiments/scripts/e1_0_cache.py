"""E1.0: pack images into uint8 arrays (npy) for fast training, without a multi-process DataLoader on Windows.

Outputs (experiments/cache/):
  f360_100.npy     : N×100×100×3 uint8, every Fruits-360 image of a shared class (same order as split_f360.csv)
  f262_224.npy     : M×224×224×3 uint8, every Fruit-262 image of a shared class (same order as split_f262.csv);
                     preprocessing: resize the short side to 224 (bicubic, antialias), then centre-crop 224×224
  classes.json         : list of the 54 species (label index = position in the list, sorted by name)
"""
from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

EXP_DIR = Path(__file__).resolve().parents[1]
E0 = EXP_DIR / "outputs" / "e0"
CACHE = EXP_DIR / "cache"
CACHE.mkdir(exist_ok=True)
S = 224


def doc_f360(p: str) -> np.ndarray:
    im = Image.open(EXP_DIR / "data" / "fruits-360-100x100" / p).convert("RGB")
    if im.size != (100, 100):
        im = im.resize((100, 100), Image.BICUBIC)
    return np.asarray(im)


def doc_f262(p: str) -> np.ndarray:
    im = Image.open(EXP_DIR / "data" / p).convert("RGB")
    w, h = im.size
    k = S / min(w, h)
    nw, nh = max(S, round(w * k)), max(S, round(h * k))
    im = im.resize((nw, nh), Image.BICUBIC, reducing_gap=3.0)
    x, y = (nw - S) // 2, (nh - S) // 2
    return np.asarray(im.crop((x, y, x + S, y + S)))


def pack(ds: list[str], ham, shape, name: str) -> None:
    out = CACHE / name
    if out.exists():
        print("Already exists:", out)
        return
    arr = np.lib.format.open_memmap(out.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=(len(ds), *shape))
    with ThreadPoolExecutor(12) as ex:
        for i, a in enumerate(ex.map(ham, ds, chunksize=64)):
            arr[i] = a
    arr.flush()
    del arr
    out.with_suffix(".tmp.npy").rename(out)
    print(f"{name}: {len(ds)} images")


def main() -> None:
    f360 = list(csv.DictReader(open(E0 / "split_f360.csv", encoding="utf-8")))
    f262 = list(csv.DictReader(open(E0 / "split_f262.csv", encoding="utf-8")))
    classes = sorted({r["species"] for r in f360})
    assert classes == sorted({r["species"] for r in f262}), "the species sets of the two datasets do not match"
    (CACHE / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=0), encoding="utf-8")
    pack([r["path"] for r in f360], doc_f360, (100, 100, 3), "f360_100.npy")
    pack([r["path"] for r in f262], doc_f262, (S, S, 3), "f262_224.npy")


if __name__ == "__main__":
    main()
