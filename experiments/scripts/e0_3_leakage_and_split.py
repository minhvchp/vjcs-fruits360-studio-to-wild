"""E0.3: measure the train/test leakage of Fruits-360 and build the splits.

1. Perceptual hash (64-bit pHash) for every Fruits-360 image in a shared class and every Fruit-262 image in a shared class.
2. Leakage of the original Fruits-360 split: for each Test image, the smallest Hamming distance to a Training image of the SAME Fruits-360 class.
3. Split Fruits-360:
   - 'orig'  : Training → train (random 10% → val, as is common practice), Test → test.
   - 'byfruit' : split by BLOCKS so that test images have no "neighbours" in train:
       * species with ≥3 F360 classes (≥3 different fruits/varieties): hold out whole classes for test (~25%, ≥1), 1 class for val, the rest for train
         → test = unseen fruit.
       * species with 2 classes: 1 class for test; val = the last block of consecutive frames of each train-class video.
       * species with 1 class: split by blocks of consecutive frames within each video (train 0–70%, gap, val 72–80%,
         gap, test 82–100% of the index range) → test = unseen viewpoints of the same fruit.
4. Fruit-262 split (shared classes): group near-duplicate images (Hamming ≤ DUP_THR) within the same class into clusters; assign each whole cluster
   to one part: test 50% · adapt 40% (unlabelled, for UDA/TTA) · oracle_val 10% (labelled, only for oracle-lite).
Outputs: experiments/outputs/e0/{hash_f360.csv, hash_f262.csv, split_f360.csv, split_f262.csv}
        data/e0-leakage.csv (per-class leakage summary), and a printed summary.
"""
from __future__ import annotations

import csv
import io
import math
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
F360 = EXP_DIR / "data" / "fruits-360-100x100"
F262 = EXP_DIR / "data" / "fruits262"
OUT_DIR = EXP_DIR / "outputs" / "e0"
SEED = 2026
DUP_THR = 6  # Hamming ≤ 6 / 64 bits counts as a near-duplicate


def _phash_file(paths: str) -> int:
    import imagehash
    from PIL import Image
    with Image.open(F360 / paths) as im:
        return int(str(imagehash.phash(im.convert("RGB"))), 16)


def _phash_bytes(b: bytes) -> int:
    import imagehash
    from PIL import Image
    try:
        with Image.open(io.BytesIO(b)) as im:
            return int(str(imagehash.phash(im.convert("RGB"))), 16)
    except Exception:
        return -1


def hamming_min(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each element of a (uint64), the smallest Hamming distance to the set b."""
    if len(b) == 0:
        return np.full(len(a), 64)
    # popcount via a 16-bit lookup table, processed in batches to bound RAM
    popcount = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)
    out = np.empty(len(a), dtype=np.int64)
    chunk = max(1, 2_000_000 // max(1, len(b)))
    for s in range(0, len(a), chunk):
        x = np.bitwise_xor(a[s:s + chunk, None], b[None, :])
        bits = popcount[x.view(np.uint16)].reshape(x.shape[0], x.shape[1], 4).sum(axis=2, dtype=np.int64)
        out[s:s + chunk] = bits.min(axis=1)
    return out


def read_class_map() -> dict[str, str]:
    m = {}
    for r in csv.DictReader(open(ROOT / "data" / "class-mapping.csv", encoding="utf-8")):
        if r["decision"] == "keep":
            m[r["f360_class"]] = r["f262_class"]
    return m


def step_hash_f360(class_map):
    images = [r for r in csv.DictReader(open(OUT_DIR / "f360_images.csv", encoding="utf-8")) if r["class"] in class_map]
    with ProcessPoolExecutor() as ex:
        h = list(ex.map(_phash_file, [r["path"] for r in images], chunksize=512))
    for r, v in zip(images, h):
        r["phash"] = v
        r["species"] = class_map[r["class"]]
    return images


def step_leakage(images):
    per_class = defaultdict(lambda: {"Training": [], "Test": []})
    for r in images:
        per_class[r["class"]][r["split"]].append(r["phash"])
    rows, everything = [], []
    for classes, v in sorted(per_class.items()):
        tr = np.array(v["Training"], dtype=np.uint64)
        te = np.array(v["Test"], dtype=np.uint64)
        d = hamming_min(te, tr)
        everything.append(d)
        rows.append([classes, len(te), int(np.median(d)), round(float((d == 0).mean()), 4),
                     round(float((d <= 4).mean()), 4), round(float((d <= DUP_THR).mean()), 4)])
    d = np.concatenate(everything)
    with open(ROOT / "data" / "e0-leakage.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["f360_class", "n_test", "hamming_min_median", "frac_d0", "frac_d_le_4", f"frac_d_le_{DUP_THR}"])
        w.writerows(rows)
        w.writerow(["TOTAL", len(d), int(np.median(d)), round(float((d == 0).mean()), 4),
                    round(float((d <= 4).mean()), 4), round(float((d <= DUP_THR).mean()), 4)])
    print(f"[Leakage, original split] {len(d)} Test images: median min Hamming = {int(np.median(d))}; "
          f"d=0: {100*(d==0).mean():.1f}%; d≤4: {100*(d<=4).mean():.1f}%; d≤{DUP_THR}: {100*(d<=DUP_THR).mean():.1f}%")


def step_split_f360(images):
    rng = random.Random(SEED)
    # original split
    train_orig = [r for r in images if r["split"] == "Training"]
    for r in images:
        r["split_orig"] = "test" if r["split"] == "Test" else "train"
    for r in rng.sample(train_orig, k=len(train_orig) // 10):
        r["split_orig"] = "val"
    # by-fruit ('byfruit') block split
    classes_by_species = defaultdict(set)
    for r in images:
        classes_by_species[r["species"]].add(r["class"])
    class_role, kind = {}, {}
    for species, ls in sorted(classes_by_species.items()):
        ls = sorted(ls)
        rng.shuffle(ls)
        if len(ls) >= 3:
            n_test = max(1, round(0.25 * len(ls)))
            for i, l in enumerate(ls):
                class_role[l] = "test" if i < n_test else ("val" if i == n_test else "train")
            kind[species] = "unseen-fruit"
        elif len(ls) == 2:
            class_role[ls[0]], class_role[ls[1]] = "test", "train+block-val"
            kind[species] = "unseen-fruit(val=frame-block)"
        else:
            class_role[ls[0]] = "frame-block"
            kind[species] = "unseen-viewpoint"
    # index range per video (class, prefix), Training+Test combined
    runs = defaultdict(list)
    for r in images:
        runs[(r["class"], r["prefix"])].append(int(r["index"]))
    runs = {k: (min(v), max(v)) for k, v in runs.items()}
    for r in images:
        vt = class_role[r["class"]]
        chunk, hi = runs[(r["class"], r["prefix"])]
        p = (int(r["index"]) - chunk) / max(1, hi - chunk)
        if vt in ("train", "val", "test"):
            r["split_byfruit"] = vt
        elif vt == "train+block-val":
            r["split_byfruit"] = "train" if p < 0.70 else ("val" if 0.72 <= p < 0.90 else "drop")
        else:  # frame-block
            r["split_byfruit"] = ("train" if p < 0.70 else "val" if 0.72 <= p < 0.80
                               else "test" if p >= 0.82 else "drop")
        if r["prefix"] == "?":
            r["split_byfruit"] = "drop"
        r["byfruit_type"] = kind[r["species"]]
    with open(OUT_DIR / "split_f360.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "f360_class", "species", "prefix", "index", "phash", "split_orig", "split_byfruit", "byfruit_type"])
        for r in images:
            w.writerow([r["path"], r["class"], r["species"], r["prefix"], r["index"], f"{r['phash']:016x}",
                        r["split_orig"], r["split_byfruit"], r["byfruit_type"]])
    # leakage check of the block split: test vs train of the same species
    by_species = defaultdict(lambda: defaultdict(list))
    for r in images:
        by_species[r["species"]][r["split_byfruit"]].append(r["phash"])
    d = np.concatenate([hamming_min(np.array(v["test"], dtype=np.uint64), np.array(v["train"], dtype=np.uint64))
                        for v in by_species.values() if v["test"]])
    count = defaultdict(int)
    for r in images:
        count[r["split_byfruit"]] += 1
    print(f"[Block split] {dict(count)}; species by type: { {k: list(kind.values()).count(k) for k in set(kind.values())} }")
    print(f"[Leakage, block split] test vs train of the same species: median min Hamming = {int(np.median(d))}; "
          f"d≤4: {100*(d<=4).mean():.1f}%; d≤{DUP_THR}: {100*(d<=DUP_THR).mean():.1f}%")


def step_f262(class_map):
    import pyarrow.parquet as pq
    shared_species = set(class_map.values())
    name = {int(r["id"]): r["name"] for r in csv.DictReader(open(OUT_DIR / "f262_classes.csv", encoding="utf-8"))}
    item, bytes_ = [], []
    for p in sorted(F262.glob("train-*.parquet")):
        pf = pq.ParquetFile(p)
        row = 0
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["image", "label"])
            labs = t.column("label").to_pylist()
            imgs = t.column("image").to_pylist()
            for i, (lab, im) in enumerate(zip(labs, imgs)):
                if name[lab] in shared_species:
                    item.append({"file": p.name, "row": row + i, "species": name[lab]})
                    bytes_.append(im["bytes"])
            row += len(labs)
    with ProcessPoolExecutor() as ex:
        h = list(ex.map(_phash_bytes, bytes_, chunksize=256))
    del bytes_
    for m, v in zip(item, h):
        m["phash"] = v
    broken = sum(1 for m in item if m["phash"] < 0)
    # near-duplicate clusters within each class (union-find)
    rng = random.Random(SEED)
    by_species = defaultdict(list)
    for i, m in enumerate(item):
        if m["phash"] >= 0:
            by_species[m["species"]].append(i)
    n_big_clusters, n_dup = 0, 0
    for species, ids in by_species.items():
        hs = np.array([item[i]["phash"] for i in ids], dtype=np.uint64)
        parent = list(range(len(ids)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for s in range(0, len(ids), 512):
            x = np.bitwise_xor(hs[s:s + 512, None], hs[None, :])
            bits = np.unpackbits(x.view(np.uint8).reshape(x.shape[0], x.shape[1], 8), axis=2).sum(axis=2)
            ii, jj = np.nonzero(bits <= DUP_THR)
            for a, b in zip(ii + s, jj):
                if a < b:
                    root_a, root_b = find(a), find(b)
                    if root_a != root_b:
                        parent[root_a] = root_b
        cluster = defaultdict(list)
        for k in range(len(ids)):
            cluster[find(k)].append(ids[k])
        ds = list(cluster.values())
        n_dup += sum(len(c) - 1 for c in ds)
        n_big_clusters += sum(1 for c in ds if len(c) > 1)
        rng.shuffle(ds)
        total, done = len(ids), 0
        for c in ds:  # assign sequentially by ratio: test 50% · adapt 40% · oracle_val 10%
            p = done / total
            part = "test" if p < 0.5 else ("adapt" if p < 0.9 else "oracle_val")
            for i in c:
                item[i]["part"] = part
            done += len(c)
    with open(OUT_DIR / "split_f262.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "row", "species", "phash", "part"])
        for m in item:
            w.writerow([m["file"], m["row"], m["species"], f"{m['phash']:016x}" if m["phash"] >= 0 else "",
                        m.get("part", "broken")])
    count = defaultdict(int)
    for m in item:
        count[m.get("part", "broken")] += 1
    print(f"[Fruit-262] {len(item)} images in shared classes; broken images: {broken}; near-duplicate images (excluding cluster representatives): "
          f"{n_dup} ({100*n_dup/len(item):.1f}%) in {n_big_clusters} clusters; parts: {dict(count)}")


if __name__ == "__main__":
    ax = read_class_map()
    images = step_hash_f360(ax)
    step_leakage(images)
    step_split_f360(images)
    step_f262(ax)
