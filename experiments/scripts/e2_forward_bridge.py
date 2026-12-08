"""E2: forward bridge: gradually transform Fruits-360 test images (by-fruit split, unseen fruit) to look like real photos; inference only.

4 binary factors (on/off), applied in the order geometry → background → colour → quality:
  a  BACKGROUND : white background → real Places365 scene photo (pool 'chan-doan', categories that may contain fruit removed).
                  "Off" = the fruit is pasted (through the mask) onto a white background → every combination uses the same compositing path, so the effect
                  of a comes from the background CONTENT, not from the pasting edge. Separate control: original image vs re-pasted-on-white (MIXED-SAME style).
  b  COLOUR/LIGHT: WB emulator (Afifi & Brown, ICCV 2019; 10 WB+photo-finishing styles, chosen at random) + brightness factor U(0.6, 1.3).
  c  GEOMETRY   : fruit shrunk to U(0.35, 0.65) of the frame side, placed off-centre; 50% of the images have 2–3 copies of the fruit (several fruits).
  d  QUALITY    : Gaussian blur sigma U(0.3, 1.2) + JPEG quality U(25, 60).
Random parameters are drawn ONCE per image (fixed seed) and shared by all combinations → exact paired comparison.
Combination k (0..15): bit0=a, bit1=b, bit2=c, bit3=d. Index 16 = original image (not passed through the mask).

Sample: at most 60 images/species from split_byfruit == test (54 species).
Models: every E1 checkpoint trained on the by-fruit split (no leakage into these test images).
Outputs:
  experiments/cache/e2_forward.npy (17×N×224×224×3 uint8), e2_sample.csv
  data/decomposition.csv: rows: exp_id, backbone, finetune, split, seed, bridge, factor_set, n, top1, macro_acc
  experiments/outputs/e2/shapley.csv: Shapley value of each factor for each model
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import factorial
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
E0 = EXP_DIR / "outputs" / "e0"
OUT_DIR = EXP_DIR / "outputs" / "e2"
CACHE = EXP_DIR / "cache"
PLACES = EXP_DIR / "data" / "places365"
WB_DIR = EXP_DIR / "data" / "wb_augmenter" / "WBAugmenter_Python"
SEED = 2026
N_PER_SPECIES = 60
S = 224
FACTORS = ["a_bg", "b_color", "c_geom", "d_quality"]
# Places365 categories excluded from the background pool because they may contain fruit/food (substring match)
EXCLUDE_WORDS = ["market", "store", "shop", "kitchen", "food", "restaurant", "orchard", "vineyard", "garden", "farm", "field",
           "pantry", "picnic", "bazaar", "cafeteria", "dining", "bakery", "delicatessen", "greenhouse", "bar", "pub",
           "diner", "pizzeria", "sushi", "buffet", "banquet", "galley", "candy", "ice_cream", "butcher", "fruit",
           "vegetable", "plantation", "patio", "yard", "nursery", "coffee", "kitchenette", "fastfood", "beer", "bistro",
           "fishpond", "lawn", "picnic", "forest", "jungle", "rainforest", "bamboo", "tree"]


# ---------------------------------------------------------------- background pool
def bg_pool() -> tuple[list[Path], list[Path], list[str]]:
    """Returns (E2 diagnostic pool, E5 training pool, list of excluded categories). Even/odd split by file order."""
    categories = [l.split()[0][3:] for l in (PLACES / "categories_places365.txt").read_text().splitlines()]
    excluded = sorted({c for c in categories if any(t in c for t in EXCLUDE_WORDS)})
    species_ids = {i for i, c in enumerate(categories) if c in excluded}
    ds = []
    for l in (PLACES / "places365_val.txt").read_text().splitlines():
        f, k = l.split()
        if int(k) not in species_ids:
            ds.append(PLACES / "val_256" / f)
    ds.sort()
    return ds[0::2], ds[1::2], excluded


# ---------------------------------------------------------------- image processing
def mask(im: np.ndarray, thr: int = 235) -> np.ndarray:
    m = (im.min(axis=2) < thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        lon = st[1:, 4].max()
        m = np.isin(lab, [k for k in range(1, n) if st[k, 4] >= 0.2 * lon]).astype(np.uint8)
    # fill holes: every background region touching the image border is real background (the fruit may touch 2 edges and split the background into several regions)
    n, lab = cv2.connectedComponents((1 - m).astype(np.uint8), connectivity=4)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    bg = np.isin(lab, border[border > 0]) & (m == 0)
    return (~bg).astype(np.uint8)


_WB = None


def _init_wb():
    global _WB
    cwd = os.getcwd()
    sys.path.insert(0, str(WB_DIR))
    os.chdir(WB_DIR)  # WBEmulator loads params/ via a relative path
    from WBAugmenter.WBEmulator import WBEmulator  # noqa: E402
    _WB = WBEmulator()
    os.chdir(cwd)
    cv2.setNumThreads(1)


def apply_wb(img: np.ndarray, kind: int, brightness: float) -> np.ndarray:
    from WBAugmenter.WBEmulator import changeWB
    I = img.astype(np.float64) / 255
    feat = _WB.encode(_WB.rgbuv_hist(I))
    D = (np.einsum("ij,ij->i", _WB.features, _WB.features)[:, None] + np.einsum("ij,ij->i", feat, feat)
         - 2 * _WB.features.dot(feat.T))
    idH = D.argpartition(_WB.K, axis=0)[:_WB.K]
    dH = np.sqrt(np.take_along_axis(D, idH, axis=0))
    w = np.exp(-(dH ** 2) / (2 * _WB.sigma ** 2))
    w = w / w.sum()
    mf = sum(np.reshape(np.tile(w, (1, 27)), (_WB.K, 1, 9, 3)) * _WB.mappingFuncs[(idH - 1) * 10 + kind, :])
    out = np.asarray(changeWB(I, mf.reshape(9, 3, order="F")), dtype=np.float32)
    return np.clip(out * brightness, 0, 255).astype(np.uint8)


def quality(img: np.ndarray, sigma: float, q: int) -> np.ndarray:
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def real_bg(p: Path, rng: random.Random) -> np.ndarray:
    b = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    h, w = b.shape[:2]
    x, y = rng.randint(0, w - S), rng.randint(0, h - S)
    b = b[y:y + S, x:x + S]
    return b[:, ::-1] if rng.random() < 0.5 else b


def one_image(args) -> np.ndarray:
    """Generate 17 versions (16 combinations + the original image) of one Fruits-360 image."""
    im100, i, bg_p = args
    rng = random.Random(SEED * 1_000_003 + i)
    # parameters drawn once
    p_bg = real_bg(Path(bg_p), rng)
    wb_kind, brightness = rng.randrange(10), rng.uniform(0.6, 1.3)
    sigma, q = rng.uniform(0.3, 1.2), rng.randint(25, 60)
    n_fruits = 1 if rng.random() < 0.5 else rng.choice([2, 3])
    placements = [(rng.uniform(0.35, 0.65), rng.random(), rng.random(), rng.random() < 0.5) for _ in range(n_fruits)]

    im = cv2.resize(im100, (S, S), interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(mask(im100).astype(np.float32), (S, S), interpolation=cv2.INTER_LINEAR)
    m = cv2.erode((m > 0.5).astype(np.float32), np.ones((3, 3), np.uint8))  # erode ~1 px to remove the bright rim of the white background
    m = cv2.GaussianBlur(m, (0, 0), 1.0)[..., None]
    ys, xs = np.where(m[..., 0] > 0.5)
    if len(ys) == 0:  # safeguard: empty mask → treat the whole image as fruit
        ys, xs = np.array([0, S - 1]), np.array([0, S - 1])
        m = np.ones_like(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    obj, obj_mask = im[y0:y1, x0:x1], m[y0:y1, x0:x1]

    def layout(c_bat: bool) -> tuple[np.ndarray, np.ndarray]:
        """Foreground image + alpha on an S×S canvas."""
        if not c_bat:
            return im.astype(np.float32), m
        fg = np.zeros((S, S, 3), np.float32)
        al = np.zeros((S, S, 1), np.float32)
        for scale, px, py, flip in placements:
            h0, w0 = obj.shape[:2]
            k = scale * S / max(h0, w0)
            nh, nw = max(2, int(h0 * k)), max(2, int(w0 * k))
            v = cv2.resize(obj, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
            mv = cv2.resize(obj_mask, (nw, nh), interpolation=cv2.INTER_AREA)[..., None]
            if flip:
                v, mv = v[:, ::-1], mv[:, ::-1]
            y, x = int(py * (S - nh)), int(px * (S - nw))
            region = al[y:y + nh, x:x + nw]
            fg[y:y + nh, x:x + nw] = mv * v + (1 - mv) * fg[y:y + nh, x:x + nw]
            al[y:y + nh, x:x + nw] = mv + (1 - mv) * region
        return fg, al

    dst = np.empty((17, S, S, 3), np.uint8)
    for k in range(16):
        a, b, c, d = (k >> 0) & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1
        fg, al = layout(bool(c))
        bg = p_bg.astype(np.float32) if a else np.full((S, S, 3), 255, np.float32)
        x = np.clip(al * fg + (1 - al) * bg, 0, 255).astype(np.uint8)
        if b:
            x = apply_wb(x, wb_kind, brightness)
        if d:
            x = quality(x, sigma, q)
        dst[k] = x
    dst[16] = im
    return dst


# ---------------------------------------------------------------- steps
def pick_samples() -> list[int]:
    f360 = list(csv.DictReader(open(E0 / "split_f360.csv", encoding="utf-8")))
    by_species: dict[str, list[int]] = {}
    for i, r in enumerate(f360):
        if r["split_byfruit"] == "test":
            by_species.setdefault(r["species"], []).append(i)
    rng = random.Random(SEED)
    ix = []
    for l in sorted(by_species):
        ix += sorted(rng.sample(by_species[l], min(N_PER_SPECIES, len(by_species[l]))))
    return ix


def render_images() -> None:
    dst = CACHE / "e2_forward.npy"
    if dst.exists():
        print("Already exists:", dst)
        return
    ix = pick_samples()
    f360 = list(csv.DictReader(open(E0 / "split_f360.csv", encoding="utf-8")))
    a360 = np.load(CACHE / "f360_100.npy", mmap_mode="r")
    pool, _, excluded = bg_pool()
    rng = random.Random(SEED)
    bg = [str(rng.choice(pool)) for _ in ix]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "e2_sample.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["f360_index", "path", "species", "places365_bg"])
        for i, p in zip(ix, bg):
            w.writerow([i, f360[i]["path"], f360[i]["species"], Path(p).name])
    (OUT_DIR / "places365_excluded_categories.json").write_text(json.dumps(excluded, indent=0), encoding="utf-8")
    print(f"E2 sample: {len(ix)} images; diagnostic background pool: {len(pool)} images; {len(excluded)} Places365 categories excluded")
    out = np.lib.format.open_memmap(CACHE / "e2_forward.tmp.npy", mode="w+", dtype=np.uint8, shape=(17, len(ix), S, S, 3))
    with ProcessPoolExecutor(max_workers=10, initializer=_init_wb) as ex:
        for j, arr in enumerate(ex.map(one_image, ((np.asarray(a360[i]), i, p) for i, p in zip(ix, bg)), chunksize=16)):
            out[:, j] = arr
            if (j + 1) % 500 == 0:
                print(f"  {j + 1}/{len(ix)}", flush=True)
    out.flush()
    del out
    (CACHE / "e2_forward.tmp.npy").rename(dst)


def shapley(acc: dict[int, float]) -> list[float]:
    """Shapley contribution of each factor to the CHANGE in accuracy (negative = decrease) from combination 0 to combination 15."""
    n = 4
    phi = []
    for i in range(n):
        s = 0.0
        others = [j for j in range(n) if j != i]
        for r in range(n):
            for tap in combinations(others, r):
                k = sum(1 << j for j in tap)
                s += factorial(r) * factorial(n - r - 1) / factorial(n) * (acc[k | (1 << i)] - acc[k])
        phi.append(s)
    return phi


def evaluate() -> None:
    import timm
    import torch
    from train import BACKBONE, SPLIT_NAMES, compute_metrics, predict

    classes = json.loads((CACHE / "classes.json").read_text(encoding="utf-8"))
    code = {l: i for i, l in enumerate(classes)}
    sample = list(csv.DictReader(open(OUT_DIR / "e2_sample.csv", encoding="utf-8")))
    y = torch.tensor([code[r["species"]] for r in sample])
    X = np.load(CACHE / "e2_forward.npy", mmap_mode="r")
    model_dirs = sorted(p.parent for p in (EXP_DIR / "outputs" / "e1").glob("*-byfruit-*/model_source-val.pt"))
    rows, shapley_rows = [], []
    load = {}
    for p in model_dirs:
        cfg = json.loads((p / "result.json").read_text(encoding="utf-8"))["config"]
        net = timm.create_model(BACKBONE[cfg["backbone"]], pretrained=False, num_classes=len(classes)).cuda()
        net.load_state_dict(torch.load(p / "model_source-val.pt", map_location="cuda"))
        load[p.name] = (net.to(memory_format=torch.channels_last).eval(), cfg)
    print(f"Evaluating {len(load)} models × 17 versions × {len(y)} images")
    acc = {k: {} for k in load}
    for k in range(17):
        xk = torch.from_numpy(np.ascontiguousarray(X[k]))
        k_name = "orig" if k == 16 else "+".join(FACTORS[j] for j in range(4) if (k >> j) & 1) or "repasted-white"
        for name, (net, cfg) in load.items():
            lg, _ = predict(net, xk)
            m = compute_metrics(lg, y, len(classes))
            acc[name][k] = m["top1"]
            rows.append({"exp_id": name, "backbone": BACKBONE[cfg["backbone"]], "finetune": cfg["finetune"],
                         "split": SPLIT_NAMES[cfg["split"]], "seed": cfg["seed"], "bridge": "E2-forward", "factor_set": k_name,
                         "n": len(y), "top1": round(m["top1"], 5), "macro_acc": round(m["macro_acc"], 5)})
        print(f"  done version {k} ({k_name})", flush=True)
    for name, (net, cfg) in load.items():
        phi = shapley(acc[name])
        shapley_rows.append({"exp_id": name, "backbone": BACKBONE[cfg["backbone"]], "finetune": cfg["finetune"], "seed": cfg["seed"],
                        "acc_orig": round(acc[name][16], 5), "acc_repasted_white": round(acc[name][0], 5),
                        "acc_all_on": round(acc[name][15], 5),
                        **{f"shapley_{FACTORS[i]}": round(phi[i], 5) for i in range(4)}})
    p = ROOT / "data" / "decomposition.csv"
    keep = [r for r in csv.DictReader(open(p, encoding="utf-8"))] if p.exists() else []
    keep = [r for r in keep if r["bridge"] != "E2-forward"]  # on a re-run, replace the E2 rows
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(keep + rows)
    with open(OUT_DIR / "shapley.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(shapley_rows[0]))
        w.writeheader()
        w.writerows(shapley_rows)
    print("Wrote data/decomposition.csv and outputs/e2/shapley.csv")


def make_preview() -> None:
    """Quick-look composite: 8 images × (original, 0, a, b, c, d, 15)."""
    X = np.load(CACHE / "e2_forward.npy", mmap_mode="r")
    rng = random.Random(1)
    cols = [16, 0, 1, 2, 4, 8, 15]
    row = [np.concatenate([X[k, j] for k in cols], 1) for j in rng.sample(range(X.shape[1]), 8)]
    cv2.imwrite(str(OUT_DIR / "preview_e2.jpg"), cv2.cvtColor(np.concatenate(row, 0), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("generate", "all"):
        render_images()
        make_preview()
    if step in ("evaluate", "all"):
        evaluate()
