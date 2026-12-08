"""C8: FruitNet as a second target domain, inference ONLY. No training and nothing selected on FruitNet.

FruitNet [meshram2022fruitnet]: phone photos, many backgrounds and lighting conditions, 6 fruit types (apple, banana, guava, lime,
orange, pomegranate) × 3 quality folders (Good / Bad / Mixed). Licence CC BY 4.0 (Mendeley Data, DOI 10.17632/b6fftwbr2v.3,
checked 2026-12-04). All 6 types are among the 54 shared species.
Preprocessing as for Fruit-262 (short side → 224 bicubic, centre crop), plus EXIF rotation. Checkpoints: every model_source-val.pt of E1/E5/E6/E7
(by-fruit split), including the UDA models adapted to Fruit-262 (to check whether the adaptation transfers to another target domain).
Metrics: top-1 over 54 classes (as in the main paper) and top-1 over only the 6 present classes; macro over the 6 species (pomegranate accounts for 5,940/~12,800 Good images);
split by quality (Good/Bad/Mixed). The folder 'Mixed Qualit_Fruits/Lemon' (278 images) is EXCLUDED: the dataset paper calls this type lime,
whereas lemon is a different species among our 54 species → ambiguous label.
Outputs: data/fruitnet.csv ; outputs/c8/probs_<exp_id>.npz (does not clash with the glob pattern probs_*.npz in subdirectories).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import e6_tta as T  # noqa: E402
from train import CACHE, ROOT, EXP_DIR, predict  # noqa: E402

FN_DIR = EXP_DIR / "data" / "fruitnet" / "extracted"
OUT_DIR = EXP_DIR / "outputs" / "c8"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPECIES = {"apple": "apple", "banana": "banana", "guava": "guava", "lime": "lime", "orange": "orange", "pomegranate": "pomegranate"}


def read_image(p: str) -> np.ndarray:
    """Like doc_f262 (short side → 224 bicubic, centre crop) + EXIF rotation (phone photos)."""
    from PIL import ImageOps
    im = Image.open(p)
    im.draft("RGB", (448, 448))  # decode a downscaled JPEG (side still ≥ 448) to save RAM; then bicubic down to 224 as usual
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    k = 224 / min(w, h)
    nw, nh = max(224, round(w * k)), max(224, round(h * k))
    im = im.resize((nw, nh), Image.BICUBIC, reducing_gap=3.0)
    x0, y0 = (nw - 224) // 2, (nh - 224) // 2
    return np.asarray(im.crop((x0, y0, x0 + 224, y0 + 224)))


def inventory():
    ds = []
    for p in sorted(FN_DIR.rglob("*")):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        part = [x.lower() for x in p.relative_to(FN_DIR).parts]
        chat = next((c for c in ("good", "bad", "mixed") if any(x.startswith(c) for x in part)), None)
        species = next((v for k, v in SPECIES.items() if any(k in x for x in part[-3:-1])), None)
        if chat and species:
            ds.append((str(p), species, chat))
    return ds


def main():
    classes = json.loads((CACHE / "classes.json").read_text(encoding="utf-8"))
    code = {l: i for i, l in enumerate(classes)}
    cache = OUT_DIR / "fruitnet_224.npy"
    ds = inventory()
    print(len(ds), "images;", {c: sum(1 for d in ds if d[2] == c) for c in ("good", "bad", "mixed")},
          {l: sum(1 for d in ds if d[1] == l) for l in SPECIES.values()}, flush=True)
    if not cache.exists():
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=4) as ex:
            images = np.empty((len(ds), 224, 224, 3), dtype=np.uint8)
            for i, a in enumerate(ex.map(read_image, [d[0] for d in ds], chunksize=16)):
                images[i] = a
        np.save(cache, images)
    x = torch.from_numpy(np.load(cache))
    y = torch.tensor([code[d[1]] for d in ds])
    chat = np.array([d[2] for d in ds])
    co6 = torch.tensor(sorted({code[l] for l in SPECIES.values()}))
    with open(OUT_DIR / "image_list.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "species", "quality"])
        w.writerows([(str(Path(d[0]).relative_to(FN_DIR)), d[1], d[2]) for d in ds])
    ck = sorted(p.parent for exp in ("e1", "e5", "e6", "e7") for p in (EXP_DIR / "outputs" / exp).glob("*-byfruit-s*/model_source-val.pt"))
    fname = ROOT / "data" / "fruitnet.csv"
    done = {r["exp_id"] for r in csv.DictReader(open(fname, encoding="utf-8"))} if fname.exists() else set()
    cols = ["exp_id", "method", "backbone", "finetune", "seed", "n", "top1_54", "top1_6cls", "top1_54_good", "top1_54_bad",
           "top1_54_mixed", "top1_6cls_good", "top1_6cls_bad", "top1_6cls_mixed", "macro_54", "macro_6cls"]
    for rd in ck:
        if rd.name in done or "-orig-" in rd.name:
            continue
        res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
        model, cfg = T.build_model(rd, len(classes))
        lg, _ = predict(model, x)
        d54 = (lg.argmax(1) == y).numpy()
        d6 = (co6[lg[:, co6].argmax(1)] == y).numpy()
        r = next(r for r in res["result_rows"] if r["selection"] == "source-val")
        rows = {"exp_id": rd.name, "method": r["method"], "backbone": r["backbone"], "finetune": r["finetune"],
                "seed": r["seed"], "n": len(y), "top1_54": round(d54.mean(), 5), "top1_6cls": round(d6.mean(), 5)}
        yn = y.numpy()
        rows["macro_54"] = round(float(np.mean([d54[yn == c].mean() for c in np.unique(yn)])), 5)
        rows["macro_6cls"] = round(float(np.mean([d6[yn == c].mean() for c in np.unique(yn)])), 5)
        for c in ("good", "bad", "mixed"):
            rows[f"top1_54_{c}"] = round(d54[chat == c].mean(), 5)
            rows[f"top1_6cls_{c}"] = round(d6[chat == c].mean(), 5)
        new = not fname.exists()
        with open(fname, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            if new:
                w.writeheader()
            w.writerow(rows)
        np.savez_compressed(OUT_DIR / f"preds_{rd.name}.npz", probs=lg.softmax(1).half().numpy(), y=y.numpy())
        print(f"{rd.name}: 54 classes {rows['top1_54']:.4f} | 6 classes {rows['top1_6cls']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()
    print("C8 COMPLETE")


if __name__ == "__main__":
    main()
