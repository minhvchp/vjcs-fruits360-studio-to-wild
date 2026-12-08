"""E0.1: inventory of Fruits-360 (100x100) and Fruit-262 (HF parquet).

Outputs (experiments/outputs/e0/):
  f360_classes.csv   : one row per Fruits-360 class: number of Training/Test images, prefix groups (rotation axis) and frame-index ranges
  f360_images.csv   : one row per image: split, class, prefix, frame index, relative path
  f262_classes.csv   : one row per Fruit-262 class: id, name, number of images
Run: experiments/.venv/Scripts/python.exe experiments/scripts/e0_1_inventory.py
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
F360 = EXP_DIR / "data" / "fruits-360-100x100"
F262 = EXP_DIR / "data" / "fruits262"
OUT_DIR = EXP_DIR / "outputs" / "e0"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAME_RE = re.compile(r"^(?:(r\d*)_)?(\d+)_100\.jpg$", re.IGNORECASE)


def inventory_f360() -> None:
    images, classes = [], defaultdict(lambda: {"Training": 0, "Test": 0, "group": defaultdict(list)})
    odd = 0
    for split in ("Training", "Test"):
        for d in sorted((F360 / split).iterdir()):
            if not d.is_dir():
                continue
            for f in d.iterdir():
                m = NAME_RE.match(f.name)
                if not m:
                    odd += 1
                    prefix, index = "?", -1
                else:
                    prefix, index = (m.group(1) or "r0"), int(m.group(2))
                # normalise class names: the repo has upper/lower-case mismatches between Training and Test (e.g. 'BlackBerry 4' vs 'Blackberry 4')
                name = " ".join(d.name.split()).lower()
                images.append((split, name, prefix, index, f"{split}/{d.name}/{f.name}"))
                classes[name][split] += 1
                classes[name]["group"][(split, prefix)].append(index)
    with open(OUT_DIR / "f360_images.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "class", "prefix", "index", "path"])
        w.writerows(images)
    with open(OUT_DIR / "f360_classes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "n_train", "n_test", "groups_train", "groups_test"])
        for name, v in sorted(classes.items()):
            def desc(split):
                return "; ".join(f"{t}:{len(ix)}[{min(ix)}-{max(ix)}]"  # prefix '?' = unusual file name, index -1
                                 for (s, t), ix in sorted(v["group"].items()) if s == split)
            w.writerow([name, v["Training"], v["Test"], desc("Training"), desc("Test")])
    print(f"Fruits-360: {len(classes)} classes, {len(images)} images, unusual file names: {odd}")


def inventory_f262() -> None:
    import pyarrow.parquet as pq

    class_names = None
    count = defaultdict(int)
    for p in sorted(F262.glob("train-*.parquet")):
        pf = pq.ParquetFile(p)
        if class_names is None:
            meta = pf.schema_arrow.metadata or {}
            hf = json.loads(meta.get(b"huggingface", b"{}") or b"{}")
            try:
                class_names = hf["info"]["features"]["label"]["names"]
            except (KeyError, TypeError):
                class_names = None
        for lab in pf.read(columns=["label"]).column("label").to_pylist():
            count[lab] += 1
    if class_names is None:  # fallback: take the names from the HF README
        txt = (F262 / "README.hf.md").read_text(encoding="utf-8")
        matches = re.findall(r"'(\d+)': '([^']*)'|\"(\d+)\": \"([^\"]*)\"|^\s+'?(\d+)'?: (.+)$", txt, re.M)
        class_names = {}
        for c in matches:
            k = c[0] or c[2] or c[4]
            v = c[1] or c[3] or c[5]
            class_names[int(k)] = v.strip().strip("'\"")
        class_names = [class_names[i] for i in sorted(class_names)]
    with open(OUT_DIR / "f262_classes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "name", "n_images"])
        for i, name in enumerate(class_names):
            w.writerow([i, name, count.get(i, 0)])
    total = sum(count.values())
    print(f"Fruit-262: {len(class_names)} classes, {total} images; min {min(count.values())}, max {max(count.values())} images/class")


if __name__ == "__main__":
    inventory_f360()
    inventory_f262()
