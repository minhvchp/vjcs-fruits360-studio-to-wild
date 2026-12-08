"""E0.4: export Fruit-262 images (shared classes) to disk + build the manual review page for the clean test set.

1. Write the Fruit-262 images of the 53 shared species to experiments/data/f262_shared/<species>/<file>_<row>.<ext> (original bytes unchanged).
2. Randomly pick (fixed seed) N_REVIEW images/species from the 'test' part → 'clean_test' (clean test) candidates.
3. Build experiments/outputs/e0/review-test-f262.html: image grid per species; click an image to mark it as EXCLUDED
   (wrong species / not a real fruit / slice / text or watermark covering the fruit / drawing...). The "Download CSV" button exports the list of excluded images.
   The reviewer saves the CSV as data/clean-test-excluded.csv.
4. Extra page: samples of the ambiguous Fruits-360 classes (Cherry Wax, Plum, Mulberry, Corn...) to decide keep/exclude.
"""
from __future__ import annotations

import csv
import html
import random
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
F262 = EXP_DIR / "data" / "fruits262"
F360 = EXP_DIR / "data" / "fruits-360-100x100"
IMG_OUT = EXP_DIR / "data" / "f262_shared"
OUT_DIR = EXP_DIR / "outputs" / "e0"
N_REVIEW = 40
SEED = 2026


def ext(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return "jpg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "webp"
    if b[:3] == b"GIF":
        return "gif"
    return "bin"


def export():
    import pyarrow.parquet as pq
    item = list(csv.DictReader(open(OUT_DIR / "split_f262.csv", encoding="utf-8")))
    wanted = defaultdict(dict)
    for m in item:
        wanted[m["file"]][int(m["row"])] = m
    ext_count = defaultdict(int)
    for fname, wanted_rows in sorted(wanted.items()):
        pf = pq.ParquetFile(F262 / fname)
        row = 0
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["image"])
            for i, im in enumerate(t.column("image").to_pylist()):
                m = wanted_rows.get(row + i)
                if m is not None:
                    b = im["bytes"]
                    e = ext(b)
                    ext_count[e] += 1
                    p = IMG_OUT / m["species"] / f"{Path(fname).stem}_{row + i}.{e}"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    if not p.exists():
                        p.write_bytes(b)
                    m["path"] = str(p.relative_to(EXP_DIR / "data")).replace("\\", "/")
            row += t.num_rows
    with open(OUT_DIR / "split_f262.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "row", "species", "phash", "part", "path"])
        w.writeheader()
        w.writerows(item)
    print("Exported", sum(ext_count.values()), "images; formats:", dict(ext_count))
    return item


PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#fafafa}}h2{{margin:24px 0 6px;font-size:18px}}
.grid{{display:flex;flex-wrap:wrap;gap:4px}}.cell{{position:relative;cursor:pointer;border:3px solid transparent}}
.cell img{{width:128px;height:128px;object-fit:cover;display:block}}.cell.excluded{{border-color:#d33;opacity:.45}}
.cell span{{position:absolute;left:2px;top:2px;background:#0008;color:#fff;font-size:11px;padding:0 3px}}
#bar{{position:sticky;top:0;background:#fff;padding:8px;border-bottom:1px solid #ddd;z-index:9}}
button{{font-size:15px;padding:6px 12px}}</style></head><body>
<div id="bar"><b>{title}</b> — {instructions} &nbsp; Marked as excluded: <b id="count">0</b>
&nbsp; <button onclick="download()">Download CSV</button></div>{content}
<script>
const k='{key}';let s=new Set(JSON.parse(localStorage.getItem(k)||'[]'));
function render(){{document.querySelectorAll('.cell').forEach(e=>e.classList.toggle('excluded',s.has(e.dataset.id)));
document.getElementById('count').textContent=s.size;localStorage.setItem(k,JSON.stringify([...s]));}}
document.querySelectorAll('.cell').forEach(e=>e.onclick=()=>{{s.has(e.dataset.id)?s.delete(e.dataset.id):s.add(e.dataset.id);render();}});
function download(){{const d='{cols}\\n'+[...s].map(x=>x+',exclude').join('\\n');const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([d],{{type:'text/csv'}}));a.download='{file_name}';a.click();}}
render();</script></body></html>"""


def review_page(item):
    rng = random.Random(SEED)
    by_species = defaultdict(list)
    for m in item:
        if m["part"] == "test" and m.get("path"):
            by_species[m["species"]].append(m)
    chosen, blocks = [], []
    for species in sorted(by_species):
        ds = sorted(by_species[species], key=lambda m: (m["file"], int(m["row"])))
        sample = rng.sample(ds, k=min(N_REVIEW, len(ds)))
        chosen += sample
        cell = "".join(f'<div class="cell" data-id="{html.escape(m["path"])}"><img loading="lazy" src="../../data/{html.escape(m["path"])}"><span>{i+1}</span></div>'
                    for i, m in enumerate(sample))
        blocks.append(f"<h2>{html.escape(species)} ({len(sample)})</h2><div class='grid'>{cell}</div>")
    with open(OUT_DIR / "clean_test_candidates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "species"])
        w.writerows([[m["path"], m["species"]] for m in chosen])
    (OUT_DIR / "review-test-f262.html").write_text(PAGE.format(
        title="Review of the Fruit-262 clean test set", key="review_f262",
        instructions="Click an image that does NOT qualify to mark it as EXCLUDED: (1) wrong species; (2) not a photograph (painting, graphic, plastic fruit); (3) fruit not clearly visible (too small/far, mostly covered by text or a watermark); (4) only a processed product (juice, jam, seeds removed from the fruit). KEEP: halved fruit, fruit on the plant, several fruits, cluttered background, small watermark. Progress is saved automatically in the browser.",
        content="".join(blocks), cols="path,decision", file_name="clean-test-excluded.csv"), encoding="utf-8")
    print(f"Review page: {len(chosen)} images / {len(by_species)} species → {OUT_DIR / 'review-test-f262.html'}")


def ambiguous_page():
    rng = random.Random(SEED)
    group = ["cherry wax", "plum", "mulberry", "corn", "melon piel de sapo", "caju seed", "cherry 1"]
    blocks = []
    for d in sorted((F360 / "Training").iterdir()):
        name = " ".join(d.name.split()).lower()
        if any(name.startswith(n) for n in group):
            fs = sorted(d.iterdir())
            sample = rng.sample(fs, k=min(8, len(fs)))
            cell = "".join(f'<div class="cell" data-id="{html.escape(d.name)}"><img src="../../data/fruits-360-100x100/Training/{html.escape(d.name)}/{html.escape(f.name)}"></div>' for f in sample)
            blocks.append(f"<h2>{html.escape(d.name)}</h2><div class='grid'>{cell}</div>")
    (OUT_DIR / "ambiguous-classes-f360.html").write_text(PAGE.format(
        title="Ambiguous Fruits-360 classes", key="ambiguous_f360",
        instructions="For viewing only (clicking images has no important effect). The keep/exclude decision is recorded separately.",
        content="".join(blocks), cols="class", file_name="ambiguous.csv"), encoding="utf-8")
    print("Ambiguous-class page:", OUT_DIR / "ambiguous-classes-f360.html")


if __name__ == "__main__":
    m = export()
    review_page(m)
    ambiguous_page()
