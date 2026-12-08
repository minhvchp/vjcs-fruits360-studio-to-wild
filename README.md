# Studio-to-Wild Domain Gap in Fruit Classification — Reproducibility Code

Code, data splits and raw experimental results for the paper

> **From Studio Frames to Photos in the Wild: A Leakage-Controlled Analysis of the Fruits-360 Gap with Few-Shot and Foundation-Model Reference Points**
> Cong-Minh Vu, Hai Phong University of Management and Technology, Hai Phong, Vietnam
> Submitted to *Vietnam Journal of Computer Science* (VJCS), 2026.

We train image classifiers on **Fruits-360** (studio images: one fruit, white background, frames of a rotating video)
and test them on **Fruit-262** (photographs "in the wild", main target domain) and **FruitNet** (phone photos, second
target domain) on the 54 species the datasets have in common. The code measures how large the gap is, splits it into
causes (background, colour/white balance, geometry, image quality), compares fixes that use no target images, fixes
that use unlabeled target images (TTA/UDA) and reference points that use target labels. It also runs statistical tests
across seeds and images.

**Every table and figure of the paper can be regenerated in about 15 seconds on a CPU from the CSV files in this
repository** (see [Quick start](#1-quick-start-regenerate-all-tables-and-figures-cpu-only)). Re-running the training
needs the datasets and a GPU (about 47 GPU-hours on one RTX 3090 for all runs, see [Section 6](#6-paper-tables--figures--scripts-inputs-and-gpu-cost)).

> **Naming note.** Sections [7](#7-scripts), [8](#8-csv-files-and-columns) and [9](#9-run-identifiers) describe the
> scripts, the CSV columns and the run-identifier convention.

---

## Contents
1. [Quick start: regenerate all tables and figures (CPU only)](#1-quick-start-regenerate-all-tables-and-figures-cpu-only)
2. [Repository layout](#2-repository-layout)
3. [Requirements and installation](#3-requirements-and-installation)
4. [Data: download and preparation](#4-data-download-and-preparation)
5. [Full pipeline: re-running the experiments (GPU)](#5-full-pipeline-re-running-the-experiments-gpu)
6. [Paper tables / figures → scripts, inputs and GPU cost](#6-paper-tables--figures--scripts-inputs-and-gpu-cost)
7. [Scripts](#7-scripts)
8. [CSV files and columns](#8-csv-files-and-columns)
9. [Run identifiers](#9-run-identifiers)
10. [Determinism and expected deviations](#10-determinism-and-expected-deviations)
11. [What is not included, and changes made for this release](#11-what-is-not-included-and-changes-made-for-this-release)
12. [License](#12-license)
13. [Citation](#13-citation)

---

## 1. Quick start: regenerate all tables and figures (CPU only)

```bash
git clone https://github.com/minhvchp/vjcs-fruits360-studio-to-wild.git
cd vjcs-fruits360-studio-to-wild
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements-analysis.txt          # numpy, pandas, scipy, matplotlib only
PYTHONIOENCODING=utf-8 python paper/scripts/run_all.py
```

(On Windows PowerShell set the variable with `$env:PYTHONIOENCODING="utf-8"` first. It is only needed because some
messages printed by the scripts contain non-ASCII characters such as `→` and `×`.)

The figures in the submitted paper (Figure 1 and Supplementary Figures S1–S4) are drawn with
[cnsplots](https://cnsplots.farid.one) (BSD-3-Clause) in a separate environment, because cnsplots pins its own
pandas/NumPy versions:

```bash
python -m venv .venv-figures
# Windows: .venv-figures\Scripts\activate      Linux/macOS: source .venv-figures/bin/activate
pip install -r requirements-figures.txt
python paper/scripts/figures_cnsplots.py      # Supplementary Figures S1–S4 -> figures/fig{1,2,3,4}-*-cns.pdf|png
python paper/scripts/fig5_cnsplots.py     # Figure 1 (k-shot)            -> figures/fig5-k-shot-cns.pdf|png
```

Both scripts first assert the numbers quoted in the figure captions, then draw. The PNG files they write are
byte-identical to the released ones.

This runs, in order, `stat_tests.py` (statistical tests), `tables.py` (all LaTeX tables), `figures.py` (all figures) and
`compare_04_12.py` (comparison with an earlier 3-seed version of the tests). It writes:

* `paper/tables/*.tex`: the 18 generated tables of the paper;
* `paper/figures/fig*.pdf|png` (without `-cns`): the same 5 figures in a plain matplotlib style (the
  journal versions `*-cns.pdf` come from the cnsplots step below);
* `data/analysis/*.csv`: intermediate analysis files (test results, per-species accuracy, etc.).

The repository already contains the outputs of this command as produced for the submitted manuscript. **Check the
reproduction with `git status` / `git diff` after running it.** Text files are stored with LF line endings
(`.gitattributes`), so files regenerated on Windows (CRLF) and on Linux (LF) both compare equal in git. In our test on a
fresh copy, all 18 `.tex` tables and all regenerated CSV files were byte-identical (equal MD5) to the files used in the
manuscript. The PNG figures were also identical. The PDF figures differed only in the embedded `CreationDate` timestamp,
so `git diff --stat` lists only the five PDF files as changed (0 insertions, 0 deletions). On Windows, plain
`git status` may also list the regenerated CRLF text files until the index is refreshed; `git diff` shows that their
content is unchanged.

The first step of the full analysis, `clean_test_supplement.py`, needs the full per-image probability files, which are not
released (Section 11). It is skipped automatically, and its output `data/analysis/results-clean-test-supplement.csv`
is included.

## 2. Repository layout

File, folder, column and identifier names were translated into English from the author's working copy; the complete
old → new name map is available from the author on request. Every script finds its paths from its own location
(e.g. `EXP_DIR = Path(__file__).resolve().parents[1]`), so the scripts run from any clone without path changes.

```
.
├── README.md, LICENSE, requirements.txt, requirements-analysis.txt, requirements-figures.txt, .gitignore
├── data/                      # our experimental RESULTS (the only source of our numbers in the paper)
│   ├── README.md                 #   detailed data card: versions, protocol, every experiment E0–E7, C1–C8
│   ├── results.csv               #   one row per trained/adapted model × checkpoint-selection rule (962 rows)
│   ├── results-clean-test.csv     #   same models on the manually cleaned Fruit-262 test subset (2,156 images)
│   ├── per-class.csv              #   per-species target accuracy for every row of results.csv
│   ├── decomposition.csv               #   E2/E3 synthetic decomposition of the gap
│   ├── fruitnet.csv              #   C8 results on FruitNet
│   ├── class-mapping.csv            #   label mapping: 278 Fruits-360 classes → 54 shared species (keep/drop + reason)
│   ├── e0-leakage.csv              #   leakage of the original Fruits-360 split (pHash), per class
│   ├── clean-test-excluded.csv        #   4 images removed from the clean test subset by manual review
│   └── analysis/                #   analysis outputs (regenerated by run_all.py) + CPU-only analysis inputs
│       └── version-04-12/            #   frozen 3-seed version of the tests (input of compare_04_12.py)
├── experiments/                  # training / evaluation code and released run outputs
│   ├── scripts/                  #   all training / evaluation / data-preparation scripts (Section 7)
│   ├── outputs/                  #   small released artefacts only (30 main checkpoints: Zenodo, Section 11)
│   │   ├── preds_compact.npz       #     compact predictions: argmax class of all 962 models on 27,084 Fruit-262 test images
│   │   ├── e0/                   #     split lists (per image), class inventories, clean-test candidates
│   │   ├── e2/, e3/              #     E2 sample list + Places365 pairing, Shapley values, excluded Places365 categories; E3 mask QC
│   │   ├── e5_places_train.csv   #     Places365 file names of the background pool used for training (E5/E7)
│   │   ├── e6/tent_diagnosis.csv #     Tent diagnostic (Figure 5)
│   │   ├── c8/image_list.csv  #     FruitNet image list used (with quality folder)
│   │   └── <exp>/<exp_id>/result.json            # per-run config, training history, selected step, result rows
│   │       c2/<exp_id>/target_labeled_images.json      # C2: which labeled target images were used
│   ├── data/                     #   (not in repo) datasets, see Section 4
│   └── cache/                    #   (not in repo) preprocessed uint8 arrays, created by e1_0_cache.py / e5_0_prepare.py
└── paper/                     # analysis code, generated tables and figures of the manuscript
    ├── scripts/                  #   analysis: tables, figures, statistical tests (CPU)
    ├── tables/                   #   generated LaTeX tables (same numbers as the submitted paper; see Section 6)
    └── figures/                  #   generated figures (`*-cns.pdf`: versions in the submitted paper)
```

## 3. Requirements and installation

**Hardware used for the paper.** One NVIDIA GeForce RTX 3090 (24 GB), Windows 11. All training runs use batch size 128,
bf16 autocast and fit in 24 GB. The analysis (Section 1) needs only a CPU and a few GB of RAM.
The image caches built in Section 5 (`experiments/cache/`) took about 25 GB of disk in our runs; model checkpoints and
probability files (`experiments/outputs/`) about 41 GB.

**Software used for the paper.** Python 3.12.10, PyTorch 2.11.0 + CUDA 12.8 wheels, torchvision 0.26.0, timm 1.0.31,
open_clip_torch 4.2.2, NumPy 2.5.4, pandas 3.1.2, SciPy 1.18.1, rembg 2.0.88 (with onnxruntime 1.32.0).

```bash
python -m venv experiments/.venv
# Windows: experiments\.venv\Scripts\activate     Linux: source experiments/.venv/bin/activate
pip install -r requirements.txt       # full environment (GPU); pins taken from the author's `pip freeze`
```

`requirements.txt` lists the direct dependencies with the exact versions we used. Transitive packages are left to pip.
For other CUDA versions, install the matching PyTorch 2.11.0 wheel first.

Pretrained weights are downloaded automatically at first use: ImageNet backbones through timm
(`resnet50.tv2_in1k`, `convnext_tiny.fb_in1k`, `deit_small_patch16_224.fb_in1k`, `vit_base_patch14_dinov2.lvd142m`),
CLIP ViT-B/16 (OpenAI weights) through open_clip, and the rembg model `isnet-general-use` through rembg.

## 4. Data: download and preparation

**No images are distributed in this repository.** Put the datasets under `experiments/data/` exactly as below
(this folder is git-ignored). We only release derived lists (file names, perceptual hashes, split assignments).

| Dataset | Role | Exact version used | License | Expected location |
|---|---|---|---|---|
| Fruits-360 (100×100) | source domain | git commit `bed1c24ee70de1569272de3882fbde88211c08b5` (release 2026.10.27.0), 278 classes | CC BY-SA 4.0 | `experiments/data/fruits-360-100x100/{Training,Test}/` |
| Fruit-262 | main target domain | Hugging Face parquet copy, revision `1bb363383348d90e3867dd24153490468c2aa401`, 225,639 images (the Kaggle page lists 225,640) | CC0 1.0 (according to the Kaggle page `aelchimminut/fruits262`; the HF page states no license) | `experiments/data/fruits262/train-0000{0..6}-of-00007.parquet` |
| FruitNet | second target domain (inference only) | Mendeley Data v3, DOI `10.17632/b6fftwbr2v.3`, archive `FruitNetDataset.zip` | CC BY 4.0 | extracted to `experiments/data/fruitnet/extracted/` |
| Places365 | backgrounds for E2/E5/E7 (no fruit categories) | validation images 256×256 (`val_256`, 36,500 images) + `categories_places365.txt`, `places365_val.txt` | terms of the Places365 providers; image copyright belongs to the image owners (not verified further) | `experiments/data/places365/{val_256/, categories_places365.txt, places365_val.txt}` |
| WB_color_augmenter (code, Afifi & Brown, ICCV 2019) | white-balance emulator for E2/E5 | git commit `e6bf2b8d3d02fd3673530768839056cdb9b4b1ff` | MIT | `experiments/data/wb_augmenter/` |

Commands (Linux/Git Bash; run from the repository root):

```bash
mkdir -p experiments/data && cd experiments/data

# Fruits-360, 100x100 version, pinned commit
git clone https://github.com/fruits-360/fruits-360-100x100.git
git -C fruits-360-100x100 checkout bed1c24ee70de1569272de3882fbde88211c08b5

# WB emulator (third-party code, MIT), pinned commit
git clone https://github.com/mahmoudnafifi/WB_color_augmenter.git wb_augmenter
git -C wb_augmenter checkout e6bf2b8d3d02fd3673530768839056cdb9b4b1ff

# Fruit-262: Hugging Face parquet copy, pinned revision
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("Docty/Fruits-262", repo_type="dataset",
                  revision="1bb363383348d90e3867dd24153490468c2aa401",
                  local_dir="fruits262_hf", allow_patterns=["*.parquet", "README.md"])
EOF
mkdir -p fruits262 && find fruits262_hf -name "train-*.parquet" -exec mv {} fruits262/ \;
cd ../..
```

Expected SHA-256 of the seven Fruit-262 parquet shards:

```
7bd9fba56383dc6e9a38861354dd1d6a45816402e9c47662f8ff0a611eddd565  train-00000-of-00007.parquet
d5ae5d96a9df5ac2bb1bb2d7b2094e3c47c59304946852666c19414f63024584  train-00001-of-00007.parquet
33d177d7c9bcdac3d370f24f85d29bcf98279e78262447f3784f78c39b276093  train-00002-of-00007.parquet
0b11f30de1dfb2cd32490068abcda8fc49d4fc831d591d55dfdb139b0ef83cf8  train-00003-of-00007.parquet
41e4c51b6af57f681782e9b93b5d5efe167ab5d8224933dbb3f8b0c2ff053ce4  train-00004-of-00007.parquet
ae54e0715b7a8eb6038fd958e4fa1ca71885b6a1bc0b579f75fc575ae2005ef9  train-00005-of-00007.parquet
8364fae84159231aa29d7d462766d407e0e90a07891d2ff131dc4ae43f06ab9d  train-00006-of-00007.parquet
```

**FruitNet.** Download `FruitNetDataset.zip` from Mendeley Data (DOI 10.17632/b6fftwbr2v.3) to
`experiments/data/fruitnet/` and extract it into `experiments/data/fruitnet/extracted/`, so that this folder contains
`Bad Quality_Fruits/`, `Good Quality_Fruits/` and `Mixed Qualit_Fruits/` (the folder names in the archive). SHA-256 of
the archive we used: `b84851e0c9101156bc537a7adfc4528289fa063d8a9a029ea4a6dd713cf5e53d` (3,253,463,240 bytes).
`Mixed/Lemon` (278 images) is excluded by the script because its label is ambiguous. The list of images used is
`experiments/outputs/c8/image_list.csv`.

**Places365.** From the official download page (http://places2.csail.mit.edu/download.html) take the 256×256
validation images (`val_256.tar`) and the Places365-Standard file list archive, which contains
`categories_places365.txt` and `places365_val.txt`. Extract them into `experiments/data/places365/`. The scripts remove
94 categories that may contain fruit, food or plants (`experiments/outputs/e2/places365_excluded_categories.json`) and split
the remaining 27,100 images by file order into a diagnostic pool (E2, 13,550 images) and a training pool (E5/E7, 13,550
images; `experiments/outputs/e5_places_train.csv`).
**Fruit-262 images are never used as backgrounds.**

**Released splits.** The per-image split lists used in the paper are in `experiments/outputs/e0/`:
`split_f360.csv` (Fruits-360: original split `split_orig` and our leakage-controlled by-fruit split `split_byfruit`) and
`split_f262.csv` (Fruit-262: `test` 27,084 / `adapt` 21,661 unlabeled / `oracle_val` 5,379, split by near-duplicate
clusters). The clean test subset is `clean_test_candidates.csv` minus `data/clean-test-excluded.csv` (2,156 images).
Images are matched by relative path (`path`), and each row also has a 64-bit pHash for checking.

## 5. Full pipeline: re-running the experiments (GPU)

> **Important before re-training.**
> 1. The training scripts **skip any configuration whose `experiments/outputs/<exp>/<exp_id>/result.json` already
>    exists**. This repository ships these JSON files (they are inputs of the analysis). To re-train, move them out of
>    the way first, e.g. `mv experiments/outputs experiments/outputs_released` and then copy back only
>    `outputs_released/e0`, `e2`, `e3`, `e5_places_train.csv` if you want to reuse our splits.
> 2. Training and evaluation scripts **append rows** to `data/results.csv` and `data/per-class.csv`, and several
>    scripts **overwrite** files in `data/`. Keep a copy of `data/` (or work in a separate clone) so the released
>    results stay untouched.
> 3. `run_group_c.sh` uses the Windows venv path `../.venv/Scripts/python.exe`. On Linux change the `PY=` line to
>    `../.venv/bin/python`.

Run all commands from the repository root, with `PYTHONIOENCODING=utf-8`. Steps in order:

| Step | Command | What it does | Device |
|---|---|---|---|
| E0.1 | `python experiments/scripts/e0_1_inventory.py` | inventory of Fruits-360 and Fruit-262 classes | CPU |
| E0.2 | `python experiments/scripts/e0_2_class_mapping.py` | label mapping → `data/class-mapping.csv`, `outputs/e0/shared-classes.csv` | CPU |
| E0.3 | `python experiments/scripts/e0_3_leakage_and_split.py` | pHash, leakage of original split, by-fruit split, Fruit-262 cluster split (seed 2026) → `outputs/e0/split_*.csv`, `data/e0-leakage.csv` | CPU |
| E0.4 | `python experiments/scripts/e0_4_export_and_review.py` | exports Fruit-262 images of the shared species to `experiments/data/f262_shared/` (needed by all later steps) and builds the manual-review page for the clean test subset | CPU |
| E1.0 | `python experiments/scripts/e1_0_cache.py` | packs images into uint8 arrays in `experiments/cache/` | CPU |
| E1 | `python experiments/scripts/e1_run.py` ; `python experiments/scripts/e1_run_lp.py` | ERM baselines: 3 backbones × 2 splits × {FT, LP, LP-FT} × seeds | GPU |
| E1b | `python experiments/scripts/e1b_ablation_r50.py` | ResNet-50 FT ablations (frozen BN statistics, lr 1e-5) | GPU |
| E2 | `python experiments/scripts/e2_forward_bridge.py` | forward bridge: makes Fruits-360 test images look "wild" (4 factors, 16 combinations), inference with 27 E1 models, Shapley values → `data/decomposition.csv`, `outputs/e2/shapley.csv` | GPU (inference) |
| E3 | `python experiments/scripts/e3_backward_bridge.py` | backward bridge: makes clean Fruit-262 test images look like Fruits-360 (white background, tight crop, 100 px) → `data/decomposition.csv` | GPU (inference) |
| E5.0 | `python experiments/scripts/e5_0_prepare.py` | fruit masks, WB mapping functions, Places365 training pool | CPU/GPU |
| E5 | `python experiments/scripts/e5_run.py` | 6 target-free fixes × 2 backbones × {FT, LP-FT} × 3 seeds | GPU |
| E6 | `python experiments/scripts/e6_run.py` | TTA (BN-adapt, Tent, T3A; inductive/transductive) and UDA (DANN, LMMD) using unlabeled Fruit-262 `adapt` images | GPU |
| E6 diag. | `python experiments/scripts/e6_diagnose_tent.py` | Tent collapse diagnostic → `outputs/e6/tent_diagnosis.csv` | GPU |
| E7 | `python experiments/scripts/e7_run.py` | (a) BG-only / geom-only ablation, (b) T3A on top of UDA checkpoints | GPU |
| C | `bash experiments/scripts/run_group_c.sh` | C3 foundation models, C6 SAR/SHOT, then `c_run.py`: C5 (strong RandomResizedCrop), C2 (target labels), C1 (seeds 3–9) | GPU |
| C8 | `python experiments/scripts/c8_fruitnet.py` | FruitNet inference with all source-val checkpoints → `data/fruitnet.csv` | GPU (inference) |
| C4 | `python experiments/scripts/c4_label_free_selection.py` | label-free checkpoint selection (entropy, IM, SND) from stored predictions → `data/analysis/c4-label-free-selection.csv` | CPU |
| B1/B2 | `python experiments/scripts/b1_cross_leakage.py` | cross-split near-duplicate check → `data/analysis/cross-leakage*.csv` | CPU |
| Clean test | `python experiments/scripts/eval_clean_test.py` ; `python experiments/scripts/backfill_worst5.py` | metrics on the 2,156-image clean subset; fill worst-5/collapsed columns | CPU |
| Analysis | `python paper/scripts/run_all.py` | all tests, tables and figures (Section 1) | CPU |

A single configuration can be trained directly, e.g.

```bash
python experiments/scripts/train.py --experiment e5 --backbone cnxt --split byfruit --finetune LP-FT --seed 0 \
       --family background --method BG-Places+geom --augment placesgeom --write-data 0
```

(`--write-data 0` = dry run that does not append to `data/`; see `python experiments/scripts/train.py -h`.)
The training protocol (balanced class sampling, AdamW, 3,000 steps, batch 128, warm-up + cosine, evaluation every 750
steps, checkpoint selection on source validation) is documented at the top of `train.py`. Hyper-parameters of
each method are in the docstrings of `augment.py`, `e6_tta.py`, `c6_sar_shot.py` and `c3_foundation_models.py`.

## 6. Paper tables / figures → scripts, inputs and GPU cost

All tables and figures are produced by `paper/scripts/run_all.py` (CPU, seconds). The "GPU cost" column gives
the training/adaptation GPU-hours needed to produce the **inputs** of each table again. It is the sum of the
`train_gpu_hours` column of `data/results.csv` over the runs involved (one value per `exp_id`; RTX 3090; includes
on-the-fly augmentation, and for transductive TTA also prediction). Inference-only steps (E2, E3, C8) and the Tent
diagnostic did not record GPU time; they are marked "not recorded". C3 recorded 0 training hours because the backbones
are frozen (only feature extraction and a linear probe).

GPU-hours per experiment group (from `data/results.csv`, 580 distinct runs, **47.3 GPU-hours in total**):

| Group | Runs | GPU-h | | Group | Runs | GPU-h |
|---|---|---|---|---|---|---|
| E1 ERM, seeds 0–2 | 54 | 4.14 | | E6 UDA, seeds 0–2 | 24 | 3.97 |
| E1 ERM, seeds 3–9 (C1) | 28 | 2.76 | | E6 UDA, seeds 3–9 (C1) | 28 | 4.60 |
| E1b ablation | 12 | 1.61 | | E6 TTA | 120 | 0.72 |
| E5 background (BG-Places+geom), seeds 0–2 | 12 | 1.37 | | E7a BG-only/geom-only, seeds 0–2 | 24 | 2.58 |
| E5 BG-Places+geom, seeds 3–9 (C1) | 28 | 3.20 | | E7a, seeds 3–9 (C1) | 28 | 3.27 |
| E5 colour/light (ColorJitter, WB, AugMix) | 36 | 8.74 | | E7b T3A on UDA | 48 | 0.30 |
| E5 style/Fourier (MixStyle, AmpMix) | 24 | 2.50 | | C2 target labels | 36 | 3.35 |
| C5 RRC 0.08–1 | 12 | 1.19 | | C6 SAR/SHOT | 60 | 3.00 |
| C3 foundation models | 6 | 0.00 | | | | |

| Paper item | Generated file | Produced by (function) | Input data | Experiments needed (GPU-h) |
|---|---|---|---|---|
| Table 1 – ERM gap | `tables/table1-domain-gap.tex` | `tables.py` (`table1`) | `results.csv`, `results-clean-test*.csv`, `stat-tests.csv` | E1 + E1b (8.5) |
| Table 2 – target-free fixes | `tables/table2-fixes-no-target.tex` | `tables.py` (`table2`) | same + `result.json` (selected step) | E5 (15.8) + E1 baselines |
| Table 3 – unlabeled-target methods (inductive) | `tables/table4-unlabeled-target.tex` | `tables.py` (`table4`) | same | E6 (9.3) + E7b (0.3) + C6 (3.0), on E1/E5 checkpoints |
| Table 4 – foundation models | `tables/table6-foundation-models.tex` | `tables.py` (`table6`) | `results.csv` | C3 (0 recorded; inference + linear probe) |
| Table 5 – FruitNet | `tables/table7-fruitnet.tex` | `tables.py` (`table7`) | `fruitnet.csv` | C8 (inference, not recorded) on E1/E5/E6/E7 checkpoints |
| Figure 1 – k-shot target labels | `figures/fig5-k-shot-cns.pdf` | `fig5_cnsplots.py` | `results.csv` | C2 (3.4) + C3 |
| Tables S1–S2 – hyperparameters | written by hand in the supplementary material | — | — | — |
| Table S3 – primary tests, 10 seeds | `tables/table8-stat-tests-10-seeds.tex` | `stat_tests.py` → `tables.py` (`table8`) | `preds_compact.npz`, `split_f262.csv`, `results.csv` | C1 seeds 3–9 (13.8) + seeds 0–2 runs |
| Table S4 – cross-split near duplicates | `tables/appendix-a9-cross-leakage.tex` | `tables.py` (`app_leakage`) | `analysis/cross-leakage*.csv`, `preds_compact.npz` | B1/B2 (CPU) |
| Table S5 – target-label reference points | `tables/table5-target-label-reference.tex` | `tables.py` (`table5`) | `results.csv`, `c2/*/target_labeled_images.json` | C2 (3.4) |
| Table S6 – background/geometry ablation | `tables/table3-ablation-bg-geom.tex` | `tables.py` (`table3`) | `results.csv`, `stat-tests.csv` | E7a (5.9) + C5 (1.2) + E5/E1 |
| Table S7 – foundation models, all columns | `tables/table6-foundation-models.tex` | `tables.py` (`table6`) | `results.csv` | C3 |
| Table S8 – synthetic decomposition | `tables/appendix-a4-decomposition.tex` | `tables.py` (`app_decomposition`) | `decomposition.csv`, `outputs/e2/shapley.csv` | E2/E3 (inference, not recorded) on E1 models |
| Table S9 – label-free checkpoint selection | `tables/appendix-a8-label-free-selection.tex` | `tables.py` (`app_c4`) | `analysis/c4-label-free-selection.csv` | C4 (CPU) from runs of C1/C2/C5 |
| Table S10 – compute cost | `tables/appendix-a5-cost.tex` | `tables.py` (`app_cost`) | `results.csv` (`train_gpu_hours`, `infer_ms_per_img`) | — |
| Table S11 – unlabeled-target methods (transductive) | `tables/appendix-a7-tta-transductive.tex` | `tables.py` (`table4("transductive")`) | as Table 3 | as Table 3 |
| Table S12 – source-val vs oracle-lite selection | `tables/appendix-a3-oracle-lite.tex` | `tables.py` (`app_oracle`) | `results.csv`, `result.json` | all training runs |
| Table S13 – all metrics, target-free | `tables/appendix-a1-full-no-target.tex` | `tables.py` (`app_full`) | `results.csv`, `results-clean-test*.csv` | E1, E5, E7a, C5 |
| Table S14 – all metrics, unlabeled target | `tables/appendix-a2-full-unlabeled-target.tex` | `tables.py` (`app_full`) | same | E6, E7b, C6 |
| Table S15 – FruitNet, all checkpoints | `tables/appendix-a10-fruitnet-full.tex` | `tables.py` (`table7`) | `fruitnet.csv` | C8 |
| Table S16 – all statistical tests (144 comparisons) | `tables/appendix-a6-stat-tests.tex` | `stat_tests.py` → `tables.py` (`app_stat_tests`) | `preds_compact.npz`, `split_f262.csv` | all compared runs |
| Figure S1 – BG/geom ablation | `figures/fig1-ablation-bg-geom-cns.pdf` | `figures_cnsplots.py` (`fig1`) | `results.csv` | E7a + E5 + C5 + E1 |
| Figure S2 – checkpoint selection | `figures/fig2-checkpoint-selection-cns.pdf` | `figures_cnsplots.py` (`fig2`) | `result.json` (`history`), `results.csv` | all by-fruit runs |
| Figure S3 – per-species accuracy | `figures/fig3-per-species-cns.pdf` | `figures_cnsplots.py` (`fig3`) | `per-class.csv` | E1, E5, E6 (LP-FT) |
| Figure S4 – Tent diagnostic | `figures/fig4-tent-collapse-cns.pdf` | `figures_cnsplots.py` (`fig4`) | `outputs/e6/tent_diagnosis.csv` | `e6_diagnose_tent.py` (not recorded) |

Numbers without a prefix refer to the main paper, numbers with the prefix S to its supplementary material. For the
journal, some tables were re-typeset by hand (column layout, rules, shortened captions, a version of the
foundation-model table without two columns in the main paper); their numbers are identical to the generated files listed here.

## 7. Scripts

**`experiments/scripts/`** (training, evaluation and data preparation)

| Script | Description |
|---|---|
| `train.py` | core train + evaluate routine for one configuration (ERM, augmentations, UDA, target labels); writes `result.json`, `probs_<selection>.npz`, the checkpoint `model_source-val.pt`, and appends rows to `data/results.csv` and `data/per-class.csv` |
| `augment.py` | GPU implementations of the target-free fixes (ColorJitter, WB emulator, AugMix+JSD, BG-Places+geom, MixStyle, AmpMix) |
| `e0_1_inventory.py` | E0.1 class inventory of both datasets |
| `e0_2_class_mapping.py` | E0.2 label mapping: Fruits-360 class → Fruit-262 species |
| `e0_3_leakage_and_split.py` | E0.3 pHash leakage measurement of the original split, by-fruit split, near-duplicate cluster split of Fruit-262 |
| `e0_4_export_and_review.py` | E0.4 exports the Fruit-262 images of the shared species and builds the manual-review page for the clean test subset |
| `e1_0_cache.py` | E1.0 builds the uint8 image caches |
| `e1_run.py`, `e1_run_lp.py` | E1 runners: ERM FT; ERM LP and LP-FT |
| `e1b_ablation_r50.py` | E1b ResNet-50 FT ablations (frozen BN statistics, lr 1e-5) |
| `diagnose_bn.py` | quick check of BN re-estimation on one checkpoint (not used in the paper's tables) |
| `e2_forward_bridge.py` | E2 forward bridge: synthetic studio→wild factors, Shapley decomposition (optional argument `generate`, `evaluate` or `all`, default `all`) |
| `e3_backward_bridge.py` | E3 backward bridge: wild→studio (background removal, tight crop, downsampling); same optional argument as E2 |
| `e5_0_prepare.py` | E5.0 preparation: fruit masks, WB mapping functions, Places365 training pool |
| `e5_run.py` | E5 runner for all target-free fixes |
| `e6_tta.py` | E6 test-time adaptation (BN-adapt, Tent, T3A) |
| `e6_run.py` | E6 runner for TTA and UDA (DANN, LMMD) |
| `e6_diagnose_tent.py` | E6 Tent collapse diagnostic |
| `e7_run.py` | E7 ablations (BG-only / geom-only; T3A on UDA checkpoints) |
| `c_run.py` | Group C runner (C5, C2, C1) |
| `run_group_c.sh`, `wait_group_c.sh` | Group C GPU queue / log watcher that waits for the queue |
| `c3_foundation_models.py` | C3 foundation models: CLIP zero-shot, CLIP/DINOv2 linear probes |
| `c4_label_free_selection.py` | C4 label-free checkpoint selection |
| `c6_sar_shot.py` | C6 SAR and SHOT |
| `c8_fruitnet.py` | C8 FruitNet evaluation |
| `b1_cross_leakage.py` | B1/B2 cross-split near-duplicate check |
| `eval_clean_test.py` | metrics on the clean test subset from stored probabilities |
| `backfill_worst5.py` | fills the worst-5 / collapsed columns of older result rows |
| `export_compact_preds.py` | **(added for this release)** builds `outputs/preds_compact.npz` from the full probability files |

**`paper/scripts/`** (analysis for the manuscript)

| Script | Description |
|---|---|
| `run_all.py` | runs the analysis scripts below in order |
| `common.py` | paths, loading and merging of result files, formatting helpers |
| `stat_tests.py` | cluster bootstrap over images, two-level bootstrap, paired t / Wilcoxon over seeds, McNemar per seed, Holm correction |
| `tables.py` | writes every LaTeX table |
| `figures.py` | writes every figure (plain matplotlib style) |
| `figures_cnsplots.py`, `fig5_cnsplots.py` | journal-style figures drawn with cnsplots (Section 1) |
| `compare_04_12.py` | compares the test conclusions of the 3-seed version (Dec 4) with the 10-seed version (Dec 6) and prints summary numbers |
| `clean_test_supplement.py` | clean-subset metrics for Group C runs (needs the full probabilities; skipped in this release) |

## 8. CSV files and columns

**`data/results.csv`** (one row per model × checkpoint-selection rule)

| Column | Meaning |
|---|---|
| `exp_id` | run identifier (Section 9) |
| `family` | method family: `erm`, `erm-ablation`, `color-light`, `background`, `style-fourier`, `geometry-baseline`, `tta`, `uda`, `target-labeled`, `foundation` |
| `method` | method name as in the paper (e.g. `ERM`, `BG-Places+geom`, `ERM+T3A`) |
| `backbone` | timm model name |
| `finetune` | `FT` full fine-tuning, `LP` linear probe, `LP-FT` linear probe then fine-tuning |
| `split` | Fruits-360 split: `by-fruit` (ours, leakage-controlled) or `orig` |
| `seed` | training seed |
| `selection` | checkpoint selection: `source-val` (main protocol, no target labels), `oracle-lite` (uses Fruit-262 `oracle_val` labels; reported separately), `last` |
| `setting` | `na`, `inductive` (adapt on `adapt`, evaluate on `test`), `transductive` (adapt on the `test` stream), `target-labeled`, `foundation` |
| `source_acc` | top-1 on the Fruits-360 test split of the same protocol |
| `target_top1`, `target_macro_acc` | top-1 / class-averaged accuracy on Fruit-262 test (27,084 images) |
| `target_worst_class_acc`, `target_worst5_acc` | accuracy of the worst species / mean of the 5 worst species |
| `target_n_collapsed` | number of species (of 54) with target accuracy < 5% |
| `target_ece` | expected calibration error on Fruit-262 test |
| `train_gpu_hours` | GPU-hours of training/adaptation (RTX 3090) |
| `infer_ms_per_img` | inference time per image (ms) |

**`results-clean-test.csv`, `analysis/results-clean-test-supplement.csv`**: the same metrics on the clean test subset
(`target_clean_*`). `n_clean_test` = images in the clean subset, `n_excluded` = images removed by manual review.

**`per-class.csv`**: `exp_id`, `selection`, `species`, `n_target` (test images of the species), `target_acc`.

**`decomposition.csv`**: `exp_id`, `backbone`, `finetune`, `split`, `seed`, `bridge` (`E2-forward` / `E3-backward`),
`factor_set`, `n`, `top1`, `macro_acc`. For E2, `factor_set` lists the active factors joined by `+` among `a_bg`
(background), `b_color` (colour / white balance), `c_geom` (geometry) and `d_quality` (image quality), or is `orig`
(original image) or `repasted-white` (fruit re-pasted on a white background, the empty factor set). For E3 it is
`L0-orig` (original), `L1-white-bg` (white background), `L2-tight-crop` (tight crop) or `L3-100px` (downsampled); the
suffix `|mask_ok` marks the subset with good masks.

**`fruitnet.csv`**: `top1_54` (top-1 over 54 classes), `top1_6cls` (restricted to the 6 FruitNet species),
suffixes `_good/_bad/_mixed` = FruitNet quality folders, `macro_*` = class-averaged.

**`class-mapping.csv`**: `f360_class` (Fruits-360 class), `n_train`, `n_test`, `f262_class` (Fruit-262 species),
`decision` (`keep` / `exclude`), `rule_or_reason` (matching rule or reason for exclusion).

**`e0-leakage.csv`**: per Fruits-360 class, `n_test`, `hamming_min_median` (median over test images of the minimum
Hamming distance Test→Training), `frac_d0`, `frac_d_le_4`, `frac_d_le_6` (fraction with distance 0, ≤4, ≤6).

**`clean-test-excluded.csv`**: `path` (image path), `decision` (`exclude` = removed).

**`outputs/e0/split_f360.csv`**: `path`, `f360_class`, `species`, `prefix` (video prefix), `index` (frame index),
`phash`, `split_orig` / `split_byfruit` (train/val/test in the original / by-fruit split), `byfruit_type` (how the
by-fruit split treats the class: `unseen-fruit`, `unseen-fruit(val=frame-block)` = unseen fruit with a frame-block
validation split, `unseen-viewpoint`).
**`outputs/e0/split_f262.csv`**: `file` (parquet file), `row` (row in the file), `species`, `phash`, `part` (`test`,
`adapt`, `oracle_val`), `path`.
Other files in `outputs/e0/`: `clean_test_candidates.csv` (`path`, `species`), `shared-classes.csv` (the 54 shared
species with image counts), `f360_classes.csv` and `f262_classes.csv` (class inventories).

**`analysis/stat-tests.csv`** (statistical tests): `family` comparison family, `A` / `B` method vs. baseline, `bb`
backbone, `finetune`, `setting_A`, `n_seed`, `exp_A` / `exp_B` (compared run identifiers, `;`-separated), `acc_A`, `acc_B`, `delta_pp`
(difference in percentage points), `ci_lo_pp` / `ci_hi_pp` (95% cluster-bootstrap CI over images), `p_img` (image-level
p), `ci2_*` / `p_2level` (two-level bootstrap over seeds and images), `p_seed_t` / `p_seed_wilcoxon` (tests over seeds),
`n_seed_same_sign` (seeds with the same sign), `A_lp_phase_picks` / `B_lp_phase_picks` (selected checkpoint lies in the
LP phase), `delta_s<k>_pp`, `ci_s<k>_*`, `mcn_s<k>_*` (per-seed difference, CI and McNemar test for seed k: discordant
counts `n10`, `n01`, p), `primary` (comparison belongs to the primary 10-seed family), `*_holm` (Holm-adjusted;
`*_holm_primary` = within the primary family), `mcn_n_seed_sig` (seeds with a significant McNemar test),
`concl_img` / `concl_2level` / `concl_seed` (conclusion: `+` better, `-` worse, `ns` not significant).

**Other analysis files** (`data/analysis/`):
* `per-species.csv`: per-species accuracy of ERM, BG+geom and BG+geom+LMMD (Figure S3);
* `checkpoint-selection.csv`: `step_sv` / `step_ol` (steps selected by source-val / oracle-lite), `top1_sv` / `top1_ol`,
  `regret_pp`;
* `c2-k-shot.csv`: `setting` (`Source+target` / `Target-only`), `k`, `n`, `top1_mean`, `top1_sd`;
* `c4-label-free-selection.csv`, `c4-summary.csv`, `c4-by-*.csv`: `criterion` (selection criterion), `picked_step`,
  `loss_*` (accuracy lost vs. the best checkpoint), `match_OL` / `match_SV` (agreement with oracle-lite / source-val);
* `cross-leakage.csv`, `cross-leakage-pairs.csv`: `check`, `n_le_k` / `frac_le_k` (count / fraction with Hamming
  distance ≤ k), `*_same_species` / `*_other_species`, `neighbour` (nearest reference image);
* `leakage-sensitivity.csv`: accuracy on all test images (`full`), without near-duplicate images (`filtered`), and the
  difference (`delta`);
* `test-image-clusters.csv`: near-duplicate cluster id (`cluster`) of each test image;
* `e2-shapley-recomputed.csv` and `experiments/outputs/e2/shapley.csv`: Shapley value of each factor;
* `fruitnet-comparison.csv`: paired comparisons on FruitNet;
* `comparison-04-12.csv`: suffix `_old` = 3-seed version, `_new` = 10-seed version; `changed_*` = conclusion changed.

**`result.json`** (per run): `exp_id`, `config` (command-line configuration), `backbone_timm`, `classes` (class order),
`n` (set sizes), `train_gpu_hours`, `history` (metrics at every evaluation step: source val/test, target test,
oracle_val), `selected_steps` (selected step per selection rule), `result_rows` (the rows written to `results.csv`).

**`outputs/preds_compact.npz`**: `keys` (`"<exp_id>|<selection>"`), `pred` (predicted class, uint8, 962 × 27,084),
`step` (selected step), `y` (true class), `path` (image paths, fixed order; the class order is `classes` in any
`result.json`).

## 9. Run identifiers

Run identifiers (folder names under `experiments/outputs/<exp>/` and the `exp_id` column):
`<EXP>-<method>-<backbone>-<finetune>-<split>-s<seed>`, e.g. `E5-placesgeom-cnxt-LP-FT-byfruit-s3`.

| Token | Meaning |
|---|---|
| `byfruit` / `orig` (split) | by-fruit split (ours, leakage-controlled) / original Fruits-360 split |
| `cnxt`, `r50`, `deit` | ConvNeXt-T, ResNet-50, DeiT-S |
| `FT`, `LP`, `LP-FT` | fine-tuning protocol |
| `E1B-ERM-<bnfrozen\|lr1e-5>-*` | E1b ablations: frozen BN statistics / learning rate 1e-5 |
| `cj`, `wb`, `augmix`, `placesgeom`, `mixstyle`, `ampmix` | ColorJitter, WB emulator, AugMix+JSD, BG-Places+geom, MixStyle, AmpMix-Places (E5) |
| `places`, `geom` | BG-Places only, geometry only (E7a) |
| `E6-<bnadapt\|tent\|t3a>-<ind\|tra>-<base exp_id>` | TTA on a base checkpoint, inductive / transductive |
| `E6-<dann\|lmmd>-<erm\|placesgeom>-*` | UDA without / with BG+geom augmentation |
| `E7-t3a-<ind\|tra>-<E6 UDA exp_id>` | T3A on top of a UDA checkpoint (E7b) |
| `C2-tgtonly-*` / `C2-srctgt-*`, `k<k>` / `full` | target labels only / source + target labels; k labeled images per species / all of `adapt` |
| `C3-<clip-b16\|dinov2-b14>-<zeroshot-P1\|zeroshot-P2\|linprobe-src\|linprobe-tgt>` | foundation models: zero-shot with prompt set P1/P2, linear probe trained on source / target labels |
| `C5-ERM-rrc008-*` | ERM with RandomResizedCrop area 0.08–1 |
| `C6-<sar\|shot>-<ind\|tra>-<base exp_id>` | SAR / SHOT |
| `s<seed>` | seed; seeds 3–9 of the main configurations come from Group C1 |

Note: the `split` column of `results.csv` spells the by-fruit split `by-fruit`, while run identifiers use `byfruit`.

## 10. Determinism and expected deviations

* **Analysis (Section 1) is deterministic.** Bootstrap resampling uses a fixed seed (2026), so re-running gives
  byte-identical tables and CSV files (verified, see Section 1).
* **Splits** are built with fixed seeds (2026 for E0 sampling and splits; 1000 + seed for the C2 choice of labeled
  target images; 2026 for the fixed 5,000-image `adapt` subset used by C4; 0 for the TTA stream order). The released
  split files are the ones used in the paper, so prefer them over re-generating.
* **Training is seeded but not bit-exact.** `train.py` sets `torch.manual_seed(seed)` and `np.random.seed(seed)`
  but enables `cudnn.benchmark`, TF32 and bf16 autocast for speed, and augmentations run on the GPU. Re-training
  therefore gives slightly different numbers, even on the same hardware. Expect differences of the order of the
  seed-to-seed standard deviations reported in the tables, not identical values. Conclusions in the paper are based on
  means over 3 or 10 seeds and on the tests in Tables 8 and 19 for this reason.
* Differences in GPU model, CUDA/cuDNN, PyTorch/timm versions, image decoding libraries (Pillow/OpenCV) and resizing
  can also change results slightly. Pretrained weights are fetched from the hub at run time. If a hub entry changes,
  results may change.
* Timing columns (`train_gpu_hours`, `infer_ms_per_img`) depend on the hardware and machine load.

## 11. What is not included, and changes made for this release

Not included (size, licenses, or no need for reproduction):
* dataset images (Section 4), preprocessed caches (`experiments/cache/`, about 25 GB);
* most model checkpoints (`model_source-val.pt`, about 40 GB in total). The 30 source-validation checkpoints of the
  main configurations (ERM and BG+geom: ConvNeXt-T and ResNet-50, FT and LP-FT, seeds 0–2, the starting points of all
  test-time and source-free adaptation runs; BG+geom+LMMD: LP-FT, both backbones, seeds 0–2; 3.1 GB) are archived on
  Zenodo: <https://doi.org/10.5281/zenodo.24961106>. Unzip the archive in the repository root; `SHA256SUMS.txt` and `classes.json`
  (output index → species) are included;
* full per-image probability files `probs_<selection>.npz` (about 2.4 GB; replaced by `preds_compact.npz`, which contains
  their argmax and is all the analysis needs) and the per-step prediction files `preds_per_step.npz` used by C4
  (its output `c4-label-free-selection.csv` is included);
* run logs, image mosaics of Places365 / Fruit-262 images, the HTML review page, and the 12 MB Fruits-360 per-image
  inventory `outputs/e0/f360_images.csv` (recreated by `e0_1_inventory.py`);
* WB_color_augmenter (third-party code; download it as in Section 4).

Changes compared with the author's working copy (code logic otherwise unchanged):
1. `paper/scripts/common.py`: `correct_per_image()` and `image_order()` read `experiments/outputs/preds_compact.npz` when
   the full `probs_*.npz` files are absent (new helpers `has_full_npz()`, `_compact()`). With the full files present
   the original code path is used.
2. `paper/scripts/run_all.py`: skips `clean_test_supplement.py` when the full `probs_*.npz` files are absent.
3. New script `experiments/scripts/export_compact_preds.py` that builds `preds_compact.npz` from the full files.
4. New scripts `paper/scripts/figures_cnsplots.py` and `fig5_cnsplots.py` for the journal-style figures (same data and
   filters as `figures.py`), with `requirements-figures.txt`.
5. Comments, docstrings, messages and `data/README.md` were translated into English, and calls to a private progress
   logger of the working environment were removed.
6. File and folder names, run identifiers, CSV column names and values, JSON/NPZ keys, Python identifiers and
   command-line flags were translated into English (e.g. `--write-data`, `--target-only`). The data were rewritten
   only by renaming: every number in the CSV, JSON and NPZ files is unchanged. Code logic is unchanged: all generated
   tables and CSV files are identical to those of the working copy apart from the renamed identifiers, the header
   comment of each table and the file name quoted in one caption (Table S8).

## 12. License

* **Code** (`*.py`, `*.sh`): MIT License, see [`LICENSE`](LICENSE).
* **Datasets are not covered by this license** and are not redistributed: Fruits-360 (CC BY-SA 4.0), Fruit-262
  (CC0 1.0 per its Kaggle page), FruitNet (CC BY 4.0), Places365 (terms of its providers). The released split / hash /
  file-name lists refer to these datasets. Use them under the terms of the corresponding dataset.
* **Third-party code** (WB_color_augmenter, MIT) and pretrained weights (timm, open_clip) are under their own licenses.
* **Result files and released lists** (`data/`, `experiments/outputs/`, generated tables and figures in
  `paper/`): Creative Commons Attribution 4.0 International (CC BY 4.0,
  <https://creativecommons.org/licenses/by/4.0/>). The underlying images keep the licenses of their datasets (above).
* **Checkpoints on Zenodo**: CC BY-SA 4.0, because the models were trained on Fruits-360 (CC BY-SA 4.0).

## 13. Citation

If you use this code or the released splits, please cite:

```bibtex
@article{vu2026studio,
  title   = {From Studio Frames to Photos in the Wild: A Leakage-Controlled Analysis of the Fruits-360 Gap with Few-Shot and Foundation-Model Reference Points},
  author  = {Vu, Cong-Minh},
  journal = {Vietnam Journal of Computer Science},
  year    = {[PLACEHOLDER]},
  doi     = {[PLACEHOLDER]}
}
```

Please also cite the datasets (Fruits-360, Fruit-262, FruitNet, Places365) and the methods you use. The manuscript
gives the references.
