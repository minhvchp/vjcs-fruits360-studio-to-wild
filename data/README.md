# Experimental data: data card

This directory contains only **real** data and results produced by the scripts in `experiments/scripts/`.
Every number reported for our own experiments is taken from here.
The column formats of the result files (`results.csv`, `decomposition.csv`, `per-class.csv`) are documented in section 8 of the top-level `README.md`.

## 1. Data sources (E0, 2026-12-02)

| Dataset | Pinned version | Licence | Notes |
|---|---|---|---|
| Fruits-360 (100×100) | git commit `bed1c24ee70de1569272de3882fbde88211c08b5` (release 2026.10.27.0) | CC BY-SA 4.0 | 278 classes (varieties/variants), white-background images captured from video |
| Fruit-262 (Hugging Face, parquet) | revision `1bb363383348d90e3867dd24153490468c2aa401` | **CC0 1.0** (Public Domain) according to the Kaggle page `aelchimminut/fruits262` (checked 2026-12-02). The HF page states no licence | 262 species, real-world web images. The Kaggle version lists 225,640 images; the HF version we use has 225,639 images (1 image difference) |

The raw data live in `experiments/data/` (not included in this release).

## 2. Class mapping → `class-mapping.csv`
Script: `experiments/scripts/e0_2_class_mapping.py`. Each row is one Fruits-360 class, with the columns `f360_class`, `n_train`, `n_test`, `f262_class` (shared species), `decision` (`keep` / `exclude`) and `rule_or_reason` (matching rule for kept classes, reason for excluded ones).
- **201/278** Fruits-360 classes are kept and grouped into **54 shared species** (varieties/variants merged; synonyms such as Kaki→persimmon,
  Maracuja→passion fruit, Pitahaya→dragonfruit, Mulberry→black mullberry).
- Excluded: classes with no corresponding species in Fruit-262; ambiguous classes (Cherry Wax, Plum, Melon Piel de Sapo, Caju seed, Corn);
  classes whose shape has been altered (Orange peeled, Strawberry Wedge).
- Fruits-360 images kept: Training 109,757, Test 36,564. Fruit-262 images in the 54 species: 54,124.
- The source data are strongly imbalanced: apple has 16,571 training images, mangosteen has 300. Fruit-262 has about 1,000 images/species,
  except nectarine with only 256.

## 3. Leakage in the original Fruits-360 split → `e0-leakage.csv`
Script: `experiments/scripts/e0_3_leakage_and_split.py`. Measured with a 64-bit pHash, as the smallest Hamming distance from each Test image
to the Training images of the same species. Each row of the file is one class.

| Split | Median min Hamming | d = 0 | d ≤ 4 | d ≤ 6 |
|---|---|---|---|---|
| Original (authors' Training/Test) | 2 | 43.5% | 81.5% | 87.8% |
| By-fruit block split (ours) | 10 | — | 11.2% | 23.1% |

Remark: the original Training and Test images are interleaved frames of the same video, so the original test accuracy reflects memorisation of images more than generalisation.

## 4. Splits
The per-image split lists are in `experiments/outputs/e0/split_f360.csv` and `split_f262.csv`, seed 2026.
- **Fruits-360, split `orig`** (original): Training → train (a random 10% held out as val), Test → test.
- **Fruits-360, split `byfruit`** (by-fruit blocks):
  - Species with ≥ 3 Fruits-360 classes (varieties): about 25% of the classes (at least 1) go to test, 1 class to val, the rest to train. This is the "unseen fruit" type.
  - Species with 2 classes: 1 class goes to test. The other class is split by frame range: 0–70% to train, 72–90% to val.
  - Species with 1 class: split by frame range. 0–70% to train, 72–80% to val, 82% and above to test. This is the "unseen viewpoint" type (column `byfruit_type` of `split_f360.csv`: `unseen-fruit`, `unseen-fruit(val=frame-block)`, `unseen-viewpoint`). Images in the gaps between the ranges are dropped.
  - Result: train 87,467, val 18,706, test 38,753, dropped 1,395.
  - By split type: 22 "unseen fruit" species, 9 "unseen fruit" species whose val is split by frame range, 23 "unseen viewpoint" species.
- **Fruit-262**:
  - Near-duplicate images within the same species are grouped (Hamming ≤ 6, union-find): 5,426 clusters with more than 1 image, containing 13,840 images; apart from one representative per cluster there are 8,414 redundant images (15.5%). (Corrected 2026-12-04: an earlier version wrongly stated "8,414 images in 5,426 clusters"; 8,414 is `sum(len(cluster) − 1)` in `e0_3_leakage_and_split.py`.) Test receives about 50% → 7,001 images in 2,747 clusters with >1 image, consistent. No broken images.
  - Split by cluster, so that near-duplicate images never fall into two different parts: test 27,084, adapt 21,661 (unlabelled images for UDA/TTA), oracle_val 5,379 (used only for the oracle-lite mode, reported separately).
- **Fruit-262, `clean_test` set** (clean test): 2,160 candidate images (40 images/species) drawn from the test part, reviewed manually
  on the page `experiments/outputs/e0/review-test-f262.html`. The list of excluded images is stored in `clean-test-excluded.csv`.
  - Review completed on 2026-12-02: 4/2,160 images excluded (mandarine, nectarine, lemon, grapefruit; 1 image each). **The clean test set has 2,156 images.**
  - Exclusion criteria shown on the review page: wrong species; not a photograph; fruit not clearly visible; only a processed product. Keep criteria: halved fruit, fruit on the plant, several fruits, cluttered background, small watermark.
  - Results on the clean set: `results-clean-test.csv`, computed by `experiments/scripts/eval_clean_test.py` from the saved prediction probabilities.

## 5. Conventions
- Backgrounds are never taken from Fruit-262 images for background replacement, because that would leak the target domain.
- "Worst class" metric: we report `target_worst5_acc` (mean of the 5 worst classes). `target_worst_class_acc` is kept in the file but equals 0 for every E1 configuration, so it is not used for comparisons. Also reported: `target_n_collapsed` = number of species (out of 54) with target accuracy < 5%.
- Every result that uses the `oracle_val` part must carry `selection=oracle-lite` and be reported separately.

## 6. E2/E3: causal decomposition → `decomposition.csv`
Each row corresponds to one model × one image version. Columns: `exp_id, backbone, finetune, split, seed, bridge, factor_set, n, top1, macro_acc`.

- **E2-forward** (forward bridge, `experiments/scripts/e2_forward_bridge.py`):
  - Images: 3,240 Fruits-360 test images from the by-fruit split, 60 images/species.
  - Factors: 4 on/off factors, a background, b colour/WB, c geometry, d quality. 16 combinations in total, plus the original image.
  - Models: the 27 E1 models trained on the by-fruit split.
  - The Shapley value of each factor is in `experiments/outputs/e2/shapley.csv`.
  - Background images come from **Places365** (val set, 256×256). Terms of use of the data: NOT VERIFIED (the TPAMI paper and the page places2.csail.mit.edu do not state them; the GitHub repository CSAILVision/places365 states that image copyright belongs to the image owners). Background images and composites are not redistributed.
    - 94 categories that may contain fruit/food were excluded; the list is in `outputs/e2/places365_excluded_categories.json`.
    - The rest is split even/odd into a diagnostic pool (E2, 13,550 images) and a training pool (for E5, 13,550 images).
    - **Fruit-262 images are never used as backgrounds.**
  - White-balance error emulation: WB_color_augmenter (Afifi & Brown, ICCV 2019; MIT), commit `e6bf2b8`.
- **E3-backward** (backward bridge, `experiments/scripts/e3_backward_bridge.py`):
  - Images: the 2,156 images of the Fruit-262 clean test set.
  - 4 cumulative levels:
    - L0: original image;
    - L1: background replaced with white;
    - L2: tight crop around the fruit;
    - L3: resolution reduced to 100 px.
  - Models: the 54 E1 models.
  - Masks produced with rembg 2.0.88, model `isnet-general-use`. Masks are binarised at threshold 0.5.
  - `factor_set` values with the suffix `|mask_ok` are the subset of 1,459 images whose mask meets the quality criteria: area 2–95% and intermediate-alpha region < 50%. Per-image information is in `outputs/e3/e3_sample.csv`.
- **E1b** (ResNet-50 ablation, rows with `family = erm-ablation` in `results.csv`):
  - `ERM-bnfrozen`: FT, but BN keeps the ImageNet statistics;
  - `ERM-lr1e-5`: FT with lr 1e-5.

## 7. E5: remedy families that use no target images
- Rows in `results.csv` have an `exp_id` of the form `E5-<transform>-<backbone>-<FT|LP-FT>-byfruit-s<seed>`.
- `family` takes one of three values: color-light, background, style-fourier.
- `method` takes one of six values: ColorJitter, WB-emulator, AugMix-JSD, BG-Places+geom, MixStyle, AmpMix-Places.
- Baseline for comparison: the E1 ERM rows with the same backbone, finetune, split and seed.
- Preprocessing (`experiments/scripts/e5_0_prepare.py`), using only source images and external images:
  - Fruits-360 fruit masks, using the same function as E2;
  - 10 WB mapping functions per image, from the WB emulator;
  - Places365 training background pool (13,550 images, odd half). This pool is disjoint from the E2 diagnostic pool. The file list is in `experiments/outputs/e5_places_train.csv`.
- No Fruit-262 image is used at all, not even unlabelled ones.
- Details of each transform and its hyperparameters: docstring of `experiments/scripts/augment.py`.
- `train_gpu_hours` includes the time spent generating the augmentations. AugMix uses gradient checkpointing.

## 8. E6: UDA and TTA (USES unlabelled Fruit-262 images, reported separately)
- **TTA** (`experiments/scripts/e6_tta.py`):
  - `exp_id` form: `E6-<bnadapt|tent|t3a>-<ind|tra>-<base exp_id>`.
  - `family` = tta; `method` = `<base method>+<TTA>`; `setting` = inductive | transductive.
  - `selection` = source-val of the base checkpoint.
  - `train_gpu_hours` = adaptation time. For transductive runs this time also includes prediction.
- **UDA**:
  - `exp_id` form: `E6-<dann|lmmd>-<erm|placesgeom>-<backbone>-LP-FT-byfruit-s<seed>`.
  - `family` = uda; `setting` = inductive.
  - Unlabelled target images come from the `adapt` part (21,661 images). The labels of this part are never read into the training loop.
- Hyperparameter details: docstrings of `e6_tta.py` and `train.py`.
- **Caveat when reading the UDA-on-ERM results**: under source-val checkpoint selection, DANN/LMMD-ERM is almost always selected at step
  750 or 1500. These two steps belong to the LP phase, where λ=0, so domain alignment has no effect yet. The source-val rows are therefore
  effectively linear probes. The effect of UDA is only visible in the oracle-lite rows, which are reported separately. The per-step
  history is in `experiments/outputs/e6/<exp_id>/result.json` (`history`, `selected_steps`).
- Tent-LN diagnosis (explanatory only, not a main result): `experiments/scripts/e6_diagnose_tent.py`
  → `experiments/outputs/e6/tent_diagnosis.csv`.

## 9. E7: ablation (2026-12-04)
- **(a) Components of BG-Places+geom.** This part uses no target images, so it is compared in the same table as E5.
  - `exp_id` form: `E7-<places|geom>-<backbone>-<FT|LP-FT>-byfruit-s<seed>`.
  - `method` = BG-Places-only or geom-only.
    - BG-Places-only: background replaced with a Places image, fruit position and size unchanged.
    - geom-only: 1–3 copies of the fruit with random scale, position and flip, placed on a white background.
  - Everything else is identical to E5 `placesgeom`.
- **(b) T3A on top of the E6 UDA checkpoints.** This part uses unlabelled Fruit-262 images, so it is reported separately, like E6.
  - `exp_id` form: `E7-t3a-<ind|tra>-<UDA exp_id>`.
  - `family` = tta.
- Script: `experiments/scripts/e7_run.py`. Log: `experiments/outputs/e7_log.txt`.

## 10. Group C: additional experiments (2026-12-04)
- **B1/B2 (CPU, `experiments/scripts/b1_cross_leakage.py`)** → `analysis/cross-leakage.csv` and `cross-leakage-pairs.csv`.
  - Smallest pHash Hamming distance from each Fruit-262 `test` image (27,084 images), across all species:
    - to `adapt`: 193 images (0.71%) at ≤ 6 bits, **all 193 of a different species** (0 of the same species, as expected from the cluster-based split); 975 images at ≤ 8 bits (310 of the same species, 1.1%); median 14;
    - to `oracle_val`: 66 images at ≤ 6 bits, all 66 of a different species; 296 images at ≤ 8 bits (116 of the same species);
    - to Fruits-360 (all splits): no exact duplicates; 146 images at ≤ 6 bits, only 6 of the same species (mostly pHash collisions of plain-background images, e.g. cantaloupe).
  - The exact-duplicate (0-bit) cross-species pairs between `test` and `adapt` (63 images) fall into easily confused species, e.g. tangelo/orange, tamarillo/tomato, clementine/mandarine. This is **label noise already present in Fruit-262** (the same image carries two labels), not leakage.
- **Every new run** (`train.py` after 2026-12-04) additionally saves `preds_per_step.npz`, containing:
  - predictions and confidences on test at every evaluation step;
  - probabilities on a fixed set of 5,000 `adapt` images, WITHOUT labels (used for C4: checkpoint selection by entropy/SND [saito2021tune]).
- **C1:** seeds 3–9 for the following configurations, with the same exp_id scheme/protocol as seeds 0–2:
  - ERM, BG+geom × {cnxt, r50} × {FT, LP-FT};
  - BG+geom+LMMD, LMMD-ERM × {cnxt, r50} × LP-FT;
  - BG-only, geom-only × cnxt × {FT, LP-FT}.
- **C2: USES TARGET LABELS, reported separately as a reference point** (family `target-labeled`). Labelled images are taken only from `adapt`, chosen by seed; the list is in `target_labeled_images.json`:
  - target only, the whole of `adapt` (21,661 images) × {cnxt, r50} × FT;
  - Fruits-360 + k images/species, each batch half source, half target;
  - target only, k images/species; k ∈ {1, 5, 10, 25, 50}, cnxt LP-FT.
  - An extra selection rule `last` (final checkpoint) is added.
- **C3: foundation models, separate table** (`c3_foundation_models.py`). CLIP ViT-B/16 zero-shot with 2 fixed prompts; only the spelling of species names is corrected, e.g. prikly→prickly. Linear probe on CLIP and DINOv2 ViT-B/14:
  - λ chosen on Fruits-360 val;
  - the linear-probe reference point on labelled `adapt` uses λ chosen on oracle_val.
  - Warning: the pre-training data are web images and may overlap in distribution with Fruit-262.
- **C5:** ERM with RandomResizedCrop area 0.08–1 × {cnxt, r50} × {FT, LP-FT} × seeds 0–2.
- **C6: uses unlabelled target images, reported separately like E6:**
  - SAR (online + inductive) on the 24 E6 base checkpoints;
  - SHOT (inductive) on the 12 LP-FT checkpoints.
  - The original papers did not run these two methods on ConvNeXt-T/R50-BN and did not use a bare linear head. Detailed configuration in the docstring of `c6_sar_shot.py`.
- **C8: FruitNet** [meshram2022fruitnet], CC BY 4.0 (Mendeley 10.17632/b6fftwbr2v.3; the SHA-256 of the zip matches the API), inference ONLY → `fruitnet.csv`.
  - 19,248 images of 6 species: apple, banana, guava, lime, orange, pomegranate.
  - The 278 images in `Mixed/Lemon` are excluded because of the ambiguous label (the dataset paper calls them lime).
  - Pomegranate accounts for 7,252 images, so macro accuracy is also reported. Top-1 is reported over the 54 classes and over the 6 present classes.
- **C7 was not run** (hyperparameter grid, reproduction on Office-31): discussed in the Limitations section of the paper.

## 11. Runtime environment (recorded 2026-12-04)
- Added for C3 (2026-12-04): open_clip_torch 4.2.2 (OpenAI CLIP weights via open_clip), DINOv2 via timm 1.0.31.
- GPU: 1 × NVIDIA GeForce RTX 3090 (24 GB). Operating system: Windows 11.
- Software: Python 3.12.10, PyTorch 2.11.0+cu128, timm 1.0.31, NumPy 2.5.4.
- Pre-trained weights are obtained through timm. The timm model name is recorded in the `backbone`/`backbone_timm` field.
