"""Train + evaluate one configuration (shared by E1 and the later remedy experiments).

Fixed protocol for EVERY method (as reported in the paper):
  - Source: Fruits-360 (54 shared species), split 'orig' (original Fruits-360 split) or 'byfruit' (by-fruit); 100×100 images upscaled to 224 with bilinear.
  - Species-balanced sampling (pick a species uniformly, then an image uniformly within it), because the number of images
    per source species varies by up to 55× while Fruit-262 is nearly balanced; avoids mixing label (prior) shift into the domain gap.
  - Standard ERM augmentation: RandomResizedCrop (area 0.7–1, aspect ratio 3/4–4/3) + horizontal flip, done on the GPU.
    NO colour transforms (those form a separate remedy family).
  - AdamW, wd 0.05 (not applied to bias/norm), batch 128, 3000 steps, 5% warmup + cosine, bf16 autocast.
    FT: backbone lr 1e-4, head lr 1e-3. LP: head only, lr 1e-3, network in eval mode. LP-FT: first half LP, second half FT (lr 1e-4 for everything).
  - Evaluation every 750 steps on: source val, source test, Fruit-262 test, Fruit-262 oracle_val.
    Checkpoint selection by source val ('source-val', main report) and by oracle_val ('oracle-lite', reported separately).
  - E6: --uda dann|lmmd: batch of 128 source + 128 UNLABELLED target images (the 'adapt' part, RandomResizedCrop+flip as for the source);
    DANN: domain discriminator 1024-1024-1 (dropout 0.5) on pre-logit features, GRL with λ_p = 2/(1+e^{-10p})-1,
    discriminator lr 1e-3 (AdamW). LMMD: λ_p × w × LMMD on pre-logit features. p is computed over the phase in which the backbone is updated.
  - E5/E7: --augment adds the transforms of augment.py (augmentation cost is included in train_gpu_hours).
  - C (added 2026-12-04):
      --rrc-min: minimum area of the source RandomResizedCrop (default 0.7; C5 uses 0.08 = torchvision default).
      --target-labels k: use k LABELLED images per species taken from the 'adapt' part of Fruit-262 (-1 = all of 'adapt'); batch is half
        source, half target (species-balanced); --target-only 1: train only on the labelled target images (no Fruits-360).
        Adds the 'last' selection (final checkpoint). This setting USES TARGET LABELS → reported separately (reference point).
      Every new run additionally saves preds_per_step.npz: predictions + confidences on Fruit-262 test at EVERY evaluation step,
        and probabilities on a fixed set of 5,000 'adapt' images (NO labels), used for the label-free checkpoint-selection criteria (C4)
        and for final-checkpoint results without re-running.
Outputs: experiments/outputs/<experiment>/<exp_id>/{result.json, probs_<selection>.npz, model_source-val.pt}; rows appended to data/results.csv and data/per-class.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
E0 = EXP_DIR / "outputs" / "e0"
CACHE = EXP_DIR / "cache"
BACKBONE = {"r50": "resnet50.tv2_in1k", "cnxt": "convnext_tiny.fb_in1k", "deit": "deit_small_patch16_224.fb_in1k"}
SPLIT_NAMES = {"orig": "orig", "byfruit": "by-fruit"}
RESULT_COLS = ["exp_id", "family", "method", "backbone", "finetune", "split", "seed", "selection", "setting", "source_acc",
          "target_top1", "target_macro_acc", "target_worst_class_acc", "target_worst5_acc", "target_n_collapsed", "target_ece", "train_gpu_hours", "infer_ms_per_img"]
CLASS_COLS = ["exp_id", "selection", "species", "n_target", "target_acc"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
S = 224
COLLAPSE_THR = 0.05  # species with target acc < 5% count as "collapsed" (decided 2026-12-02)


# ---------------------------------------------------------------- data
def load_data(split: str, adapt: bool = False) -> dict:
    classes = json.loads((CACHE / "classes.json").read_text(encoding="utf-8"))
    code = {l: i for i, l in enumerate(classes)}
    f360 = list(csv.DictReader(open(E0 / "split_f360.csv", encoding="utf-8")))
    f262 = list(csv.DictReader(open(E0 / "split_f262.csv", encoding="utf-8")))
    a360 = np.load(CACHE / "f360_100.npy", mmap_mode="r")
    a262 = np.load(CACHE / "f262_224.npy", mmap_mode="r")
    cols = "split_orig" if split == "orig" else "split_byfruit"
    d = {"classes": classes}
    for part in ("train", "val", "test"):
        ix = np.array([i for i, r in enumerate(f360) if r[cols] == part])
        d[f"src_{part}"] = (torch.from_numpy(np.ascontiguousarray(a360[ix])),
                            torch.tensor([code[f360[i]["species"]] for i in ix]))
        d[f"src_{part}_ix"] = torch.from_numpy(ix)  # global index into f360_100.npy (for the E5 masks/WB)
    for part in ("test", "oracle_val") + (("adapt",) if adapt else ()):
        ix = np.array([i for i, r in enumerate(f262) if r["part"] == part])
        d[f"tgt_{part}"] = (torch.from_numpy(np.ascontiguousarray(a262[ix])),
                            torch.tensor([code[f262[i]["species"]] for i in ix]))
        d[f"tgt_{part}_path"] = [f262[i]["path"] for i in ix]
    return d


class BalancedSampler:
    """Pick a species uniformly, then an image uniformly within the species."""

    def __init__(self, y: torch.Tensor, g: torch.Generator):
        self.order = torch.argsort(y)
        count = torch.bincount(y)
        self.head_ids = torch.cumsum(count, 0) - count
        self.count = count
        self.g = g

    def __call__(self, n: int) -> torch.Tensor:
        c = torch.randint(len(self.count), (n,), generator=self.g)
        pos = self.head_ids[c] + (torch.rand(n, generator=self.g) * self.count[c]).long()
        return self.order[pos]


def normalize_img(x: torch.Tensor) -> torch.Tensor:
    return ((x - MEAN.to(x.device)) / STD.to(x.device)).contiguous(memory_format=torch.channels_last)


def rrc_gpu(x8: torch.Tensor, g: torch.Generator, area_range=(0.7, 1.0), aspect_range=(3 / 4, 4 / 3)) -> torch.Tensor:
    """RandomResizedCrop + horizontal flip per image, via affine_grid; x8: B×H×W×3 uint8 on GPU → B×3×224×224 float [0,1]."""
    return rrc_f(x8.permute(0, 3, 1, 2).float() / 255, g, area_range, aspect_range)


def rrc_f(x: torch.Tensor, g: torch.Generator, area_range=(0.7, 1.0), aspect_range=(3 / 4, 4 / 3)) -> torch.Tensor:
    """Like rrc_gpu but takes float images B×3×H×W [0,1] (used after the E5 augmentations)."""
    b = x.shape[0]
    s = torch.empty(b).uniform_(*area_range, generator=g)
    r = torch.exp(torch.empty(b).uniform_(math.log(aspect_range[0]), math.log(aspect_range[1]), generator=g))
    w = torch.sqrt(s * r).clamp(max=1)
    h = torch.sqrt(s / r).clamp(max=1)
    cx = (torch.rand(b, generator=g) * 2 - 1) * (1 - w)
    cy = (torch.rand(b, generator=g) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(b, generator=g) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = w * flip, cx, h, cy
    grid = F.affine_grid(theta.to(x.device), (b, 3, S, S), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def to_224(x8: torch.Tensor) -> torch.Tensor:
    x = x8.permute(0, 3, 1, 2).float() / 255
    if x.shape[-1] != S:
        x = F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)
    return x


# ---------------------------------------------------------------- UDA (E6)
class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def lmmd_loss(fs, ft, ys, pt, n_cls: int, kernel_mul: float = 2.0, kernel_num: int = 5) -> torch.Tensor:
    """LMMD (class-weighted local MMD, as in the DSAN code): source uses true labels, target uses softmax (detached);
    only classes present in both the source batch and the target pseudo-labels are used; multi-bandwidth Gaussian kernel (5 kernels, factor 2)."""
    ws = F.one_hot(ys, n_cls).float()
    has = (ws.sum(0) > 0) & (F.one_hot(pt.argmax(1), n_cls).sum(0) > 0)
    if has.sum() == 0:
        return fs.sum() * 0
    ws = ws / ws.sum(0).clamp_min(1e-8) * has
    wt = pt / pt.sum(0).clamp_min(1e-8) * has
    z = torch.cat([fs, ft])
    L2 = torch.cdist(z, z) ** 2
    n = len(z)
    bw = (L2.sum() / (n * n - n)).detach() / kernel_mul ** (kernel_num // 2)
    K = sum(torch.exp(-L2 / (bw * kernel_mul ** i)) for i in range(kernel_num))
    b = len(fs)
    return ((ws @ ws.T * K[:b, :b]).sum() + (wt @ wt.T * K[b:, b:]).sum() - 2 * (ws @ wt.T * K[:b, b:]).sum()) / has.sum()


# ---------------------------------------------------------------- evaluation
def compute_metrics(logit: torch.Tensor, y: torch.Tensor, n_cls: int) -> dict:
    p = logit.float().softmax(1)
    conf, pred = p.max(1)
    correct = (pred == y).float()
    per_class = torch.full((n_cls,), float("nan"))
    n = torch.bincount(y, minlength=n_cls)
    for c in range(n_cls):
        if n[c] > 0:
            per_class[c] = correct[y == c].mean()
    ece = torch.zeros(())
    edges = torch.linspace(0, 1, 16)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean() * (correct[m].mean() - conf[m].mean()).abs()
    has = ~torch.isnan(per_class)
    return {"top1": correct.mean().item(), "macro_acc": per_class[has].mean().item(), "worst_class_acc": per_class[has].min().item(),
            "worst5_acc": per_class[has].sort().values[:5].mean().item(),  # mean of the 5 worst classes (worst-class is always 0 in E1)
            "n_collapsed": int((per_class[has] < COLLAPSE_THR).sum().item()),  # number of "collapsed" species: acc < 5%
            "ece": ece.item(), "per_class": per_class.tolist(), "n_per_class": n.tolist()}


@torch.no_grad()
def predict(model, x8: torch.Tensor, bs: int = 256) -> tuple[torch.Tensor, float]:
    model.eval()
    out = []
    torch.cuda.synchronize()
    t = time.perf_counter()
    for i in range(0, len(x8), bs):
        xb = normalize_img(to_224(x8[i:i + bs].cuda(non_blocking=True)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(xb).float().cpu())
    torch.cuda.synchronize()
    return torch.cat(out), (time.perf_counter() - t) * 1000 / len(x8)


# ---------------------------------------------------------------- training
def make_param_groups(model, lr_backbone: float, lr_head: float, wd: float, head_only: bool):
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    group = {(True, True): [], (True, False): [], (False, True): [], (False, False): []}
    for p in model.parameters():
        is_head = id(p) in head_ids
        if head_only and not is_head:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        group[(is_head, p.ndim > 1)].append(p)
    return [{"params": ps, "lr": lr_head if d else lr_backbone, "weight_decay": wd if w else 0.0}
            for (d, w), ps in group.items() if ps]


def run(a) -> dict:
    exp_id = a.exp_id or f"{a.experiment.upper()}-{a.method}-{a.backbone}-{a.finetune}-{a.split}-s{a.seed}"
    out = EXP_DIR / "outputs" / a.experiment / exp_id
    if (out / "result.json").exists():
        print("Skipped (already exists):", exp_id)
        return json.loads((out / "result.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    g = torch.Generator().manual_seed(a.seed)

    d = load_data(a.split, adapt=True)
    n_cls = len(d["classes"])
    model = timm.create_model(BACKBONE[a.backbone], pretrained=True, num_classes=n_cls).cuda()
    model = model.to(memory_format=torch.channels_last)
    x_tr, y_tr = d["src_train"]
    sampler = BalancedSampler(y_tr, g)
    rrc_scale = (a.rrc_min, 1.0)
    # C4: fixed subset of 5,000 'adapt' images (independent of the seed); only probabilities are used, NOT labels
    ix_val_ul = torch.randperm(len(d["tgt_adapt"][0]), generator=torch.Generator().manual_seed(2026))[:5000].sort().values
    x_val_ul = d["tgt_adapt"][0][ix_val_ul]
    preds_per_step = {"step": [], "pred": [], "conf": [], "probs_adapt": []}
    tgt_sampler = None
    if a.target_labels != 0:  # C2: LABELLED target images from the 'adapt' part (k images/species, chosen by seed)
        x_ad_all, y_ad_all = d["tgt_adapt"]
        gk = torch.Generator().manual_seed(1000 + a.seed)
        pick_k = []
        for c in range(n_cls):
            ic = torch.nonzero(y_ad_all == c).squeeze(1)
            ic = ic[torch.randperm(len(ic), generator=gk)]
            pick_k.append(ic if a.target_labels < 0 else ic[:a.target_labels])
        pick_k = torch.cat(pick_k).sort().values
        x_tl, y_tl = x_ad_all[pick_k], y_ad_all[pick_k]
        tgt_sampler = BalancedSampler(y_tl, g)
        (out / "target_labeled_images.json").write_text(json.dumps(
            [d["tgt_adapt_path"][i] for i in pick_k.tolist()], ensure_ascii=False), encoding="utf-8")
    aug = None
    if a.augment != "none":
        from augment import Augmenter
        aug = Augmenter(a.augment, d, model, a.backbone, CACHE, rrc_f, g)
    dis = opt_d = None
    if a.uda != "none":
        assert aug is None or aug.n_views == 1, "UDA cannot be combined with AugMix"
        x_ad = d["tgt_adapt"][0]  # UNLABELLED target images (the 'adapt' part); labels are never loaded into the loop
        if a.uda == "dann":
            dim = model.num_features
            dis = torch.nn.Sequential(torch.nn.Linear(dim, 1024), torch.nn.ReLU(), torch.nn.Dropout(0.5),
                                      torch.nn.Linear(1024, 1024), torch.nn.ReLU(), torch.nn.Dropout(0.5),
                                      torch.nn.Linear(1024, 1)).cuda()
            opt_d = torch.optim.AdamW(dis.parameters(), lr=a.lr_lp, weight_decay=0.0)

    def make_opt(mode: str, n_steps: int, step0: int):
        if mode == "LP":
            ps = make_param_groups(model, 0.0, a.lr_lp, a.wd, head_only=True)
        elif mode == "FT-after-LP":
            ps = make_param_groups(model, a.lr, a.lr, a.wd, head_only=False)
        else:
            ps = make_param_groups(model, a.lr, a.lr * 10, a.wd, head_only=False)
        opt = torch.optim.AdamW(ps, betas=(0.9, 0.999))
        wu = max(1, int(0.05 * n_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda t: (t + 1) / wu if t < wu else 0.5 * (1 + math.cos(math.pi * (t - wu) / max(1, n_steps - wu))))
        return opt, sched, step0 + n_steps

    if a.finetune == "LP":
        phases = [("LP", a.steps)]
    elif a.finetune == "LP-FT":
        phases = [("LP", a.steps // 2), ("FT-after-LP", a.steps - a.steps // 2)]
    else:
        phases = [("FT", a.steps)]

    history, t_train, step = [], 0.0, 0
    probs = {}
    for mode, n_steps in phases:
        opt, sched, end_step = make_opt(mode, n_steps, step)
        while step < end_step:
            model.train(mode != "LP")
            if a.bn_frozen:  # ablation: keep the ImageNet BN statistics (BN in eval mode); gamma/beta are still learned
                for mod in model.modules():
                    if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                        mod.eval()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ix = sampler(a.bs)
            yb = y_tr[ix].cuda(non_blocking=True)
            if a.uda != "none":
                with torch.no_grad():
                    x_src = torch.cat(aug(x_tr[ix].cuda(non_blocking=True), ix)) if aug else rrc_gpu(x_tr[ix].cuda(non_blocking=True), g, rrc_scale)
                    it = torch.randint(len(x_ad), (a.bs,), generator=g)
                    xb = normalize_img(torch.cat([x_src, rrc_gpu(x_ad[it].cuda(non_blocking=True), g)]))
                # λ_p = 2/(1+exp(-10p)) - 1 as a function of the progress p of the phase that updates the backbone (= 0 in the LP phase)
                lam = 0.0 if mode == "LP" else 2 / (1 + math.exp(-10 * (step - (end_step - n_steps)) / n_steps)) - 1
                b = len(yb)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f = model.forward_head(model.forward_features(xb), pre_logits=True)
                    lg = model.get_classifier()(f)
                    loss = F.cross_entropy(lg[:b], yb)
                    if a.uda == "dann":
                        dom = torch.cat([torch.ones(b), torch.zeros(b)]).cuda()
                        loss = loss + a.uda_w * F.binary_cross_entropy_with_logits(
                            dis(_GRL.apply(f.float(), lam)).squeeze(1).float(), dom)
                if a.uda == "lmmd":
                    loss = loss + a.uda_w * lam * lmmd_loss(f[:b].float(), f[b:].float(), yb,
                                                           lg[b:].float().softmax(1).detach(), n_cls)
                if opt_d is not None:
                    opt_d.zero_grad(set_to_none=True)
            elif tgt_sampler is not None:  # C2: source + labelled target (or target only)
                if a.target_only:
                    jt = tgt_sampler(a.bs)
                    xb = normalize_img(rrc_gpu(x_tl[jt].cuda(non_blocking=True), g))
                    yb = y_tl[jt].cuda(non_blocking=True)
                else:
                    jt = tgt_sampler(a.bs // 2)
                    js = ix[:a.bs - a.bs // 2]
                    xb = normalize_img(torch.cat([rrc_gpu(x_tr[js].cuda(non_blocking=True), g, rrc_scale),
                                              rrc_gpu(x_tl[jt].cuda(non_blocking=True), g)]))
                    yb = torch.cat([y_tr[js], y_tl[jt]]).cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(xb), yb)
            elif aug is None:
                xb = normalize_img(rrc_gpu(x_tr[ix].cuda(non_blocking=True), g, rrc_scale))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(xb), yb)
            else:
                with torch.no_grad():
                    xb = normalize_img(torch.cat(aug(x_tr[ix].cuda(non_blocking=True), ix)))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = aug.loss(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if opt_d is not None:
                opt_d.step()
            sched.step()
            torch.cuda.synchronize()
            t_train += time.perf_counter() - t0
            step += 1
            if step % 100 == 0:
                print(f"[{exp_id}] step {step}/{a.steps} loss {loss.item():.4f} ({t_train / step * 1000:.0f} ms/step)", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                item = {"step": step}
                for k in ("src_val", "src_test", "tgt_test", "tgt_oracle_val"):
                    lg, ms = predict(model, d[k][0])
                    item[k] = compute_metrics(lg, d[k][1], n_cls)
                    if k == "tgt_test":
                        item["infer_ms_per_img"] = ms
                        probs[step] = lg.softmax(1).half().numpy()
                        cf, pr = lg.float().softmax(1).max(1)
                        preds_per_step["step"].append(step)
                        preds_per_step["pred"].append(pr.to(torch.uint8).numpy())
                        preds_per_step["conf"].append(cf.half().numpy())
                lg_ul, _ = predict(model, x_val_ul)
                preds_per_step["probs_adapt"].append(lg_ul.softmax(1).half().numpy())
                print(f"[{exp_id}] EVAL step {step}: " + ", ".join(
                    f"{k} {item[k]['top1']:.4f}" for k in ("src_val", "src_test", "tgt_test", "tgt_oracle_val")), flush=True)
                history.append(item)
                if item["src_val"]["top1"] >= max(m["src_val"]["top1"] for m in history):
                    torch.save(model.state_dict(), out / "model_source-val.pt")  # checkpoint selected by source val (for E2/E3, BN-adapt…)

    # checkpoint selection: ties go to the later step
    picks = {
        "source-val": max(history, key=lambda m: (m["src_val"]["top1"], m["step"])),
        "oracle-lite": max(history, key=lambda m: (m["tgt_oracle_val"]["top1"], m["step"])),
    }
    if a.target_labels != 0:
        picks["last"] = history[-1]
    np.savez_compressed(out / "preds_per_step.npz", step=np.array(preds_per_step["step"]), pred=np.stack(preds_per_step["pred"]),
                        conf=np.stack(preds_per_step["conf"]), y=d["tgt_test"][1].numpy(),
                        probs_adapt=np.stack(preds_per_step["probs_adapt"]), ix_adapt=ix_val_ul.numpy())
    hours = t_train / 3600
    result_rows, class_rows = [], []
    for sel, m in picks.items():
        t = m["tgt_test"]
        result_rows.append({"exp_id": exp_id, "family": a.family, "method": a.method, "backbone": BACKBONE[a.backbone],
                        "finetune": a.finetune, "split": SPLIT_NAMES[a.split], "seed": a.seed, "selection": sel,
                        "setting": a.setting, "source_acc": round(m["src_test"]["top1"], 5),
                        "target_top1": round(t["top1"], 5), "target_macro_acc": round(t["macro_acc"], 5),
                        "target_worst_class_acc": round(t["worst_class_acc"], 5),
                        "target_worst5_acc": round(t["worst5_acc"], 5),
                        "target_n_collapsed": t["n_collapsed"], "target_ece": round(t["ece"], 5),
                        "train_gpu_hours": round(hours, 4), "infer_ms_per_img": round(m["infer_ms_per_img"], 4)})
        for c, l in enumerate(d["classes"]):
            class_rows.append({"exp_id": exp_id, "selection": sel, "species": l, "n_target": t["n_per_class"][c],
                             "target_acc": round(t["per_class"][c], 5)})
        np.savez_compressed(out / f"probs_{sel}.npz", probs=probs[m["step"]], y=d["tgt_test"][1].numpy(), step=m["step"],
                            path=np.array(d["tgt_test_path"]))
    res = {"exp_id": exp_id, "config": vars(a), "backbone_timm": BACKBONE[a.backbone], "classes": d["classes"],
          "n": {k: len(d[k][1]) for k in ("src_train", "src_val", "src_test", "tgt_test", "tgt_oracle_val")},
          "train_gpu_hours": hours, "history": history, "selected_steps": {k: v["step"] for k, v in picks.items()}, "result_rows": result_rows}
    for name, cols, rows in ((("results.csv", RESULT_COLS, result_rows), ("per-class.csv", CLASS_COLS, class_rows)) if a.write_data else ()):
        p = ROOT / "data" / name
        is_new = not p.exists()
        with open(p, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            if is_new:
                w.writeheader()
            w.writerows(rows)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{exp_id}] DONE: " + "; ".join(f"{r['selection']}: src {r['source_acc']:.4f} → tgt {r['target_top1']:.4f}" for r in result_rows))
    del model, d
    torch.cuda.empty_cache()
    return res


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="e1")
    p.add_argument("--backbone", choices=list(BACKBONE), default="r50")
    p.add_argument("--split", choices=["orig", "byfruit"], default="byfruit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--finetune", choices=["FT", "LP", "LP-FT"], default="FT")
    p.add_argument("--family", default="erm")
    p.add_argument("--method", default="ERM")
    p.add_argument("--setting", default="na")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=750)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-lp", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--exp-id", default="")
    p.add_argument("--bn-frozen", type=int, default=0, help="1 = BN uses fixed ImageNet statistics during training")
    p.add_argument("--augment", default="none", help="transforms from augment.py, joined with '+' (E5/E7); none = ERM")
    p.add_argument("--uda", choices=["none", "dann", "lmmd"], default="none",
                   help="E6: unsupervised domain adaptation using the 'adapt' part of Fruit-262 (unlabelled)")
    p.add_argument("--uda-w", type=float, default=1.0, help="UDA loss weight (DANN 1.0 following ganin2016domain; LMMD 0.5 following the DSAN code)")
    p.add_argument("--rrc-min", type=float, default=0.7, help="C5: minimum area of the source RandomResizedCrop")
    p.add_argument("--target-labels", type=int, default=0, help="C2: number of labelled target images per species from 'adapt' (-1 = all)")
    p.add_argument("--target-only", type=int, default=0, help="C2: 1 = train only on labelled target images")
    p.add_argument("--write-data", type=int, default=1, help="0 = dry run, do not write to data/")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(get_args())
