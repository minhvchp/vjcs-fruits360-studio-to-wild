"""E6a: test-time adaptation (TTA) on the existing 'source-val' checkpoints (run from 2026-12-04).

Base checkpoints: ERM (E1) and BG-Places+geom (E5) × {ConvNeXt-T, ResNet-50} × {FT, LP-FT} × 3 seeds, by-fruit split (24 checkpoints).
Uses UNLABELLED Fruit-262 images (unlike E5) → reported separately.
Two settings:
  inductive   : adapt on the 'adapt' part (21,661 images, unlabelled), then FREEZE the model and evaluate on 'test'.
  transductive: online adaptation on the 'test' stream itself (the prediction for each batch is recorded before the update, as in the original Tent).
The image stream is shuffled with fixed seed 0 (Fruit-262 is sorted by class; a class-ordered stream would break Tent/T3A); batch 64.
Methods:
  BN-adapt [schneider2020improving / nado2020evaluating, named as in wang2021tent]: ResNet-50 only (ConvNeXt uses LayerNorm).
           inductive = recompute the BN statistics on 'adapt' (cumulative average); transductive = statistics of each test batch.
  Tent [wang2021tent]: entropy minimisation, only the affine parameters of the normalisation layers are updated; SGD momentum 0.9, lr 0.00025, batch 64
           (the paper's ImageNet/ResNet-50 setting); 1 epoch. ResNet-50: BN uses batch statistics. ConvNeXt: update the LayerNorm
           affine parameters ("Tent-LN" variant; the original paper did not try LN, stated explicitly in our paper). Inductive ResNet-50: after the Tent epoch,
           recompute the BN statistics on 'adapt' with the final parameters, then evaluate in eval mode.
  T3A [iwasawa2021test]: replace the linear layer with class prototypes built from pseudo-labelled target features,
           initialised with the head weights, keeping the M=100 lowest-entropy samples per class (M not tuned).
Outputs: outputs/e6/<exp_id>/{result.json, probs_source-val.npz}; rows appended to data/results.csv and per-class.csv
        (family 'tta', method '<base method>+<TTA>', setting inductive|transductive, selection = source-val of the base checkpoint).
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from train import (BACKBONE, CACHE, RESULT_COLS, CLASS_COLS, ROOT, E0, EXP_DIR, SPLIT_NAMES, normalize_img, compute_metrics,  # noqa: E402
                        predict, to_224)

BS = 64
OUT_DIR = EXP_DIR / "outputs" / "e6"


def load_target() -> dict:
    classes = json.loads((CACHE / "classes.json").read_text(encoding="utf-8"))
    code = {l: i for i, l in enumerate(classes)}
    f262 = list(csv.DictReader(open(E0 / "split_f262.csv", encoding="utf-8")))
    a262 = np.load(CACHE / "f262_224.npy", mmap_mode="r")
    d = {"classes": classes}
    for part in ("test", "adapt"):
        ix = np.array([i for i, r in enumerate(f262) if r["part"] == part])
        d[part] = (torch.from_numpy(np.ascontiguousarray(a262[ix])), torch.tensor([code[f262[i]["species"]] for i in ix]))
        d[part + "_path"] = [f262[i]["path"] for i in ix]
    return d


def stream(n: int) -> list[torch.Tensor]:
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    return list(perm.split(BS))


def batch(x8: torch.Tensor, ix: torch.Tensor) -> torch.Tensor:
    return normalize_img(to_224(x8[ix].cuda(non_blocking=True)))


def bn_modules(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]


@torch.no_grad()
def recompute_bn(model, x8: torch.Tensor) -> None:
    """BN statistics = cumulative average over the whole x8 (parameters unchanged)."""
    model.eval()
    for m in bn_modules(model):
        m.reset_running_stats()
        m.momentum = None
        m.train()
    for ix in stream(len(x8)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(batch(x8, ix))
    model.eval()


def entropy(lg: torch.Tensor) -> torch.Tensor:
    p = lg.float().log_softmax(1)
    return -(p.exp() * p).sum(1)


def configure_tent(model, backbone: str):
    model.eval()
    model.requires_grad_(False)
    ps = []
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.train()
            m.track_running_stats = False
            m.running_mean, m.running_var = None, None
        if isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.LayerNorm)):
            for p in (m.weight, m.bias):
                if p is not None:
                    p.requires_grad_(True)
                    ps.append(p)
    return torch.optim.SGD(ps, lr=0.00025, momentum=0.9)


def tent_step(model, opt, x: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(x)
    loss = entropy(lg).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return lg.detach().float()


class T3A:
    def __init__(self, fc: torch.nn.Linear, M: int = 100):
        self.fc, self.M = fc, M
        w = fc.weight.data.float()
        p = fc(w.to(fc.weight.dtype)).float()
        self.s = w
        self.l = F.one_hot(p.argmax(1), w.shape[0]).float()
        self.e = entropy(p)

    def add(self, z: torch.Tensor) -> None:
        p = self.fc(z.to(self.fc.weight.dtype)).float()
        self.s = torch.cat([self.s, z])
        self.l = torch.cat([self.l, F.one_hot(p.argmax(1), p.shape[1]).float()])
        self.e = torch.cat([self.e, entropy(p)])
        keep = []
        y = self.l.argmax(1)
        for c in range(self.l.shape[1]):
            ic = (y == c).nonzero().flatten()
            keep.append(ic[self.e[ic].argsort()[:self.M]])
        keep = torch.cat(keep)
        self.s, self.l, self.e = self.s[keep], self.l[keep], self.e[keep]

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.s, dim=1).T @ self.l
        return z @ F.normalize(w, dim=0)


@torch.no_grad()
def extract_features(model, x: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model.forward_head(model.forward_features(x), pre_logits=True).float()


def build_model(run_dir: Path, n_cls: int):
    cfg = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    net = timm.create_model(BACKBONE[cfg["config"]["backbone"]], pretrained=False, num_classes=n_cls).cuda()
    net.load_state_dict(torch.load(run_dir / "model_source-val.pt", map_location="cuda"))
    return net.to(memory_format=torch.channels_last).eval(), cfg


def run_one_tta(run_dir: Path, tta: str, setting: str, d: dict) -> tuple[torch.Tensor, float, float]:
    """Returns (test logits in the original order, GPU adaptation hours, ms/image on test)."""
    n_cls = len(d["classes"])
    model, cfg = build_model(run_dir, n_cls)
    bb = cfg["config"]["backbone"]
    x_adapt, xt = d["adapt"][0], d["test"][0]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lg_test = torch.empty(len(xt), n_cls)
    if tta == "bnadapt":
        if setting == "inductive":
            recompute_bn(model, x_adapt)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            lg_test, ms = predict(model, xt)
            return lg_test, (t1 - t0) / 3600, ms
        model.eval()
        for m in bn_modules(model):
            m.train()
        with torch.no_grad():
            for ix in stream(len(xt)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg_test[ix] = model(batch(xt, ix)).float().cpu()
    elif tta == "tent":
        opt = configure_tent(model, bb)
        if setting == "inductive":
            for ix in stream(len(x_adapt)):
                tent_step(model, opt, batch(x_adapt, ix))
            model.requires_grad_(False)
            if bb == "r50":
                for m in bn_modules(model):
                    m.track_running_stats = True
                    m.running_mean = torch.zeros(m.num_features, device="cuda")
                    m.running_var = torch.ones(m.num_features, device="cuda")
                recompute_bn(model, x_adapt)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            lg_test, ms = predict(model, xt)
            return lg_test, (t1 - t0) / 3600, ms
        for ix in stream(len(xt)):
            lg_test[ix] = tent_step(model, opt, batch(xt, ix)).cpu()
    elif tta == "t3a":
        t3a = T3A(model.get_classifier())
        if setting == "inductive":
            for ix in stream(len(x_adapt)):
                t3a.add(extract_features(model, batch(x_adapt, ix)))
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for ix in stream(len(xt)):
                lg_test[ix] = t3a.predict(extract_features(model, batch(xt, ix))).cpu()
            torch.cuda.synchronize()
            return lg_test, (t1 - t0) / 3600, (time.perf_counter() - t1) * 1000 / len(xt)
        for ix in stream(len(xt)):
            z = extract_features(model, batch(xt, ix))
            t3a.add(z)
            lg_test[ix] = t3a.predict(z).cpu()
    torch.cuda.synchronize()
    tg = time.perf_counter() - t0
    return lg_test, tg / 3600, tg * 1000 / len(xt)  # transductive: adaptation + prediction on the test set itself


TTA_NAMES = {"bnadapt": "BN-adapt", "tent": "Tent", "t3a": "T3A"}
RUN_ONE_TTA = [run_one_tta]  # C6 replaces this with an extended function (SAR/SHOT) without changing the E6 logic


def main(pattern: str = r"^(E1-ERM|E5-placesgeom)-(cnxt|r50)-(FT|LP-FT)-byfruit-s\d$", exps: tuple = ("e1", "e5"),
         ttas: tuple | None = None, prefix: str = "E6", out_root: Path = OUT_DIR,
         settings: tuple = ("inductive", "transductive")) -> None:
    """ttas=None → BN-adapt (R50 only) + Tent + T3A as in E6. E7 reuses it with ttas=("t3a",) on the UDA checkpoints."""
    d = load_target()
    n_cls = len(d["classes"])
    y = d["test"][1]
    pattern = re.compile(pattern)
    base = sorted(p.parent for exp in exps for p in (EXP_DIR / "outputs" / exp).glob("*/model_source-val.pt")
                 if pattern.match(p.parent.name))
    print(f"{len(base)} base checkpoints")
    for rd in base:
        base_res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
        cfg = base_res["config"]
        base_rows = next(r for r in base_res["result_rows"] if r["selection"] == "source-val")
        tta_list = ttas or ((["bnadapt"] if cfg["backbone"] == "r50" else []) + ["tent", "t3a"])
        for tta in tta_list:
            for st in settings:
                exp_id = f"{prefix}-{tta}-{st[:3]}-{rd.name}"
                out = out_root / exp_id
                if (out / "result.json").exists():
                    continue
                out.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(0)
                lg, hours, ms = RUN_ONE_TTA[0](rd, tta, st, d)
                m = compute_metrics(lg, y, n_cls)
                rows = {"exp_id": exp_id, "family": "tta", "method": f"{base_rows['method']}+{TTA_NAMES[tta]}",
                        "backbone": BACKBONE[cfg["backbone"]], "finetune": cfg["finetune"], "split": SPLIT_NAMES[cfg["split"]],
                        "seed": cfg["seed"], "selection": "source-val", "setting": st, "source_acc": base_rows["source_acc"],
                        "target_top1": round(m["top1"], 5), "target_macro_acc": round(m["macro_acc"], 5),
                        "target_worst_class_acc": round(m["worst_class_acc"], 5), "target_worst5_acc": round(m["worst5_acc"], 5),
                        "target_n_collapsed": m["n_collapsed"], "target_ece": round(m["ece"], 5),
                        "train_gpu_hours": round(hours, 4), "infer_ms_per_img": round(ms, 4)}
                class_rows = [{"exp_id": exp_id, "selection": "source-val", "species": l, "n_target": m["n_per_class"][c],
                             "target_acc": round(m["per_class"][c], 5)} for c, l in enumerate(d["classes"])]
                np.savez_compressed(out / "probs_source-val.npz", probs=lg.softmax(1).half().numpy(), y=y.numpy(), step=-1,
                                    path=np.array(d["test_path"]))
                for name, cols, ds in (("results.csv", RESULT_COLS, [rows]), ("per-class.csv", CLASS_COLS, class_rows)):
                    with open(ROOT / "data" / name, "a", newline="", encoding="utf-8") as fh:
                        csv.DictWriter(fh, fieldnames=cols).writerows(ds)
                (out / "result.json").write_text(json.dumps({"exp_id": exp_id, "base": rd.name, "tta": tta, "setting": st,
                                                             "result_rows": [rows]}, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
                print(f"[{exp_id}] base {base_rows['target_top1']:.4f} → {m['top1']:.4f} ({hours * 3600:.0f} s)", flush=True)
                torch.cuda.empty_cache()
    print(f"{prefix}-TTA COMPLETE")


if __name__ == "__main__":
    main()
