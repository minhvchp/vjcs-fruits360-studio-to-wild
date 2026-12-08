"""C6: SAR (stable TTA) and SHOT (source-free UDA). Uses UNLABELLED Fruit-262 images → reported separately, like E6.

Base checkpoints: as in E6 (ERM from E1, BG-Places+geom from E5; by-fruit split; seeds 0–2; selected by source val).
SAR [niu2023towards]: on 24 checkpoints (FT + LP-FT), online (transductive) and inductive, in exactly the same framework as Tent in E6:
  update the affine parameters of the normalisation layers (R50 BN uses batch statistics as in Tent; ConvNeXt LN), EXCLUDING the last block as in the paper
  (R50: layer4, analogous to the paper's R50-GN; ConvNeXt: last stage + head LN, analogous to ViT blocks 9–11 + norm);
  SGD momentum 0.9, batch 64, lr 0.00025 (the paper's ResNet value, also the Tent lr in E6 → comparison at the same lr);
  entropy filter E0 = 0.4·ln C (C = 54); SAM ρ = 0.05; model recovery when the EMA(0.9) of the loss < 0.2 (as in the official code).
  The paper does not run SAR on ConvNeXt-T or R50-BN → this is our extension (stated in the paper).
SHOT [liang2020we]: inductive (adapt on 'adapt', evaluate on 'test'), on 12 LP-FT checkpoints:
  freeze the final linear layer, train the rest; IM loss (entropy − batch diversity) + β = 0.3 × CE with
  cosine-centroid pseudo-labels (2 rounds as in the code: soft then hard, append a column of 1s then L2-normalise), pseudo-labels updated every epoch in eval mode;
  SGD momentum 0.9 Nesterov, wd 1e-3, batch 64, 15 epochs, backbone lr 1e-3 (= 0.1 × 1e-2 as in the code), schedule (1+10p)^-0.75;
  augmentation RandomResizedCrop + flip as in source training. Our source models have NO bottleneck/weight-norm/
  label smoothing as in the original SHOT (difference stated in the paper).
"""
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import e6_tta as T  # noqa: E402
from train import EXP_DIR, normalize_img, predict, rrc_gpu  # noqa: E402

OUT_DIR = EXP_DIR / "outputs" / "c6"
T.TTA_NAMES.update({"sar": "SAR", "shot": "SHOT"})


# ---------------------------------------------------------------- SAR
def configure_sar(model, bb: str):
    model.eval()
    model.requires_grad_(False)
    skip_prefixes = ("layer4",) if bb == "r50" else ("stages.3", "head.norm")
    ps = []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.train()
            m.track_running_stats = False
            m.running_mean, m.running_var = None, None
        if isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.LayerNorm)) and not name.startswith(skip_prefixes):
            for p in (m.weight, m.bias):
                if p is not None:
                    p.requires_grad_(True)
                    ps.append(p)
    return ps


class SAR:
    def __init__(self, model, bb, n_cls, lr=0.00025, rho=0.05):
        self.model, self.rho = model, rho
        self.ps = configure_sar(model, bb)
        self.opt = torch.optim.SGD(self.ps, lr=lr, momentum=0.9)
        self.e0 = 0.4 * math.log(n_cls)
        self.ema = None
        self.model_state = {k: v.clone() for k, v in model.state_dict().items()}
        self.opt_state = {k: v for k, v in self.opt.state_dict().items()}
        self.n_reset = 0

    def step(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = self.model(x)
        e = T.entropy(lg)
        m1 = e < self.e0
        if m1.any():
            self.opt.zero_grad(set_to_none=True)
            e[m1].mean().backward()
            # SAM: step to the worst point within radius ρ, recompute the gradient there, step back, then update
            gn = torch.norm(torch.stack([p.grad.norm(2) for p in self.ps if p.grad is not None]), 2)
            ew = []
            with torch.no_grad():
                for p in self.ps:
                    d = p.grad * (self.rho / (gn + 1e-12)) if p.grad is not None else torch.zeros_like(p)
                    p.add_(d)
                    ew.append(d)
            self.opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e2 = T.entropy(self.model(x))[m1]
            m2 = e2 < self.e0
            loss2 = e2[m2].mean() if m2.any() else None
            if loss2 is not None:
                loss2.backward()
            with torch.no_grad():
                for p, d in zip(self.ps, ew):
                    p.sub_(d)
            if loss2 is not None:
                self.opt.step()
                v = loss2.item()
                self.ema = v if self.ema is None else 0.9 * self.ema + 0.1 * v
                if self.ema < 0.2:  # model recovery
                    self.model.load_state_dict(self.model_state)
                    self.opt.load_state_dict(self.opt_state)
                    self.ema = None
                    self.n_reset += 1
        return lg.detach().float()


# ---------------------------------------------------------------- SHOT
@torch.no_grad()
def shot_pseudo_labels(model, x8):
    model.eval()
    fs, ps = [], []
    for ix in T.stream(len(x8)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model.forward_head(model.forward_features(T.batch(x8, ix)), pre_logits=True).float()
            ps.append(model.get_classifier()(f.to(torch.bfloat16)).float().softmax(1))
        fs.append(f)
    order = torch.cat(T.stream(len(x8)))
    f, p = torch.cat(fs), torch.cat(ps)
    f = F.normalize(torch.cat([f, torch.ones(len(f), 1, device=f.device)], 1), dim=1)
    aff = p
    for _ in range(2):  # round 1: soft weights; round 2: hard labels (as in the official code)
        c = aff.T @ f / (1e-8 + aff.sum(0)[:, None])
        has = aff.sum(0) > 0
        d = 1 - f @ F.normalize(c, dim=1).T
        d[:, ~has] = 1e9
        plabels = d.argmin(1)
        aff = F.one_hot(plabels, p.shape[1]).float()
    out = torch.empty(len(x8), dtype=torch.long)
    out[order] = plabels.cpu()
    return out


def shot(model, bb, x_adapt, epoch=15, lr=1e-3, beta=0.3, bs=64):
    fc = model.get_classifier()
    model.requires_grad_(True)
    fc.requires_grad_(False)
    ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(ps, lr=lr, momentum=0.9, nesterov=True, weight_decay=1e-3)
    per_epoch = len(x_adapt) // bs
    total = epoch * per_epoch
    g = torch.Generator().manual_seed(0)
    for it in range(total):
        if it % per_epoch == 0:
            plabels = shot_pseudo_labels(model, x_adapt)
            model.train()
            perm = torch.randperm(len(x_adapt), generator=g)
        for gr in opt.param_groups:
            gr["lr"] = lr * (1 + 10 * it / total) ** -0.75
        ix = perm[(it % per_epoch) * bs:(it % per_epoch + 1) * bs]
        x = normalize_img(rrc_gpu(x_adapt[ix].cuda(non_blocking=True), g))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x)
        p = lg.float().softmax(1)
        loss = beta * F.cross_entropy(lg.float(), plabels[ix].cuda())
        pm = p.mean(0)
        loss = loss + T.entropy(lg).mean() + (pm * torch.log(pm + 1e-5)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()


def run_one_tta_c6(run_dir, tta, setting, d):
    if tta not in ("sar", "shot"):
        return T.run_one_tta(run_dir, tta, setting, d)
    n_cls = len(d["classes"])
    model, cfg = T.build_model(run_dir, n_cls)
    bb = cfg["config"]["backbone"]
    x_adapt, xt = d["adapt"][0], d["test"][0]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if tta == "shot":
        assert setting == "inductive"
        shot(model, bb, x_adapt)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        lg, ms = predict(model, xt)
        return lg, (t1 - t0) / 3600, ms
    sar = SAR(model, bb, n_cls)
    if setting == "inductive":
        for ix in T.stream(len(x_adapt)):
            sar.step(T.batch(x_adapt, ix))
        print("  SAR inductive: number of resets", sar.n_reset, flush=True)
        model.requires_grad_(False)
        if bb == "r50":  # as for inductive Tent in E6: recompute the BN statistics on 'adapt' with the final parameters
            for m in T.bn_modules(model):
                m.track_running_stats = True
                m.running_mean = torch.zeros(m.num_features, device="cuda")
                m.running_var = torch.ones(m.num_features, device="cuda")
            T.recompute_bn(model, x_adapt)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        lg, ms = predict(model, xt)
        return lg, (t1 - t0) / 3600, ms
    lg = torch.empty(len(xt), n_cls)
    for ix in T.stream(len(xt)):
        lg[ix] = sar.step(T.batch(xt, ix)).cpu()
    print("  SAR online: number of resets", sar.n_reset, flush=True)
    torch.cuda.synchronize()
    tg = time.perf_counter() - t0
    return lg, tg / 3600, tg * 1000 / len(xt)


T.RUN_ONE_TTA[0] = run_one_tta_c6

if __name__ == "__main__":
    T.main(pattern=r"^(E1-ERM|E5-placesgeom)-(cnxt|r50)-(FT|LP-FT)-byfruit-s[0-2]$", exps=("e1", "e5"), ttas=("sar",),
           prefix="C6", out_root=OUT_DIR)
    T.main(pattern=r"^(E1-ERM|E5-placesgeom)-(cnxt|r50)-LP-FT-byfruit-s[0-2]$", exps=("e1", "e5"), ttas=("shot",),
           prefix="C6", out_root=OUT_DIR, settings=("inductive",))
    print("C6 COMPLETE")
