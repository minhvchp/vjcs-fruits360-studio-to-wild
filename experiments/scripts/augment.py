"""Remedy families that use NO target images (E5), implemented on the GPU, per image in the batch.

Transform names (joined with '+', e.g. 'placesgeom+wb' for E7):
  cj           ColorJitter: brightness/contrast/saturation ×U(0.6,1.4), hue rotation U(-0.1,0.1) turns (in YIQ space); p=0.8.
  wb           WB emulator [afifi2019what]: 1 of 10 WB/photo-finishing styles (mapping functions precomputed with KNN, e5_0_prepare.py)
               + brightness ×U(0.6,1.3) (same distribution as factor b of E2); p=0.8.
  augmix       AugMix [hendrycks2020augmix], original code: k=3 chains, depth 1–3, severity 3, Dirichlet(1)/Beta(1),
               all 13 ops (including colour ops: color/contrast/brightness/sharpness), JSD λ=12 over 3 views (clean + 2 AugMix);
               batch of 128 images × 3 views, gradient checkpointing to fit in 24 GB.
  places          replace the white background with a Places365 image (training pool, odd half); threshold mask as in E2 (eroded by 1 px, softened with σ=1);
               p(keep original image)=0.2 [mixing with the original image, nauen2025foraug].
  geom     layout: 1 fruit (50%) or 2–3 copies; fruit long side = U(0.3,0.9)×224, uniform position, random flip.
  placesgeom places + geom on the same image.
  ampmix       Fourier amplitude-spectrum mixing [xu2021fourier]: A' = (1-λ)A(x) + λA(n), λ~U(0,η=1), n = Places365 image
               ("external natural image" variant, keeps it pure DG); phase kept; p=0.5. FACT's co-teacher is not used.
  mixstyle     MixStyle [zhou2021domain] after stages 1–3 (res123), α=0.1, p=0.5, random permutation, gradient blocked through μ,σ;
               active only in train mode (off in the LP phase of LP-FT and during evaluation).
Order: (background/geometry compositing) → wb → RandomResizedCrop+flip (standard ERM) → cj → ampmix → augmix.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

S = 224
P_APPLY = 0.8
LAMBDA_JSD = 12.0


def _where_mask(mask: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pick x where mask=True, otherwise y (mask: B)."""
    return torch.where(mask.view(-1, 1, 1, 1), x, y)


def _gray(x: torch.Tensor) -> torch.Tensor:
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def _u(n, lo, hi, dev):
    return torch.empty(n, device=dev).uniform_(lo, hi)


def _affine(x: torch.Tensor, theta: torch.Tensor, pad="zeros") -> torch.Tensor:
    grid = F.affine_grid(theta, (x.shape[0], x.shape[1], S, S), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode=pad, align_corners=False)


# ---------------------------------------------------------------- colour
def color_jitter(x: torch.Tensor) -> torch.Tensor:
    b, dev = x.shape[0], x.device
    y = x * _u(b, 0.6, 1.4, dev).view(-1, 1, 1, 1)
    y = y.clamp(0, 1)
    m = _gray(y).mean((1, 2, 3), keepdim=True)
    y = ((y - m) * _u(b, 0.6, 1.4, dev).view(-1, 1, 1, 1) + m).clamp(0, 1)
    g = _gray(y)
    y = ((y - g) * _u(b, 0.6, 1.4, dev).view(-1, 1, 1, 1) + g).clamp(0, 1)
    angle = _u(b, -0.1, 0.1, dev) * 2 * math.pi
    T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
    R = torch.zeros(b, 3, 3, device=dev)
    R[:, 0, 0] = 1
    R[:, 1, 1], R[:, 1, 2], R[:, 2, 1], R[:, 2, 2] = angle.cos(), -angle.sin(), angle.sin(), angle.cos()
    M = torch.linalg.inv(T) @ R @ T
    y = torch.einsum("bij,bjhw->bihw", M, y).clamp(0, 1)
    return _where_mask(torch.rand(b, device=dev) < P_APPLY, y, x)


def apply_wb(x: torch.Tensor, ham: torch.Tensor) -> torch.Tensor:
    """x: B×3×H×W [0,1]; ham: B×9×3 (kernelP9 → RGB), like changeWB of the WB emulator + brightness."""
    r, g, b_ = x[:, 0], x[:, 1], x[:, 2]
    k = torch.stack([r, g, b_, r * r, g * g, b_ * b_, r * g, r * b_, g * b_], 1)
    y = torch.einsum("bkhw,bkc->bchw", k, ham.float()).clamp(0, 1)
    y = (y * _u(x.shape[0], 0.6, 1.3, x.device).view(-1, 1, 1, 1)).clamp(0, 1)
    return _where_mask(torch.rand(x.shape[0], device=x.device) < P_APPLY, y, x)


# ---------------------------------------------------------------- background + geometry
def _gauss(sigma: float, dev) -> torch.Tensor:
    r = int(3 * sigma + 0.5)
    t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def mask_224(m100: torch.Tensor) -> torch.Tensor:
    """m100: B×100×100 uint8 → B×1×224×224 float: upscale, binarise, erode by 1 px, soften with σ=1 (as in E2)."""
    m = F.interpolate(m100[:, None].float(), size=(S, S), mode="bilinear", align_corners=False)
    m = (m > 0.5).float()
    m = -F.max_pool2d(-m, 3, 1, 1)
    k = _gauss(1.0, m.device)
    m = F.conv2d(F.pad(m, (len(k) // 2,) * 4, mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(m, k.view(1, 1, -1, 1)).clamp(0, 1)


def crop_bg(P: torch.Tensor, n: int) -> torch.Tensor:
    """Random 224 crop from a 256 pool image + flip → n×3×224×224 [0,1]."""
    idx = torch.randint(len(P), (n,), device=P.device)
    bg = P[idx].permute(0, 3, 1, 2).float() / 255
    k = S / P.shape[1]
    flip = torch.where(torch.rand(n, device=P.device) < 0.5, -1.0, 1.0)
    th = torch.zeros(n, 2, 3, device=P.device)
    th[:, 0, 0], th[:, 1, 1] = k * flip, k
    th[:, 0, 2], th[:, 1, 2] = _u(n, -(1 - k), 1 - k, P.device), _u(n, -(1 - k), 1 - k, P.device)
    return _affine(bg, th)


def composite(x: torch.Tensor, m: torch.Tensor, P: torch.Tensor | None, geom: bool) -> torch.Tensor:
    """x: B×3×224×224, m: B×1×224×224 (fruit alpha). Returns the image with the fruit placed on the background (Places or white)."""
    b, dev = x.shape[0], x.device
    if geom:
        has = m[:, 0] > 0.5
        rows_any, cols_any = has.any(2), has.any(1)
        empty_mask = ~rows_any.any(1)
        ar = torch.arange(S, device=dev)
        y0 = torch.where(rows_any, ar, S).amin(1).float()
        y1 = torch.where(rows_any, ar + 1, 0).amax(1).float()
        x0 = torch.where(cols_any, ar, S).amin(1).float()
        x1 = torch.where(cols_any, ar + 1, 0).amax(1).float()
        y0, x0 = torch.where(empty_mask, 0.0, y0), torch.where(empty_mask, 0.0, x0)
        y1, x1 = torch.where(empty_mask, float(S), y1), torch.where(empty_mask, float(S), x1)
        bh, bw = y1 - y0, x1 - x0
        n_fruits = torch.where(torch.rand(b, device=dev) < 0.5, 1, torch.randint(2, 4, (b,), device=dev))
        fg = torch.zeros_like(x)
        al = torch.zeros_like(m)
        for j in range(3):
            k = _u(b, 0.3, 0.9, dev) * S / torch.maximum(bh, bw)
            wt, ht = bw * k, bh * k
            tx, ty = torch.rand(b, device=dev) * (S - wt), torch.rand(b, device=dev) * (S - ht)
            flip = torch.rand(b, device=dev) < 0.5
            ax, ay = torch.where(flip, -1 / k, 1 / k), 1 / k
            cx = torch.where(flip, x1 + tx / k, x0 - tx / k)
            cy = y0 - ty / k
            th = torch.zeros(b, 2, 3, device=dev)
            th[:, 0, 0], th[:, 0, 2] = ax, ax + 2 * cx / S - 1
            th[:, 1, 1], th[:, 1, 2] = ay, ay + 2 * cy / S - 1
            v = _affine(torch.cat([x, m], 1), th)
            a = v[:, 3:] * (j < n_fruits).float().view(-1, 1, 1, 1)
            fg = a * v[:, :3] + (1 - a) * fg
            al = a + (1 - a) * al
    else:
        fg, al = x, m
    bg = crop_bg(P, b) if P is not None else torch.ones_like(x)
    return (al * fg + (1 - al) * bg).clamp(0, 1)


# ---------------------------------------------------------------- Fourier
def ampmix(x: torch.Tensor, P: torch.Tensor, eta: float = 1.0) -> torch.Tensor:
    b = x.shape[0]
    n = crop_bg(P, b)
    fx, fn = torch.fft.fft2(x.float()), torch.fft.fft2(n)
    lam = _u(b, 0, eta, x.device).view(-1, 1, 1, 1)
    A = (1 - lam) * fx.abs() + lam * fn.abs()
    y = torch.fft.ifft2(torch.polar(A, fx.angle())).real.clamp(0, 1)
    return _where_mask(torch.rand(b, device=x.device) < 0.5, y, x)


# ---------------------------------------------------------------- AugMix (following the original google-research/augmix code)
def _lv(n, dev, sev=3.0):
    return _u(n, 0.1, sev, dev)


def _rand_sign(n, dev):
    return torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)


def _q8(x):
    return (x * 255).round().clamp(0, 255)


def am_autocontrast(x, lv):
    lo, hi = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)
    return torch.where(hi > lo, (x - lo) / (hi - lo).clamp_min(1e-6), x)


def am_equalize(x, lv):
    n = x.shape[0]
    v = _q8(x).long().view(n * 3, -1)
    h = torch.bincount((v + 256 * torch.arange(n * 3, device=x.device)[:, None]).flatten(), minlength=n * 3 * 256).view(n * 3, 256)
    last = torch.where(h > 0, torch.arange(256, device=x.device), -1).amax(1, keepdim=True)
    step = (h.sum(1, keepdim=True) - h.gather(1, last)) // 255
    lut = ((h.cumsum(1) - h + step // 2) // step.clamp_min(1)).clamp(max=255)
    lut = torch.where(step > 0, lut, torch.arange(256, device=x.device).expand_as(lut))
    return (lut.gather(1, v).float() / 255).view_as(x)


def am_posterize(x, lv):
    bits = 4 - (lv * 4 / 10).long()
    sh = (8 - bits).view(-1, 1, 1, 1)
    v = _q8(x).long()
    return ((v >> sh) << sh).float() / 255


def am_solarize(x, lv):
    thr = (256 - (lv * 256 / 10).long()).view(-1, 1, 1, 1).float()
    v = _q8(x)
    return torch.where(v < thr, v, 255 - v) / 255


def _affine_op(x, a, b_, c, d, e, f):
    th = torch.stack([torch.stack([a, b_, c], 1), torch.stack([d, e, f], 1)], 1)
    return _affine(x, th)


def am_rotate(x, lv):
    n, dev = x.shape[0], x.device
    g = (lv * 30 / 10).long().float() * _rand_sign(n, dev) * math.pi / 180
    z = torch.zeros(n, device=dev)
    return _affine_op(x, g.cos(), -g.sin(), z, g.sin(), g.cos(), z)


def am_shear_x(x, lv):
    n, dev = x.shape[0], x.device
    l = lv * 0.3 / 10 * _rand_sign(n, dev)
    op_id, z = torch.ones(n, device=dev), torch.zeros(n, device=dev)
    return _affine_op(x, op_id, l, l, z, op_id, z)


def am_shear_y(x, lv):
    n, dev = x.shape[0], x.device
    l = lv * 0.3 / 10 * _rand_sign(n, dev)
    op_id, z = torch.ones(n, device=dev), torch.zeros(n, device=dev)
    return _affine_op(x, op_id, z, z, l, op_id, l)


def am_translate_x(x, lv):
    n, dev = x.shape[0], x.device
    t = (lv * (S / 3) / 10).long().float() * _rand_sign(n, dev) * 2 / S
    op_id, z = torch.ones(n, device=dev), torch.zeros(n, device=dev)
    return _affine_op(x, op_id, z, t, z, op_id, z)


def am_translate_y(x, lv):
    n, dev = x.shape[0], x.device
    t = (lv * (S / 3) / 10).long().float() * _rand_sign(n, dev) * 2 / S
    op_id, z = torch.ones(n, device=dev), torch.zeros(n, device=dev)
    return _affine_op(x, op_id, z, z, z, op_id, t)


def _factor(lv):
    return (lv * 1.8 / 10 + 0.1).view(-1, 1, 1, 1)


def am_color(x, lv):
    g = _gray(x)
    return (g + _factor(lv) * (x - g)).clamp(0, 1)


def am_contrast(x, lv):
    m = _gray(x).mean((1, 2, 3), keepdim=True)
    return (m + _factor(lv) * (x - m)).clamp(0, 1)


def am_brightness(x, lv):
    return (x * _factor(lv)).clamp(0, 1)


def am_sharpness(x, lv):
    k = torch.tensor([[1, 1, 1], [1, 5, 1], [1, 1, 1]], device=x.device, dtype=x.dtype) / 13
    blur = F.conv2d(x, k.expand(3, 1, 3, 3), groups=3)
    blur = F.pad(blur, (1, 1, 1, 1))
    border = torch.ones_like(x[:1, :1])
    border[..., 1:-1, 1:-1] = 0
    blur = torch.where(border > 0, x, blur)
    return (blur + _factor(lv) * (x - blur)).clamp(0, 1)


AUGMIX_OPS = [am_autocontrast, am_equalize, am_posterize, am_rotate, am_solarize, am_shear_x, am_shear_y,
               am_translate_x, am_translate_y, am_color, am_contrast, am_brightness, am_sharpness]


def augmix(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    b, dev = x.shape[0], x.device
    w = torch.distributions.Dirichlet(torch.ones(k, device=dev)).sample((b,))
    m = torch.distributions.Beta(torch.tensor(1.0, device=dev), torch.tensor(1.0, device=dev)).sample((b,))
    mixed = torch.zeros_like(x)
    for i in range(k):
        y = x.clone()
        depth = torch.randint(1, 4, (b,), device=dev)
        for step in range(3):
            op = torch.randint(len(AUGMIX_OPS), (b,), device=dev)
            for op_id, f in enumerate(AUGMIX_OPS):
                sel = ((op == op_id) & (step < depth)).nonzero().flatten()
                if len(sel):
                    y[sel] = f(y[sel], _lv(len(sel), dev)).clamp(0, 1)
        mixed += w[:, i].view(-1, 1, 1, 1) * y
    return m.view(-1, 1, 1, 1) * x + (1 - m.view(-1, 1, 1, 1)) * mixed


def jsd_loss(lg: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    l0, l1, l2 = lg.float().chunk(3)
    p0, p1, p2 = l0.softmax(1), l1.softmax(1), l2.softmax(1)
    M = ((p0 + p1 + p2) / 3).clamp(1e-7, 1).log()
    jsd = (F.kl_div(M, p0, reduction="batchmean") + F.kl_div(M, p1, reduction="batchmean")
           + F.kl_div(M, p2, reduction="batchmean")) / 3
    return F.cross_entropy(l0, y) + LAMBDA_JSD * jsd


# ---------------------------------------------------------------- MixStyle
def _mixstyle_hook(mod, inp, out, p=0.5, alpha=0.1):
    if not mod.training or torch.rand(()) > p:
        return out
    x = out.float()
    b = x.shape[0]
    mu = x.mean((2, 3), keepdim=True)
    sig = (x.var((2, 3), keepdim=True) + 1e-6).sqrt()
    mu, sig = mu.detach(), sig.detach()
    xn = (x - mu) / sig
    lam = torch.distributions.Beta(alpha, alpha).sample((b, 1, 1, 1)).to(x.device)
    perm = torch.randperm(b, device=x.device)
    mu2 = lam * mu + (1 - lam) * mu[perm]
    sig2 = lam * sig + (1 - lam) * sig[perm]
    return (xn * sig2 + mu2).to(out.dtype)


def attach_mixstyle(model, backbone: str) -> list:
    if backbone == "r50":
        mods = [model.layer1, model.layer2, model.layer3]
    elif backbone == "cnxt":
        mods = [model.stages[0], model.stages[1], model.stages[2]]
    else:
        raise ValueError("MixStyle is only implemented for CNNs (r50, cnxt)")
    return [m.register_forward_hook(_mixstyle_hook) for m in mods]


# ---------------------------------------------------------------- composer
class Augmenter:
    VALID = {"cj", "wb", "augmix", "places", "geom", "placesgeom", "ampmix", "mixstyle"}

    def __init__(self, name: str, d: dict, model, backbone: str, cache, rrc_f, g):
        self.ops = set(name.split("+"))
        invalid = self.ops - self.VALID
        if invalid:
            raise ValueError(f"Invalid augmentation: {invalid}")
        self.rrc_f, self.g = rrc_f, g
        self.gix = d["src_train_ix"]
        self.needs_mask = bool(self.ops & {"places", "geom", "placesgeom"})
        if self.needs_mask:
            M = np.load(cache / "f360_mask_100.npy", mmap_mode="r")
            self.mask = torch.from_numpy(np.ascontiguousarray(M[self.gix.numpy()]))
        if "wb" in self.ops:
            W = np.load(cache / "f360_wb_map.npy", mmap_mode="r")
            self.wb = torch.from_numpy(np.ascontiguousarray(W[self.gix.numpy()]))
        self.P = None
        if self.ops & {"places", "placesgeom", "ampmix"}:
            self.P = torch.from_numpy(np.load(cache / "places_train_256.npy")).cuda()
        self.n_views = 3 if "augmix" in self.ops else 1
        if self.n_views == 3:  # 3×128 images/step exceed 24 GB with ConvNeXt → checkpointing (~30% extra compute, counted in GPU-hours)
            model.set_grad_checkpointing(True)
        self.hooks = attach_mixstyle(model, backbone) if "mixstyle" in self.ops else []

    def __call__(self, x8: torch.Tensor, ix: torch.Tensor) -> list[torch.Tensor]:
        """x8: B×100×100×3 uint8 (GPU); ix: indices into the training set (CPU). Returns a list of views B×3×224×224 [0,1]."""
        x = x8.permute(0, 3, 1, 2).float() / 255
        if self.needs_mask:
            x = F.interpolate(x, size=(S, S), mode="bilinear", align_corners=False)
            m = mask_224(self.mask[ix].cuda(non_blocking=True))
            has_bg = bool(self.ops & {"places", "placesgeom"})
            hh = bool(self.ops & {"geom", "placesgeom"})
            y = composite(x, m, self.P if has_bg else None, hh)
            x = _where_mask(torch.rand(x.shape[0], device=x.device) < 0.8, y, x)  # p(keep original image) = 0.2
        if "wb" in self.ops:
            k = torch.randint(10, (x.shape[0],))
            x = apply_wb(x, self.wb[ix, k].cuda(non_blocking=True))
        x = self.rrc_f(x, self.g)
        if "cj" in self.ops:
            x = color_jitter(x)
        if "ampmix" in self.ops:
            x = ampmix(x, self.P)
        if self.n_views == 3:
            return [x, augmix(x), augmix(x)]
        return [x]

    def loss(self, lg: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return jsd_loss(lg, y) if self.n_views == 3 else F.cross_entropy(lg, y)
