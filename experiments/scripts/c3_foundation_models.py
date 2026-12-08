"""C3: foundation-model reference point. SEPARATE table, with a warning about pre-training data overlap
(CLIP: 400M image-text pairs from the web; DINOv2: LVD-142M retrieved from the web based on evaluation sets); Fruit-262 consists of web images.

Models (frozen, no fine-tuning):
  CLIP ViT-B/16 (OpenAI, open_clip 'ViT-B-16'/'openai') [radford2021learning]
  DINOv2 ViT-B/14 (timm 'vit_base_patch14_dinov2.lvd142m', run at 224×224) [oquab2024dinov2]
Images: as in the main protocol (Fruits-360 100→224 bilinear; Fruit-262 224), normalised per model.
Features: CLIP = projected image embedding, L2-normalised; DINOv2 = [CLS ; mean of patch tokens], standardised with the
  mean/std of Fruits-360 train.
(a) Zero-shot CLIP: names of the 54 species (only the spelling of the original labels is fixed, e.g. 'prikly pear'→'prickly pear'), 2 prompts fixed
    in advance, NOT chosen on the target: P1 = "a photo of a {}." ; P2 = "a photo of {}, a type of fruit.".
(b) Linear probe on Fruits-360 train (by-fruit split): multinomial logistic regression, balanced class weights, full-batch L-BFGS
    on the GPU; λ (L2) chosen on Fruits-360 val (target NOT used).
(c) Target-label reference point: linear probe on the LABELLED 'adapt' part of Fruit-262; λ chosen on oracle_val. Reported separately.
Outputs: outputs/c3/<exp_id>/{result.json, probs_source-val.npz}; new rows in data/results.csv and per-class.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from train import RESULT_COLS, CLASS_COLS, ROOT, EXP_DIR, compute_metrics, load_data  # noqa: E402

OUT_DIR = EXP_DIR / "outputs" / "c3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NAME_FIX = {"black berry": "blackberry", "black mullberry": "black mulberry", "prikly pear": "prickly pear",
           "mandarine": "mandarin", "redcurrant": "red currant", "salak": "salak (snake fruit)"}
PROMPT = {"P1": "a photo of a {}.", "P2": "a photo of {}, a type of fruit."}
torch.backends.cuda.matmul.allow_tf32 = True


def build_model(name):
    if name == "clip-b16":
        import open_clip
        m, _, _ = open_clip.create_model_and_transforms("ViT-B-16-quickgelu", pretrained="openai")  # the OpenAI weights use QuickGELU
        tok = open_clip.get_tokenizer("ViT-B-16-quickgelu")
        mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

        def f(x):
            return F.normalize(m.encode_image(x).float(), dim=-1)
        return m, f, mean, std, tok
    import timm
    m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def f(x):
        t = m.forward_features(x).float()
        return torch.cat([t[:, 0], t[:, m.num_prefix_tokens:].mean(1)], 1)
    return m, f, mean, std, None


@torch.no_grad()
def extract_features(f, x8, mean, std, bs=256):
    mu = torch.tensor(mean).view(1, 3, 1, 1).cuda()
    sd = torch.tensor(std).view(1, 3, 1, 1).cuda()
    out = []
    for i in range(0, len(x8), bs):
        x = x8[i:i + bs].cuda().permute(0, 3, 1, 2).float() / 255
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(f((x - mu) / sd).float().cpu())
    return torch.cat(out)


def fit_logreg(xtr, ytr, n_cls, lam):
    """Multinomial logistic regression, balanced class weights, L2 = lam·||W||², full-batch L-BFGS on the GPU."""
    x, y = xtr.cuda(), ytr.cuda()
    class_w = (len(y) / (n_cls * torch.bincount(y, minlength=n_cls).float().clamp_min(1))).cuda()
    W = torch.zeros(x.shape[1], n_cls, device="cuda", requires_grad=True)
    b = torch.zeros(n_cls, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=1000, history_size=20, tolerance_grad=1e-6,
                            tolerance_change=1e-9, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ W + b, y, weight=class_w) + lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().cpu(), b.detach().cpu()


def write_row(exp_id, method, backbone, finetune, setting, src_acc, lg, y, classes, paths, hours):
    t = compute_metrics(lg, y, len(classes))
    out = OUT_DIR / exp_id
    out.mkdir(exist_ok=True)
    rows = {"exp_id": exp_id, "family": "foundation", "method": method, "backbone": backbone, "finetune": finetune,
            "split": "by-fruit", "seed": 0, "selection": "source-val", "setting": setting,
            "source_acc": round(src_acc, 5), "target_top1": round(t["top1"], 5), "target_macro_acc": round(t["macro_acc"], 5),
            "target_worst_class_acc": round(t["worst_class_acc"], 5), "target_worst5_acc": round(t["worst5_acc"], 5),
            "target_n_collapsed": t["n_collapsed"], "target_ece": round(t["ece"], 5), "train_gpu_hours": round(hours, 4),
            "infer_ms_per_img": ""}
    np.savez_compressed(out / "probs_source-val.npz", probs=lg.softmax(1).half().numpy(), y=y.numpy(), step=-1,
                        path=np.array(paths))
    (out / "result.json").write_text(json.dumps({"exp_id": exp_id, "result_rows": [rows]}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    for name, cols, ds in (("results.csv", RESULT_COLS, [rows]), ("per-class.csv", CLASS_COLS, [
            {"exp_id": exp_id, "selection": "source-val", "species": l, "n_target": t["n_per_class"][c],
             "target_acc": round(t["per_class"][c], 5)} for c, l in enumerate(classes)])):
        with open(ROOT / "data" / name, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=cols).writerows(ds)
    print(f"{exp_id}: source {src_acc:.4f} → Fruit-262 {t['top1']:.4f} (macro {t['macro_acc']:.4f})", flush=True)


def main():
    d = load_data("byfruit", adapt=True)
    classes = d["classes"]
    n_cls = len(classes)
    parts = ["src_train", "src_val", "src_test", "tgt_test", "tgt_adapt", "tgt_oracle_val"]
    for name in ("clip-b16", "dinov2-b14"):
        import time
        t0 = time.perf_counter()
        m, f, mean, std, tok = build_model(name)
        m = m.cuda().eval()
        fname = OUT_DIR / f"features_{name}.pt"
        if fname.exists():
            Z = torch.load(fname)
        else:
            Z = {k: extract_features(f, d[k][0], mean, std) for k in parts}
            torch.save(Z, fname)
        feat_hours = (time.perf_counter() - t0) / 3600
        bb = {"clip-b16": "ViT-B-16.openai (open_clip)", "dinov2-b14": "vit_base_patch14_dinov2.lvd142m"}[name]
        Y = {k: d[k][1] for k in parts}
        if name == "clip-b16":
            for p, template in PROMPT.items():
                with torch.no_grad():
                    txt = tok([template.format(NAME_FIX.get(l, l)) for l in classes]).cuda()
                    T = F.normalize(m.encode_text(txt).float(), dim=-1).cpu()
                s = m.logit_scale.exp().item()
                src = ((Z["src_test"] @ T.T).argmax(1) == Y["src_test"]).float().mean().item()
                write_row(f"C3-clip-b16-zeroshot-{p}", f"CLIP-B/16 zero-shot ({p})", bb, "zero-shot", "foundation",
                         src, s * Z["tgt_test"] @ T.T, Y["tgt_test"], classes, d["tgt_test_path"], feat_hours)
        if name == "dinov2-b14":
            mu, sd = Z["src_train"].mean(0), Z["src_train"].std(0) + 1e-6
            Z = {k: (v - mu) / sd for k, v in Z.items()}
        grid = [10 ** e for e in np.arange(-9, -1.5, 0.5)]  # extended down to 1e-9 because CLIP picked the 1e-6 boundary in the first attempt
        for mode, tr, va, setting in (("src", "src_train", "src_val", "foundation"),
                                        ("tgt", "tgt_adapt", "tgt_oracle_val", "target-labeled")):
            best = None
            for lam in grid:
                W, b = fit_logreg(Z[tr], Y[tr], n_cls, lam)
                acc = ((Z[va] @ W + b).argmax(1) == Y[va]).float().mean().item()
                print(f"  {name} {mode} λ={lam:.0e}: val {acc:.4f}", flush=True)
                if best is None or acc > best[0]:
                    best = (acc, lam, W, b)
            _, lam, W, b = best
            src = ((Z["src_test"] @ W + b).argmax(1) == Y["src_test"]).float().mean().item()
            write_row(f"C3-{name}-linprobe-{mode}", f"{name} linear probe ({'Fruits-360' if mode == 'src' else 'Fruit-262 adapt, labeled'}; λ={lam:.0e})",
                     bb, "linear-probe", setting, src, Z["tgt_test"] @ W + b, Y["tgt_test"], classes, d["tgt_test_path"], feat_hours)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
