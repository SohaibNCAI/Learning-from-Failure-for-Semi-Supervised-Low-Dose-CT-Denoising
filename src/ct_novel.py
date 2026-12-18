"""Addition to the base method: noise correlation estimated from the unlabeled low-dose scans.

Adjacent slices of one scan share most of their anatomy but not their noise, so their difference in
flat regions is mostly noise. Its averaged power spectrum gives the filter that shapes the synthetic
noise. No full-dose image and no hand-chosen correlation width are used. The noise strength stays as
in synthetic_noise, so only the spatial correlation changes.

.venv/Scripts/python.exe src/ct_novel.py estimate
.venv/Scripts/python.exe src/ct_novel.py train
.venv/Scripts/python.exe src/ct_novel.py eval
Set CT_SET=tcia to repeat all three steps on the second patient set.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

import ct_data

if os.environ.get("CT_SET") == "tcia":      # second patient set, same code and settings
    ct_data.CT = ct_data.ROOT / "data" / "ct_tcia"
    ct_data.RESULTS = ct_data.ROOT / "results" / "ct_tcia"

import ct_train
from ct_data import DEVICE, RESULTS, VAL_EVERY, get_split, load

OUT = RESULTS / "novel"
SEEDS = (0, 1, 2)
P, STRIDE, FLAT, K = 64, 32, 0.2, 15     # patch, step, fraction of flattest patches kept, kernel size


def patches(x):
    return x.unfold(1, P, STRIDE).unfold(2, P, STRIDE).reshape(-1, P, P)


def power(noise, robust=False):
    """2D power spectrum of zero-mean, Hann-windowed patches. robust: per-frequency median, so that the
    few patches where anatomy changes between slices do not dominate (the constant median/mean factor
    drops out when the spectrum is normalized)."""
    w = torch.hann_window(P, device=noise.device)
    w = torch.outer(w, w)
    n = noise - noise.mean((1, 2), keepdim=True)
    s = torch.fft.fft2(n * w).abs().pow(2) / w.pow(2).sum()
    return s.median(0).values if robust else s.mean(0)


def radial(s):
    f = torch.fft.fftfreq(P, device=s.device)
    r = torch.sqrt(f[:, None] ** 2 + f[None] ** 2)
    idx = (r * P).round().long().clamp(max=P // 2)
    v = torch.stack([s[idx == i].mean() for i in range(P // 2 + 1)])
    return v / v.mean()


def estimate_spectrum():
    """Uses only the low-dose images of the unlabeled patients, without the validation slices."""
    diffs, rough = [], []
    for p in get_split()["unlabeled"]:
        x = load(p, "low").float().to(DEVICE)
        i = torch.tensor([i for i in range(len(x) - 1) if i % VAL_EVERY and (i + 1) % VAL_EVERY], device=DEVICE)
        a, b = x[i], x[i + 1]
        for s in range(0, len(a), 32):
            d = (a[s:s + 32] - b[s:s + 32]) / 2 ** 0.5
            m = (a[s:s + 32] + b[s:s + 32]) / 2          # independent of d, so selecting on it is unbiased
            pm = patches(TF.gaussian_blur(m, 13, 3.0))
            tissue = ((pm > 0.05) & (pm < 0.95)).float().mean((1, 2)) > 0.9
            diffs.append(patches(d)[tissue].cpu())
            rough.append(pm[tissue].std((1, 2)).cpu())
    diffs, rough = torch.cat(diffs), torch.cat(rough)
    keep = rough <= torch.quantile(rough[::max(1, len(rough) // 100000)], FLAT)
    return power(diffs[keep].to(DEVICE), robust=True), int(keep.sum())


def kernel_from(spec):
    """Zero-phase filter whose power response is the estimated spectrum; unit output variance."""
    k = torch.fft.fftshift(torch.fft.ifft2(spec.clamp(min=0).sqrt()).real)
    c, h = P // 2, K // 2
    k = k[c - h:c + h + 1, c - h:c + h + 1]
    return (k / k.pow(2).sum().sqrt())[None, None]


def estimate():
    OUT.mkdir(parents=True, exist_ok=True)
    spec, n = estimate_spectrum()
    k = kernel_from(spec)
    torch.save(k.cpu(), OUT / "kernel.pt")
    # Diagnostic only, never used to set anything: true noise (low - full) on the validation slices.
    true = []
    for p in get_split()["unlabeled"]:
        lo, fu = load(p, "low")[::VAL_EVERY].float(), load(p, "full")[::VAL_EVERY].float()
        pf = patches(fu)
        tissue = ((pf > 0.05) & (pf < 0.95)).float().mean((1, 2)) > 0.9
        true.append(patches(lo - fu)[tissue])
    true = radial(power(torch.cat(true).to(DEVICE)))
    est = radial(spec)
    hand = torch.zeros(P, P, device=DEVICE)          # the hand-chosen Gaussian of ct_extra.py
    g = torch.exp(-torch.arange(-3, 4, device=DEVICE).float() ** 2 / (2 * 0.7 ** 2))
    hand[:7, :7] = torch.outer(g, g)
    hand = radial(torch.fft.fft2(hand).abs().pow(2))
    white = torch.ones_like(true)
    res = dict(flat_patches=n, radial_frequency=[i / P for i in range(P // 2 + 1)],
               true=true.tolist(), estimated=est.tolist(), hand_gaussian=hand.tolist(),
               mean_abs_error={k_: float((v - true).abs().mean())
                               for k_, v in (("estimated", est), ("hand_gaussian", hand), ("white", white))})
    (OUT / "spectrum.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(flat_patches=n, mean_abs_error=res["mean_abs_error"]), indent=1))


def estimated_noise(k):
    def noise(clean, gen):
        n = clean.shape[0]
        sg = 0.02 + 0.06 * torch.rand(n, 1, 1, 1, device=clean.device, generator=gen)
        a = 0.001 + 0.007 * torch.rand(n, 1, 1, 1, device=clean.device, generator=gen)
        std = torch.sqrt(sg ** 2 + a * clean.clamp(0, 1))
        white = torch.randn(clean.shape, device=clean.device, generator=gen)
        col = F.conv2d(F.pad(white, (K // 2,) * 4, mode="circular"), k)
        return (clean + col * std).clamp(0, 1)
    return noise


def train():
    beta = json.loads((RESULTS / "beta.json").read_text())["chosen"]
    ct_train.synthetic_noise = estimated_noise(torch.load(OUT / "kernel.pt", weights_only=True).to(DEVICE))
    ct_train.RESULTS = OUT
    for d in ("models", "logs"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    for s in SEEDS:
        pre = ct_train.get(f"est_pre_s{s}", "A", s, ct_train.PRETRAIN)
        for c in "ACD":
            ct_train.get(f"est_{c}_s{s}", c, s, ct_train.MAIN, beta=beta if c == "D" else 0.0, init=pre)
    print("NOVEL TRAINING COMPLETE", flush=True)


def evaluate():
    from concurrent.futures import ProcessPoolExecutor
    from ct_eval import METRICS, metrics, run_net
    names = {"A": "Estimated noise, supervised", "C": "Estimated noise + C", "D": "Estimated noise + D"}
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for patient in get_split()["test"]:
            x = load(patient, "low").float().clamp(0, 1).numpy()
            ref = load(patient, "full").float().clamp(0, 1).numpy()
            for key, label in names.items():
                for s in SEEDS:
                    out = run_net(OUT / "models" / f"est_{key}_s{s}.pt", x)
                    for k, m in enumerate(pool.map(metrics, zip(out, ref), chunksize=4)):
                        rows.append(dict(patient=patient, method=label, seed=s, slice=k, **m))
                print(patient, label, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_slice.csv", index=False)
    summary = df.groupby(["method", "seed"], sort=False)[METRICS].mean().groupby("method", sort=False).agg(["mean", "std"])
    summary.to_csv(OUT / "summary.csv", float_format="%.4f")
    df.groupby(["patient", "method"], sort=False)[METRICS].mean().to_csv(OUT / "per_patient.csv", float_format="%.4f")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    {"estimate": estimate, "train": train, "eval": evaluate}[sys.argv[1]]()
