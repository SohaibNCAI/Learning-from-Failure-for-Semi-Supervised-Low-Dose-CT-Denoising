"""Follow-up experiments, added after the planned ablation had been evaluated.

They explain the planned results and do not replace them:
  niqe_C, niqe_D  the proposal's fallback score (NIQE) in place of the wavelet/edge score
  noselect        reliable target = current teacher output, no quality selection (compare with B)
  oracle          reliable database chosen by PSNR against full dose (upper bound for any score, compare with C)
  corr_A, corr_C  synthetic noise with spatial correlation instead of white noise
  real            supervised training on the real low/full pairs of the labeled patients

.venv_iqa/Scripts/python.exe src/ct_extra.py check     # wavelet/edge score against NIQE on validation
.venv_iqa/Scripts/python.exe src/ct_extra.py train
.venv/Scripts/python.exe     src/ct_extra.py eval      # same environment as the planned evaluation
"""
import copy
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import ct_data
import ct_train
from ct_data import DEVICE, RESULTS, get_split, labeled_full, load, validation

OUT = RESULTS / "extra"
SEEDS = (0, 1, 2)
BETA = json.loads((RESULTS / "beta.json").read_text())["chosen"]
ORIG_SCORES, ORIG_DB, ORIG_NOISE = ct_train.scores, ct_train.Databases, ct_train.synthetic_noise


# ---------------------------------------------------------------- alternative scores and databases
_niqe = None


@torch.no_grad()
def niqe_scores(out, inp, bs=16):
    """1 / NIQE, so that higher is better and the value is positive."""
    global _niqe
    if _niqe is None:
        import pyiqa
        _niqe = pyiqa.create_metric("niqe", device=DEVICE)
    v = torch.cat([_niqe(out[i:i + bs, None].float().clamp(0, 1).repeat(1, 3, 1, 1)).reshape(-1)
                   for i in range(0, len(out), bs)]).float()
    return torch.where(torch.isfinite(v) & (v > 0), 1 / v, torch.full_like(v, 1e-3))


def unlabeled_full():
    """References of the unlabeled slices. Used only by the oracle experiment."""
    out = []
    for p in get_split()["unlabeled"]:
        x = load(p, "full")
        out.append(x[[i for i in range(len(x)) if i % ct_data.VAL_EVERY]])
    return torch.cat(out).clamp(0, 1).to(DEVICE)


class NoSelection(ORIG_DB):
    def update(self, student, teacher):
        self.r = ct_train.infer(teacher, self.x).half().cpu()
        self.zr = torch.ones_like(self.zx)
        return dict(reliable=1.0, unreliable=0.0)


def correlated_noise(clean, gen):
    """Same signal-dependent variance as synthetic_noise, but spatially correlated (Gaussian-filtered)."""
    n = clean.shape[0]
    sg = 0.02 + 0.06 * torch.rand(n, 1, 1, 1, device=clean.device, generator=gen)
    a = 0.001 + 0.007 * torch.rand(n, 1, 1, 1, device=clean.device, generator=gen)
    std = torch.sqrt(sg ** 2 + a * clean.clamp(0, 1))
    k = torch.exp(-torch.arange(-3, 4, device=clean.device).float() ** 2 / (2 * 0.7 ** 2))
    k = torch.outer(k, k)
    k = (k / k.pow(2).sum().sqrt())[None, None]          # keeps unit variance
    white = torch.randn(clean.shape, device=clean.device, generator=gen)
    noise = F.conv2d(F.pad(white, (3, 3, 3, 3), mode="circular"), k)
    return (clean + noise * std).clamp(0, 1)


# ---------------------------------------------------------------- training
def train_real(seed, iters):
    """Supervised on the real low/full pairs of the three labeled patients."""
    tag = f"x_real_s{seed}"
    if ct_train.done(tag):
        return
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    clean = labeled_full()
    low = torch.cat([load(p, "low") for p in get_split()["labeled"]]).to(DEVICE)
    student = ct_train.ARCHS["unet"]().to(DEVICE)
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    opt = torch.optim.Adam(student.parameters(), lr=ct_train.LR, betas=(0.9, 0.999))
    log, start = [], time.time()
    for it in range(iters):
        pos = ct_train.crops(len(clean), clean.shape[1:], clean, gen)
        loss = (student(ct_train.cut(low, pos).clamp(0, 1)) - ct_train.cut(clean, pos).clamp(0, 1)).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for t, s in zip(teacher.parameters(), student.parameters()):
                t.lerp_(s, 1 - ct_train.EMA)
        if (it + 1) % 5000 == 0 or it + 1 == iters:
            log.append(dict(iter=it + 1, loss=float(loss), val_psnr_teacher=ct_train.psnr(teacher)))
            print(tag, log[-1], flush=True)
    torch.save(teacher.state_dict(), OUT / "models" / f"{tag}.pt")
    (OUT / "logs" / f"{tag}.json").write_text(json.dumps(
        dict(val_psnr=ct_train.psnr(teacher), iters=iters, minutes=(time.time() - start) / 60, log=log), indent=1))


def run(tag, config, seed, init, scores=ORIG_SCORES, db=ORIG_DB, noise=ORIG_NOISE, iters=ct_train.MAIN):
    ct_train.scores, ct_train.Databases, ct_train.synthetic_noise = scores, db, noise
    try:
        return ct_train.get(tag, config, seed, iters, beta=BETA if config == "D" else 0.0, init=init)
    finally:
        ct_train.scores, ct_train.Databases, ct_train.synthetic_noise = ORIG_SCORES, ORIG_DB, ORIG_NOISE


def train():
    ct_train.RESULTS = OUT
    for d in ("models", "logs"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    ref = unlabeled_full()

    def oracle_scores(out, inp):
        return -10 * torch.log10((out.float() - ref).pow(2).mean((1, 2)))

    for s in SEEDS:
        pre = RESULTS / "models" / f"pretrain_s{s}.pt"
        train_real(s, ct_train.PRETRAIN + ct_train.MAIN)
        cpre = run(f"x_corr_pre_s{s}", "A", s, None, noise=correlated_noise, iters=ct_train.PRETRAIN)
        run(f"x_corr_A_s{s}", "A", s, cpre, noise=correlated_noise)
        run(f"x_corr_C_s{s}", "C", s, cpre, noise=correlated_noise)
        run(f"x_noselect_s{s}", "B", s, pre, db=NoSelection)
        run(f"x_oracle_s{s}", "C", s, pre, scores=oracle_scores)
        run(f"x_niqe_C_s{s}", "C", s, pre, scores=niqe_scores)
        run(f"x_niqe_D_s{s}", "D", s, pre, scores=niqe_scores)
    print("EXTRA TRAINING COMPLETE", flush=True)


# ---------------------------------------------------------------- score check and evaluation
def check():
    import cv2
    from ct_eval import run_net
    OUT.mkdir(parents=True, exist_ok=True)
    lo, fu = validation()
    x = lo.cpu().numpy()
    cands = {"input": x, "unet": run_net(RESULTS / "models" / "pretrain_s0.pt", x)}
    for s in (0.7, 1.5, 3.0):
        cands[f"gauss{s}"] = np.stack([cv2.GaussianBlur(i, (0, 0), s) for i in x])
    p = np.stack([-10 * np.log10(((c - fu.cpu().numpy()) ** 2).mean((1, 2))) for c in cands.values()], 1)
    res = dict(candidates=list(cands), mean_psnr=p.mean(0).tolist())
    for name, fn in (("wavelet_edge", ORIG_SCORES), ("niqe", niqe_scores)):
        z = np.stack([fn(torch.from_numpy(c).to(DEVICE), lo).cpu().numpy() for c in cands.values()], 1)
        rho = [pd.Series(a).corr(pd.Series(b), method="spearman") for a, b in zip(z, p)]
        res[name] = dict(mean_score=z.mean(0).tolist(), mean_spearman=float(np.nanmean(rho)),
                         top1_agreement=float(np.mean(z.argmax(1) == p.argmax(1))),
                         # the comparison that matters during training: network output against its input
                         output_vs_input_agreement=float(np.mean((z[:, 1] > z[:, 0]) == (p[:, 1] > p[:, 0]))))
    (OUT / "score_comparison.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def evaluate():
    from concurrent.futures import ProcessPoolExecutor
    from ct_eval import METRICS, metrics, run_net
    names = {"real": "Supervised on real pairs", "corr_A": "Correlated noise, supervised",
             "corr_C": "Correlated noise + C", "noselect": "B without selection",
             "oracle": "C with oracle selection", "niqe_C": "C with NIQE", "niqe_D": "D with NIQE"}
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for patient in get_split()["test"]:
            x = load(patient, "low").float().clamp(0, 1).numpy()
            ref = load(patient, "full").float().clamp(0, 1).numpy()
            for key, label in names.items():
                for s in SEEDS:
                    out = run_net(OUT / "models" / f"x_{key}_s{s}.pt", x)
                    for k, m in enumerate(pool.map(metrics, zip(out, ref), chunksize=4)):
                        rows.append(dict(patient=patient, method=label, seed=s, slice=k, **m))
                print(patient, label, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_slice.csv", index=False)
    summary = df.groupby(["method", "seed"], sort=False)[METRICS].mean().groupby("method", sort=False).agg(["mean", "std"])
    summary.to_csv(OUT / "summary.csv", float_format="%.4f")
    df.groupby(["patient", "method"], sort=False)[METRICS].mean().to_csv(OUT / "per_patient.csv", float_format="%.4f")
    print(summary.round(4).to_string())
    print("EXTRA EVALUATION COMPLETE", flush=True)


if __name__ == "__main__":
    {"check": check, "train": train, "eval": evaluate}[sys.argv[1]]()
