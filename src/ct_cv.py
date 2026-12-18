"""Five-fold rotation over all ten patients of a set, so that every patient is tested once.

CV_SET=main|tcia FOLD=0..4 .venv/Scripts/python.exe src/ct_cv.py
Each fold keeps the 3 labeled / 5 unlabeled / 2 test layout; fold 4 is the original split. One seed per fold.
Fixed from the first study: phase weight, mask width, noise estimator. Chosen per fold on its own validation
slices: BM3D noise level and the adjacent-loss weight. SMOKE=1 runs a few iterations to test the code.
"""
import copy
import json
import os
import sys

import pandas as pd
import torch

import ct_data

SET, FOLD, SMOKE = os.environ.get("CV_SET", "main"), int(os.environ["FOLD"]), bool(os.environ.get("SMOKE"))
ct_data.CT = ct_data.ROOT / "data" / ("ct" if SET == "main" else "ct_tcia")
BASE = ct_data.ROOT / "results" / ("ct" if SET == "main" else "ct_tcia")
_s = json.loads((ct_data.CT / "split.json").read_text())["split"]
_p = _s["labeled"] + _s["unlabeled"] + _s["test"]
_rest = [_p[(2 * FOLD + 2 + i) % 10] for i in range(8)]
SPLIT = dict(labeled=_rest[:3], unlabeled=_rest[3:], test=_p[2 * FOLD:2 * FOLD + 2])
ct_data.get_split = lambda: SPLIT
ct_data.RESULTS = BASE / ("cv_smoke" if SMOKE else "cv") / f"f{FOLD}"

import ct_adjacent
import ct_novel
import ct_train
from ct_data import DEVICE, RESULTS, labeled_full, load

LAMBDAS = (0.05, 0.2, 1.0)
if SMOKE:
    ct_train.PRETRAIN, ct_train.MAIN = 100, 100
ITERS = ct_train.PRETRAIN + ct_train.MAIN


def plain(tag, low, target, extra=None):
    """Supervised on given pairs (real data), or only on an added loss (self-supervised, low is None)."""
    if ct_train.done(tag):
        return
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1000)
    student = ct_train.ARCHS["unet"]().to(DEVICE)
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    opt = torch.optim.Adam(student.parameters(), lr=ct_train.LR, betas=(0.9, 0.999))
    for it in range(ITERS):
        if low is None:
            loss = extra(student)
        else:
            pos = ct_train.crops(len(target), target.shape[1:], target, gen)
            loss = (student(ct_train.cut(low, pos).clamp(0, 1)) - ct_train.cut(target, pos).clamp(0, 1)).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for t, s in zip(teacher.parameters(), student.parameters()):
                t.lerp_(s, 1 - ct_train.EMA)
    torch.save(teacher.state_dict(), RESULTS / "models" / f"{tag}.pt")
    (RESULTS / "logs" / f"{tag}.json").write_text(json.dumps(dict(val_psnr=ct_train.psnr(teacher), iters=ITERS)))


def val(tag):
    return json.loads((RESULTS / "logs" / f"{tag}.json").read_text())["val_psnr"]


def run_bm3d(args):
    """ct_eval.run_bm3d on one thread: the parallel workers otherwise fight over the cores. Same output."""
    import bm3d
    import numpy as np
    x, sigma = args
    profile = bm3d.BM3DProfile()
    profile.num_threads = 1
    return np.clip(bm3d.bm3d(x, sigma_psd=sigma, profile=profile), 0, 1).astype(np.float32)


def train():
    for d in ("models", "logs"):
        (RESULTS / d).mkdir(parents=True, exist_ok=True)
    (RESULTS / "split.json").write_text(json.dumps(SPLIT))
    ct_train.RESULTS = RESULTS
    n, every = ct_train.MAIN, 50 if SMOKE else ct_train.DB_EVERY
    beta = json.loads((BASE / "beta.json").read_text())["chosen"]
    a, b = ct_adjacent.pairs()

    pre = ct_train.get("pre", "A", 0, ct_train.PRETRAIN)
    ct_train.get("A", "A", 0, n, init=pre)
    ct_train.get("D", "D", 0, n, beta=beta, init=pre, db_every=every)
    for lam in LAMBDAS:
        ct_train.get(f"adj_{lam}", "A", 0, n, init=pre, extra=ct_adjacent.adjacent_loss(a, b, lam, True, 0))
    lam = max(LAMBDAS, key=lambda l: val(f"adj_{l}"))
    (RESULTS / "lambda.json").write_text(json.dumps(dict(chosen=lam, validation={l: val(f"adj_{l}") for l in LAMBDAS})))

    ct_novel.estimate()
    white = ct_train.synthetic_noise
    ct_train.synthetic_noise = ct_novel.estimated_noise(torch.load(ct_novel.OUT / "kernel.pt", weights_only=True).to(DEVICE))
    pre_e = ct_train.get("pre_est", "A", 0, ct_train.PRETRAIN)
    ct_train.get("est", "A", 0, n, init=pre_e)
    ct_train.get("both", "A", 0, n, init=pre_e, extra=ct_adjacent.adjacent_loss(a, b, lam, True, 0))
    ct_train.synthetic_noise = white

    plain("selfsup", None, None, ct_adjacent.adjacent_loss(a, b, 1.0, True, 0))
    low = torch.cat([load(p, "low") for p in SPLIT["labeled"]]).to(DEVICE)
    plain("real", low, labeled_full())
    return lam


def evaluate(lam):
    from concurrent.futures import ProcessPoolExecutor
    import ct_eval
    from ct_eval import choose_bm3d_sigma, metrics, run_net
    ct_eval.run_bm3d = run_bm3d
    nets = {"Supervised only": "A", "Full method of [1]": "D", "Self-supervised (adjacent slices only)": "selfsup",
            "Estimated noise": "est", "Adjacent loss": f"adj_{lam}", "Both additions": "both", "Real pairs": "real"}
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        sigma, table = choose_bm3d_sigma(pool, SMOKE)
        (RESULTS / "bm3d_sigma.json").write_text(json.dumps(dict(chosen=sigma, validation_psnr=table)))
        for patient in SPLIT["test"]:
            x = load(patient, "low").float().clamp(0, 1).numpy()
            ref = load(patient, "full").float().clamp(0, 1).numpy()
            if SMOKE:
                x, ref = x[40:44], ref[40:44]
            outs = {"Low-dose input": x, "BM3D": list(pool.map(run_bm3d, [(i, sigma) for i in x]))}
            outs.update({k: run_net(RESULTS / "models" / f"{t}.pt", x) for k, t in nets.items()})
            for method, out in outs.items():
                for i, m in enumerate(pool.map(metrics, zip(out, ref), chunksize=4)):
                    rows.append(dict(set=SET, fold=FOLD, patient=patient, method=method, slice=i, **m))
    pd.DataFrame(rows).to_csv(RESULTS / "per_slice.csv", index=False)
    print(f"FOLD COMPLETE {SET} {FOLD}", flush=True)


if __name__ == "__main__":
    if not (RESULTS / "per_slice.csv").exists():
        evaluate(train())
