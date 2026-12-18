"""Deep learning addition: an adjacent-slice loss on the unlabeled low-dose scans.

The student predicts slice i+1 from slice i (or i-1 from i). The noise of neighbouring slices is nearly
independent, so the noisy neighbour can act as a training target (Noise2Noise idea). Where anatomy differs
between the two slices the target is wrong, so each pixel is weighted by how well the smoothed slices agree.

.venv/Scripts/python.exe src/ct_adjacent.py train
.venv/Scripts/python.exe src/ct_adjacent.py eval
Set CT_SET=tcia to repeat on the second patient set.
"""
import json
import os
import sys

import pandas as pd
import torch
import torchvision.transforms.functional as TF

import ct_data

if os.environ.get("CT_SET") == "tcia":
    ct_data.CT = ct_data.ROOT / "data" / "ct_tcia"
    ct_data.RESULTS = ct_data.ROOT / "results" / "ct_tcia"

import ct_train
from ct_data import DEVICE, RESULTS, VAL_EVERY, get_split, load

OUT = RESULTS / "adjacent"
SEEDS = (0, 1, 2)
TAU = 0.05                      # agreement width in window units (20 HU), fixed beforehand
LAMBDAS = (0.2, 1.0, 5.0)       # chosen on the validation slices with seed 0


def pairs():
    """Neighbouring low-dose slices of the unlabeled patients, validation slices excluded."""
    a, b = [], []
    for p in get_split()["unlabeled"]:
        x = load(p, "low").float().clamp(0, 1)
        i = [i for i in range(len(x) - 1) if i % VAL_EVERY and (i + 1) % VAL_EVERY]
        a.append(x[i]); b.append(x[[j + 1 for j in i]])
    return torch.cat(a).to(DEVICE), torch.cat(b).to(DEVICE)


def adjacent_loss(a, b, lam, masked, seed):
    gen = torch.Generator().manual_seed(3000 + seed)

    def extra(student):
        pos = ct_train.crops(len(a), a.shape[1:], a, gen)
        x, y = ct_train.cut(a, pos), ct_train.cut(b, pos)
        swap = torch.rand(len(x), 1, 1, 1, generator=gen).to(DEVICE) < 0.5
        x, y = torch.where(swap, y, x), torch.where(swap, x, y)
        w = torch.ones_like(x)
        if masked:
            w = torch.exp(-((TF.gaussian_blur(x, 13, 3.0) - TF.gaussian_blur(y, 13, 3.0)) / TAU) ** 2)
        return lam * (w * (student(x) - y).abs()).sum() / w.sum()
    return extra


def run(tag, config, seed, lam, masked, a, b):
    beta = json.loads((RESULTS / "beta.json").read_text())["chosen"]
    pre = RESULTS / "models" / f"pretrain_s{seed}.pt"
    ct_train.get(tag, config, seed, ct_train.MAIN, beta=beta if config == "D" else 0.0, init=pre,
                 extra=adjacent_loss(a, b, lam, masked, seed))
    return json.loads((OUT / "logs" / f"{tag}.json").read_text())["val_psnr"]


def train():
    ct_train.RESULTS = OUT
    for d in ("models", "logs"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    a, b = pairs()
    val = {l: run(f"search_{l}", "A", 0, l, True, a, b) for l in LAMBDAS}
    lam = max(val, key=val.get)
    (OUT / "lambda.json").write_text(json.dumps(dict(validation_psnr=val, chosen=lam), indent=1))
    print("lambda validation:", val, "-> chosen", lam, flush=True)
    for s in SEEDS:
        run(f"adj_A_s{s}", "A", s, lam, True, a, b)
        run(f"adj_nomask_s{s}", "A", s, lam, False, a, b)
        run(f"adj_D_s{s}", "D", s, lam, True, a, b)
    print("ADJACENT TRAINING COMPLETE", flush=True)


def evaluate():
    from concurrent.futures import ProcessPoolExecutor
    from ct_eval import METRICS, metrics, run_net
    names = {"A": "Supervised + adjacent loss", "nomask": "Supervised + adjacent loss, no weighting",
             "D": "Full method + adjacent loss"}
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for patient in get_split()["test"]:
            x = load(patient, "low").float().clamp(0, 1).numpy()
            ref = load(patient, "full").float().clamp(0, 1).numpy()
            for key, label in names.items():
                for s in SEEDS:
                    out = run_net(OUT / "models" / f"adj_{key}_s{s}.pt", x)
                    for k, m in enumerate(pool.map(metrics, zip(out, ref), chunksize=4)):
                        rows.append(dict(patient=patient, method=label, seed=s, slice=k, **m))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_slice.csv", index=False)
    summary = df.groupby(["method", "seed"], sort=False)[METRICS].mean().groupby("method", sort=False).agg(["mean", "std"])
    summary.to_csv(OUT / "summary.csv", float_format="%.4f")
    df.groupby(["patient", "method"], sort=False)[METRICS].mean().to_csv(OUT / "per_patient.csv", float_format="%.4f")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    {"train": train, "eval": evaluate}[sys.argv[1]]()
