"""Evaluation on the two test patients: metrics, BM3D baseline, quality-score check and figures.

python src/ct_eval.py            # after ct_train.py has finished
python src/ct_eval.py --smoke    # quick code test on a few slices with the smoke models
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch

import ct_data
from ct_data import DEVICE, HU_HI, HU_LO, get_split, load, validation
from ct_model import ARCHS, quality_score

SPAN = HU_HI - HU_LO
METRICS = ["psnr", "ssim", "rmse_hu", "edge_f", "grad_err_hu"]


def edges(x):
    g = cv2.GaussianBlur(np.round(x * 255).astype(np.uint8), (0, 0), 1.0)
    return cv2.Canny(g, 30, 90) > 0


def grad(x):
    return np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)) / 8


def metrics(args):
    """Full-reference metrics of one slice, images in [0, 1] of the soft-tissue window."""
    from skimage.metrics import structural_similarity
    out, ref = args
    mse = float(np.mean((out - ref) ** 2))
    ssim = structural_similarity(ref, out, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                 use_sample_covariance=False)
    e, r = edges(out), edges(ref)
    k = np.ones((3, 3), np.uint8)   # one pixel tolerance
    precision = (e & (cv2.dilate(r.astype(np.uint8), k) > 0)).sum() / max(e.sum(), 1)
    recall = (r & (cv2.dilate(e.astype(np.uint8), k) > 0)).sum() / max(r.sum(), 1)
    return dict(psnr=-10 * np.log10(mse), ssim=ssim, rmse_hu=np.sqrt(mse) * SPAN,
                edge_f=2 * precision * recall / max(precision + recall, 1e-9),
                grad_err_hu=float(np.mean(np.abs(grad(out) - grad(ref)))) * SPAN)


def run_bm3d(args):
    import bm3d
    x, sigma = args
    return np.clip(bm3d.bm3d(x, sigma_psd=sigma), 0, 1).astype(np.float32)


@torch.no_grad()
def run_net(path, x, bs=8):
    net = ARCHS["nafnet" if path.name.startswith("naf") else "unet"]().to(DEVICE).eval()
    net.load_state_dict(torch.load(path, weights_only=True))
    t = torch.from_numpy(x).to(DEVICE)[:, None]
    return torch.cat([net(t[i:i + bs]).clamp(0, 1) for i in range(0, len(t), bs)])[:, 0].cpu().numpy()


def choose_bm3d_sigma(pool, smoke):
    lo, fu = (v.cpu().numpy() for v in validation())
    step = 20 if smoke else 3
    lo, fu = lo[::step], fu[::step]
    table = {}
    for s in (0.02, 0.03, 0.04, 0.05, 0.065, 0.08, 0.1, 0.12, 0.15, 0.18):
        out = list(pool.map(run_bm3d, [(x, s) for x in lo]))
        table[s] = float(np.mean([-10 * np.log10(np.mean((o - f) ** 2)) for o, f in zip(out, fu)]))
        print("bm3d sigma", s, "validation PSNR", round(table[s], 3), flush=True)
    return max(table, key=table.get), table


def score_check(model_path, out_dir):
    """Does the no-reference score rank candidate restorations like PSNR does? (validation slices)"""
    lo, fu = validation()
    x = lo.cpu().numpy()
    cands = {"input": x, "unet": run_net(model_path, x)}
    for s in (0.7, 1.5, 3.0):
        cands[f"gauss{s}"] = np.stack([cv2.GaussianBlur(i, (0, 0), s) for i in x])
    z, p = [], []
    for c in cands.values():
        t = torch.from_numpy(c).to(DEVICE)
        z.append(torch.cat([quality_score(t[i:i + 16, None], lo[i:i + 16, None]) for i in range(0, len(t), 16)]).cpu().numpy())
        p.append(-10 * np.log10(((c - fu.cpu().numpy()) ** 2).mean((1, 2))))
    z, p = np.stack(z, 1), np.stack(p, 1)
    rho = [pd.Series(a).corr(pd.Series(b), method="spearman") for a, b in zip(z, p)]
    res = dict(candidates=list(cands), mean_score=z.mean(0).tolist(), mean_psnr=p.mean(0).tolist(),
               mean_spearman=float(np.nanmean(rho)), top1_agreement=float(np.mean(z.argmax(1) == p.argmax(1))))
    (out_dir / "quality_score_check.json").write_text(json.dumps(res, indent=1))
    print("quality score check:", json.dumps(res), flush=True)


def figures(images, ref, fig_dir, idx, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = list(images) + ["Full dose"]
    ims = [images[c][idx] for c in images] + [ref[idx]]
    # zoom on the 128x128 region of the reference with the most edges inside the body
    e = cv2.boxFilter(edges(ref[idx]).astype(np.float32), -1, (128, 128))
    e[:96], e[-96:], e[:, :96], e[:, -96:] = 0, 0, 0, 0
    y, x = np.unravel_index(e.argmax(), e.shape)
    crop = lambda a: a[y - 64:y + 64, x - 64:x + 64]
    rows = [("Slice", lambda a: a, dict(cmap="gray", vmin=0, vmax=1)),
            ("Zoom", crop, dict(cmap="gray", vmin=0, vmax=1)),
            ("Difference to full dose", lambda a: crop(a - ref[idx]), dict(cmap="RdBu_r", vmin=-.25, vmax=.25)),
            ("Canny edges", lambda a: crop(edges(a)), dict(cmap="gray")),
            ("Gradient magnitude", lambda a: crop(grad(a)), dict(cmap="magma", vmin=0, vmax=.15))]
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(2.3 * len(cols), 2.35 * len(rows)))
    for i, (title, f, kw) in enumerate(rows):
        for j, (c, im) in enumerate(zip(cols, ims)):
            ax[i, j].imshow(f(im), interpolation="nearest", **kw)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(c, fontsize=10)
                ax[i, j].add_patch(plt.Rectangle((x - 64, y - 64), 128, 128, fill=False, color="yellow"))
        ax[i, 0].set_ylabel(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}.png", dpi=170)
    plt.close(fig)


def main(smoke):
    res = ct_data.RESULTS / "smoke" if smoke else ct_data.RESULTS
    tab, fig_dir = res / "tables", res / "figures"
    tab.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    seeds = (0,) if smoke else (0, 1, 2)
    rows, shown = [], {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        score_check(res / "models" / "pretrain_s0.pt", tab)
        sigma, table = choose_bm3d_sigma(pool, smoke)
        (tab / "bm3d_sigma.json").write_text(json.dumps(dict(chosen=sigma, validation_psnr=table), indent=1))
        for patient in get_split()["test"]:
            x = load(patient, "low").float().clamp(0, 1).numpy()
            ref = load(patient, "full").float().clamp(0, 1).numpy()
            if smoke:
                x, ref = x[40:44], ref[40:44]
            outputs = {("Low dose", 0): x, ("BM3D", 0): np.stack(list(pool.map(run_bm3d, [(i, sigma) for i in x])))}
            for c, label in zip("ABCD", ["A supervised", "B +reliable", "C +contrastive", "D full"]):
                for s in seeds:
                    outputs[label, s] = run_net(res / "models" / f"{c}_s{s}.pt", x)
            for c, label in (("A", "NAFNet supervised"), ("D", "NAFNet full")):
                for s in seeds:
                    outputs[label, s] = run_net(res / "models" / f"naf_{c}_s{s}.pt", x)
            for (method, seed), out in outputs.items():
                for k, m in enumerate(pool.map(metrics, zip(out, ref), chunksize=4)):
                    rows.append(dict(patient=patient, method=method, seed=seed, slice=k, **m))
                print(patient, method, seed, "done", flush=True)
            shown = {m: o for (m, s), o in outputs.items() if s == 0}
            for frac in (0.35, 0.65):
                k = int(frac * len(x))
                figures(shown, ref, fig_dir, k, f"{patient}_slice{k}")
    df = pd.DataFrame(rows)
    df.to_csv(tab / "per_slice.csv", index=False)
    order = list(dict.fromkeys(df.method))
    per_seed = df.groupby(["method", "seed"], sort=False)[METRICS].mean()
    summary = per_seed.groupby("method", sort=False).agg(["mean", "std"]).loc[order]
    summary.to_csv(tab / "summary.csv", float_format="%.4f")
    df.groupby(["patient", "method"], sort=False)[METRICS].mean().to_csv(tab / "per_patient.csv", float_format="%.4f")
    print(summary.round(4).to_string())
    print("EVALUATION COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args().smoke)
