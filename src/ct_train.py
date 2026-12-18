"""Training: supervised pre-training, then the four ablation configurations.

A  supervised only
B  + reliable pseudo ground truths (appearance loss)
C  B + contrastive loss with the unreliable database
D  C + adaptive Fourier phase-consistency loss (full method)

All four start from the same supervised checkpoint and run the same number of further iterations.

python src/ct_train.py                 # all configurations, 3 seeds, after choosing beta on validation
python src/ct_train.py --smoke         # a few hundred iterations to test the code
"""
import argparse
import copy
import json
import time

import torch

from ct_data import DEVICE, RESULTS, labeled_full, unlabeled_low, validation
from ct_model import ARCHS, VGGFeatures, contrastive_loss, phase_distance, quality_score, synthetic_noise

PATCH, BATCH, LR, EMA, ALPHA = 128, 4, 2e-4, 0.999, 0.2
PRETRAIN, MAIN, DB_EVERY = 10000, 15000, 1000


def crops(n_slices, shape, ref, gen):
    """Random patch positions, preferring patches that contain tissue."""
    out = []
    while len(out) < BATCH:
        i = int(torch.randint(n_slices, (1,), generator=gen))
        y = int(torch.randint(shape[0] - PATCH + 1, (1,), generator=gen))
        x = int(torch.randint(shape[1] - PATCH + 1, (1,), generator=gen))
        v = ref[i, y:y + PATCH:8, x:x + PATCH:8]
        if ((v > 0.05) & (v < 0.95)).float().mean() > 0.2:
            out.append((i, y, x))
    return out


def cut(stack, pos):
    return torch.stack([stack[i, y:y + PATCH, x:x + PATCH] for i, y, x in pos])[:, None].float()


@torch.no_grad()
def infer(net, x, bs=16):
    return torch.cat([net(x[i:i + bs, None].float()).clamp(0, 1) for i in range(0, len(x), bs)])[:, 0]


@torch.no_grad()
def scores(out, inp, bs=32):
    return torch.cat([quality_score(out[i:i + bs, None].float(), inp[i:i + bs, None].float())
                      for i in range(0, len(out), bs)])


def psnr(net):
    lo, fu = validation()
    mse = (infer(net, lo) - fu).pow(2).mean((1, 2))
    return float((-10 * torch.log10(mse)).mean())


class Databases:
    """One reliable and one unreliable entry per unlabeled slice (Algorithm 1 of Cap & Cham)."""

    def __init__(self, x):
        self.x = x
        n = len(x)
        self.zx = scores(x, x)
        self.zr = torch.full((n,), -float("inf"), device=DEVICE)
        self.zu = self.zr.clone()
        self.r = torch.zeros(x.shape, dtype=torch.float16)      # kept in CPU memory
        self.u = torch.zeros(x.shape, dtype=torch.float16)

    def update(self, student, teacher):
        yt, ys = infer(teacher, self.x), infer(student, self.x)
        zt, zs = scores(yt, self.x), scores(ys, self.x)
        better = zt > torch.maximum(torch.maximum(self.zx, zs), self.zr)
        worse = (~better) & (zt > self.zu)
        yt = yt.half().cpu()
        self.r[better.cpu()] = yt[better.cpu()]
        self.u[worse.cpu()] = yt[worse.cpu()]
        self.zr = torch.where(better, zt, self.zr)
        self.zu = torch.where(worse, zt, self.zu)
        return dict(reliable=float(torch.isfinite(self.zr).float().mean()),
                    unreliable=float(torch.isfinite(self.zu).float().mean()))


def train(config, seed, iters, beta=0.0, init=None, tag=None, db_every=DB_EVERY, arch="unet", extra=None):
    torch.manual_seed(seed)
    cpu_gen = torch.Generator().manual_seed(1000 + seed)
    gen = torch.Generator(DEVICE).manual_seed(2000 + seed)
    clean = labeled_full()
    student = ARCHS[arch]().to(DEVICE)
    if init is not None:
        student.load_state_dict(torch.load(init, weights_only=True))
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    opt = torch.optim.Adam(student.parameters(), lr=LR, betas=(0.9, 0.999))
    semi = config in "BCD"
    if semi:
        real = unlabeled_low()
        db = Databases(real)
        vgg = VGGFeatures().to(DEVICE) if config in "CD" else None
    log, start = [], time.time()
    torch.cuda.reset_peak_memory_stats()
    for it in range(iters):
        if semi and it and it % db_every == 0:
            fill = db.update(student, teacher)
            log.append(dict(iter=it, **fill))
        pos = crops(len(clean), clean.shape[1:], clean, cpu_gen)
        target = cut(clean, pos)
        noisy = synthetic_noise(target, gen)
        loss = (student(noisy) - target.clamp(0, 1)).abs().mean()
        if semi:
            pos_u = crops(len(real), real.shape[1:], real, cpu_gen)
            idx = torch.tensor([p[0] for p in pos_u], device=DEVICE)
            valid = torch.isfinite(db.zr[idx])
            if valid.any():
                xu = cut(real, pos_u)
                r = torch.stack([db.r[i, y:y + PATCH, x:x + PATCH] for i, y, x in pos_u])[:, None].to(DEVICE).float()
                ys = student(xu)
                per = (ys - r).abs().mean((1, 2, 3))                       # appearance loss
                if config in "CD":
                    u = torch.stack([db.u[i, y:y + PATCH, x:x + PATCH] for i, y, x in pos_u])[:, None].to(DEVICE).float()
                    per = per + contrastive_loss(vgg, ys, r, u, xu, torch.isfinite(db.zu[idx]))
                v = valid.float()
                loss = loss + ALPHA * (per * v).sum() / v.sum()
                if config == "D":
                    zr, zx = torch.where(valid, db.zr[idx], 1.0), db.zx[idx]
                    w = zr / (zx + zr)
                    ph = w * phase_distance(ys, r) + (1 - w) * phase_distance(ys, xu)
                    loss = loss + beta * (ph * v).sum() / v.sum()
        if extra is not None:                       # optional added loss, see ct_adjacent.py
            loss = loss + extra(student)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for t, s in zip(teacher.parameters(), student.parameters()):
                t.lerp_(s, 1 - EMA)
        if (it + 1) % 2500 == 0 or it + 1 == iters:
            entry = dict(iter=it + 1, loss=float(loss), val_psnr_teacher=psnr(teacher),
                         minutes=(time.time() - start) / 60)
            log.append(entry)
            print(tag, json.dumps({k: round(v, 4) for k, v in entry.items()}),
                  ("db " + json.dumps(next((e for e in reversed(log) if "reliable" in e), {}))) if semi else "",
                  flush=True)
    ckpt = RESULTS / "models" / f"{tag}.pt"
    torch.save(teacher.state_dict(), ckpt)
    (RESULTS / "logs" / f"{tag}.json").write_text(json.dumps(
        dict(config=config, arch=arch, params_m=sum(p.numel() for p in teacher.parameters()) / 1e6, seed=seed, iters=iters, beta=beta, val_psnr=psnr(teacher),
             peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9,
             minutes=(time.time() - start) / 60, log=log), indent=1))
    return ckpt


def done(tag):
    return (RESULTS / "models" / f"{tag}.pt").exists() and (RESULTS / "logs" / f"{tag}.json").exists()


def get(tag, *a, **k):
    return RESULTS / "models" / f"{tag}.pt" if done(tag) else train(*a, tag=tag, **k)


def main(smoke):
    global RESULTS
    if smoke:
        RESULTS = RESULTS / "smoke"
    for d in ("models", "logs"):
        (RESULTS / d).mkdir(parents=True, exist_ok=True)
    n_pre, n_main, every = (200, 200, 50) if smoke else (PRETRAIN, MAIN, DB_EVERY)
    seeds = (0,) if smoke else (0, 1, 2)
    pre = get("pretrain_s0", "A", 0, n_pre)
    # choose the phase-loss weight on the validation slices (never on the test patients)
    betas = (0.2,) if smoke else (0.2, 0.05, 0.01)
    val = {}
    for b in betas:
        tag = f"D_beta{b}_s0"
        get(tag, "D", 0, n_main, beta=b, init=pre, db_every=every)
        val[b] = json.loads((RESULTS / "logs" / f"{tag}.json").read_text())["val_psnr"]
    beta = max(val, key=val.get)
    (RESULTS / "beta.json").write_text(json.dumps(dict(validation_psnr=val, chosen=beta), indent=1))
    print("beta validation:", val, "-> chosen", beta, flush=True)
    for s in seeds:
        pre = get(f"pretrain_s{s}", "A", s, n_pre)
        for c in "ABCD":
            get(f"{c}_s{s}", c, s, n_main, beta=beta if c == "D" else 0.0, init=pre, db_every=every)
    # extra comparison with a modern backbone: supervised only and the full method
    for s in seeds:
        pre = get(f"naf_pretrain_s{s}", "A", s, n_pre, arch="nafnet")
        for c in "AD":
            get(f"naf_{c}_s{s}", c, s, n_main, beta=beta if c == "D" else 0.0, init=pre, db_every=every, arch="nafnet")
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args().smoke)
