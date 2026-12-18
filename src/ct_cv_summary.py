"""Combine the 10 rotations: per-patient means, then paired tests over the 20 patients."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = Path(__file__).resolve().parents[1] / "results"
OUT = R / "cv_summary"
OUT.mkdir(exist_ok=True)

files = sorted(R.glob("ct/cv/f*/per_slice.csv")) + sorted(R.glob("ct_tcia/cv/f*/per_slice.csv"))
assert len(files) == 10, files
hand = sorted(R.glob("ct/cv/f*/per_slice_hand.csv")) + sorted(R.glob("ct_tcia/cv/f*/per_slice_hand.csv"))
assert len(hand) == 10, hand
d = pd.concat([pd.read_csv(f) for f in files + hand])
metrics = ["psnr", "ssim", "rmse_hu", "edge_f", "grad_err_hu"]
p = d.groupby(["set", "patient", "method"])[metrics].mean().reset_index()
assert (p.groupby("method").size() == 20).all(), p.groupby("method").size()
p.to_csv(OUT / "per_patient.csv", index=False)

means = pd.concat([p.groupby(["set", "method"])[metrics].mean(),
                   p.assign(set="all 20").groupby(["set", "method"])[metrics].mean()])
means.to_csv(OUT / "summary.csv")
print(means.sort_values(["set", "psnr"]).round(4).to_string())

E, B, S, A = "Estimated noise", "Both additions", "Self-supervised (adjacent slices only)", "Adjacent loss"
PAIRS = [(E, "Hand-chosen filter"), ("Hand-chosen filter", "BM3D"), (E, "BM3D"), (E, "Supervised only"), (E, "Full method of [1]"), ("Full method of [1]", "Supervised only"),
         (B, E), (B, "BM3D"), (A, S), (A, "Full method of [1]"), (A, "BM3D"), ("Real pairs", E)]
# Main fold 4 is the split the two additions were developed on.
main4 = set(d[(d.set == "main") & (d.fold == 4)].patient)
rows = []
for name, sub in (("all 20", p), ("main", p[p.set == "main"]), ("tcia", p[p.set == "tcia"]),
                  ("18, without development patients", p[~p.patient.isin(main4)])):
    for metric in metrics:
        t = sub.pivot(index="patient", columns="method", values=metric)
        better = -1 if metric in ("rmse_hu", "grad_err_hu") else 1
        for a, b in PAIRS:
            diff = t[a] - t[b]
            rows.append(dict(patients=name, metric=metric, a=a, b=b, n=len(diff), mean_diff=diff.mean(),
                             a_wins=int((diff * better > 0).sum()), p=wilcoxon(diff).pvalue))
t = pd.DataFrame(rows)
# Holm correction within each patient group and metric.
for _, g in t.groupby(["patients", "metric"]):
    order = g.p.sort_values().index
    adj = (g.p[order] * np.arange(len(g), 0, -1)).cummax().clip(upper=1)
    t.loc[order, "p_holm"] = adj
t.to_csv(OUT / "paired_tests.csv", index=False)
print(t[t.metric.isin(["psnr", "ssim", "edge_f"])].to_string(index=False, float_format=lambda v: f"{v:.5f}"))
