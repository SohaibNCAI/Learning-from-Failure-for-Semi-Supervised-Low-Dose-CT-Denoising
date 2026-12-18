"""Hand-chosen noise filter (ct_extra.correlated_noise, Gaussian, 0.7 px) on the same 10 rotations.

CV_SET=main|tcia FOLD=0..4 .venv/Scripts/python.exe src/ct_cv_hand.py
Trained exactly like "Estimated noise" in ct_cv.py: supervised, same iterations, same seed. Only the filter differs.
"""
import pandas as pd

import ct_cv  # sets the data set, the rotation's split and its results folder
import ct_data

ct_data.RESULTS = ct_cv.BASE          # ct_extra reads the first study's beta.json when imported
import ct_extra

ct_data.RESULTS = ct_cv.RESULTS

from ct_cv import RESULTS, SET, FOLD, SMOKE, SPLIT, ct_train
from ct_data import load


def train():
    for d in ("models", "logs"):
        (RESULTS / d).mkdir(parents=True, exist_ok=True)
    ct_train.RESULTS = RESULTS
    ct_train.synthetic_noise = ct_extra.correlated_noise
    pre = ct_train.get("pre_hand", "A", 0, ct_train.PRETRAIN)
    return ct_train.get("hand", "A", 0, ct_train.MAIN, init=pre)


def evaluate(model):
    from concurrent.futures import ProcessPoolExecutor
    from ct_eval import metrics, run_net
    rows = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for patient in SPLIT["test"]:
            x = load(patient, "low").float().clamp(0, 1).numpy()
            ref = load(patient, "full").float().clamp(0, 1).numpy()
            if SMOKE:
                x, ref = x[40:44], ref[40:44]
            for i, m in enumerate(pool.map(metrics, zip(run_net(model, x), ref), chunksize=4)):
                rows.append(dict(set=SET, fold=FOLD, patient=patient, method="Hand-chosen filter", slice=i, **m))
    pd.DataFrame(rows).to_csv(RESULTS / "per_slice_hand.csv", index=False)
    print(f"HAND COMPLETE {SET} {FOLD}", flush=True)


if __name__ == "__main__":
    if not (RESULTS / "per_slice_hand.csv").exists():
        evaluate(train())
