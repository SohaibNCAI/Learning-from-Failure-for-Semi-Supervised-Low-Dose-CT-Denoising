"""CT preprocessing: DICOM -> Hounsfield units -> soft-tissue window, and the patient split."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "tools" / "torch"))

import numpy as np
import pydicom
import torch

CT = ROOT / "data" / "ct"
RESULTS = ROOT / "results" / "ct"
DEVICE = "cuda"
HU_LO, HU_HI = -160.0, 240.0
VAL_EVERY = 10   # every 10th slice of the unlabeled patients is kept aside for validation


def read_series(folder):
    slices = [pydicom.dcmread(f) for f in folder.glob("*.dcm")]
    slices.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    hu = np.stack([d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
                   for d in slices])
    return hu, np.array([float(d.ImagePositionPatient[2]) for d in slices]), slices[0]


def preprocess():
    patients = sorted(p.name for p in CT.iterdir() if p.is_dir())
    info = []
    for p in patients:
        out = CT / f"{p}.npz"
        full, zf, head = read_series(CT / p / "full")
        low, zl, _ = read_series(CT / p / "low")
        assert full.shape == low.shape and np.allclose(zf, zl, atol=0.01), f"{p}: full/low slices do not pair"
        # stored unclipped in window units: 0 = -160 HU, 1 = 240 HU
        np.savez(out, full=((full - HU_LO) / (HU_HI - HU_LO)).astype(np.float16),
                 low=((low - HU_LO) / (HU_HI - HU_LO)).astype(np.float16))
        body = (full > -300) & (full < 300)
        info.append(dict(patient=p, slices=len(full), shape=list(full.shape[1:]),
                         thickness_mm=float(head.SliceThickness), kernel=str(getattr(head, "ConvolutionKernel", "")),
                         noise_std_hu=float(np.std((low - full)[body]))))
        print(info[-1], flush=True)
    split = dict(labeled=patients[:3], unlabeled=patients[3:8], test=patients[8:10])
    (CT / "split.json").write_text(json.dumps(dict(split=split, info=info), indent=2))
    print(split)


def load(patient, key):
    return torch.from_numpy(np.load(CT / f"{patient}.npz")[key])


def get_split():
    return json.loads((CT / "split.json").read_text())["split"]


def labeled_full():
    """Clean full-dose slices of the labeled patients (their real low-dose images are never used)."""
    return torch.cat([load(p, "full") for p in get_split()["labeled"]]).to(DEVICE)


def unlabeled_low():
    """Low-dose slices of the unlabeled patients without the validation slices. No references."""
    out = []
    for p in get_split()["unlabeled"]:
        x = load(p, "low")
        out.append(x[[i for i in range(len(x)) if i % VAL_EVERY]])
    return torch.cat(out).clamp(0, 1).to(DEVICE)


def validation():
    lo, fu = [], []
    for p in get_split()["unlabeled"]:
        x, y = load(p, "low"), load(p, "full")
        lo.append(x[::VAL_EVERY]); fu.append(y[::VAL_EVERY])
    return torch.cat(lo).float().clamp(0, 1).to(DEVICE), torch.cat(fu).float().clamp(0, 1).to(DEVICE)


if __name__ == "__main__":
    preprocess()
