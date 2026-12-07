# Learning from Failure for Low-Dose CT Image Restoration: code

Shared project for CS-878 Deep Learning and CS867 Computer Vision, Fall 2026.

## Contents
- `src/`: `ct_data.py` (preprocessing, split), `ct_model.py` (U-Net, NAFNet, noise, quality score, losses),
  `ct_train.py` (configurations A to D), `ct_eval.py` (metrics, BM3D, figures), `ct_extra.py` (follow-up
  experiments), `ct_report.py` (report tables and figure)
- `tools/prepare_aapm.py`: unpacks the challenge images
- `tools/get_ct.py`, `tools/tcia_series.json`: download the second patient set from The Cancer Imaging Archive
- `run_aapm.sh`: runs the whole study
- `results/ct`: measured results on the challenge patients; `results/ct_tcia`: on the second set

Patient images and trained weights are not included.

## Setup
Windows, Python 3.11, NVIDIA GPU (we used an RTX 4090; peak memory was under 10 GB).

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
    python -m venv .venv_iqa          (separate environment, used for NIQE)
    .venv_iqa\Scripts\pip install -r requirements-niqe.txt --extra-index-url https://download.pytorch.org/whl/cu124

ImageNet VGG-19 weights and the NIQE parameters are downloaded on first use.

## Data
From the AAPM repository (https://aapm.app.box.com/s/eaw4jddb53keg1bptavvvd1sf4x3pe9h), folder
Patient_Data / Training_Image_Data / 3mm B30, download `full_3mm.zip` and `quarter_3mm.zip` into
`downloads/aapm/`.

## Run (Git Bash)

    bash run_aapm.sh

Results are written to `results/ct`. Training uses fixed seeds (0, 1, 2); small numerical differences between
machines are expected.

## Second patient set (optional)
Copy `tools/tcia_series.json` to `downloads/ct/series.json` and run `python tools/get_ct.py <this folder>` with an
empty `data/ct`, then `src/ct_data.py`, `src/ct_train.py`, `src/ct_eval.py` and `src/ct_extra.py` as in
`run_aapm.sh`. Keep its results in `results/ct_tcia`. That run used BM3D noise levels up to 0.10, where its best
value (0.08) was inside the range.

## Report
`python src/ct_report.py <output folder>` (with `src` on `PYTHONPATH`) needs both result folders, the data and
the trained weights.
