# Learning from Failure for Semi-Supervised Low-Dose CT Denoising

Code, measured results and report for the Deep Learning course project (CS-878, Fall 2026).

We test whether the *Learning from Failure* method (Cap and Cham, arXiv:2610.02051), built to remove rain and
haze from photos, also denoises quarter-dose CT when only a few scans have a full-dose reference. We keep its
student-teacher loop (EMA teacher, per-slice databases of reliable and unreliable outputs, contrastive and
Fourier-phase losses), replace its natural-image quality score with a CT score (edge preservation x wavelet noise
level) and use a small residual U-Net (1.93 M parameters). We add two things:

1. **Estimated noise correlation**: the correlation of the synthetic training noise is estimated from adjacent
   slices of the *unlabeled* quarter-dose scans (`src/ct_novel.py`), instead of being chosen by hand.
2. **Adjacent-slice loss**: a Noise2Noise-style loss on unlabeled scans, where each slice predicts its
   neighbour, weighted down where the anatomy differs (`src/ct_adjacent.py`).

## Data
Two public sets, 20 patients, never mixed: the 2016 AAPM-Mayo Low Dose CT Grand Challenge (10 patients, 3 mm) and
Mayo liver scans from The Cancer Imaging Archive (10 patients, 5 mm). In each run one set's 10 patients are split
3 labeled (full dose + synthetic noise) / 5 unlabeled (quarter dose only) / 2 test. Stage 2 rotates the split 5
times per set so all 20 patients are tested once. Patient images and trained weights are **not** included.

## Contents
- `src/ct_data.py` preprocessing and split; `ct_model.py` U-Net, noise model, quality score, losses;
  `ct_train.py` configurations A to D; `ct_eval.py` metrics, BM3D, figures; `ct_extra.py` follow-up experiments
- `src/ct_novel.py`, `src/ct_adjacent.py` the two additions
- `src/ct_cv.py`, `src/ct_cv_hand.py`, `src/ct_cv_summary.py` the 20-patient rotation study, the hand-chosen
  noise filter baseline, and the paired tests (Wilcoxon signed-rank, Holm correction)
- `tools/prepare_aapm.py`, `tools/get_ct.py`, `tools/tcia_series.json` data preparation
- `run_aapm.sh` stage 1 on the challenge set
- `results/ct`, `results/ct_tcia` stage 1 and rotation outputs (tables, per-slice CSVs, logs);
  `results/cv_summary` the 20-patient summary and paired tests
- `report/` the report (PDF) and its figures

## Main results (20 patients, mean PSNR in dB, one seed per rotation)
Input 29.07; supervised, white noise 30.65; full Learning-from-Failure method 31.07 (+0.42 over supervised,
better on 20/20 patients); BM3D 32.41; hand-chosen noise filter 32.87; **estimated noise filter 33.04**;
real low/full pairs (upper reference) 33.60. Estimated beats BM3D by +0.64 dB (19/20 patients) and the hand-chosen
filter by +0.18 dB (15/20, p = 0.015; challenge set +0.39, second set -0.04, not significant on its own).
The adjacent-slice loss alone, with no full-dose data, reaches 31.78 dB; combined with the estimated filter it is
worse than the filter alone (32.70 vs 33.04).

Limitations: the phase loss did not help (-0.03 / -0.06 dB in stage 1); one hand-chosen filter width only; one
seed per rotation and rotations share training data, so p-values are optimistic; the estimator was developed
on the challenge set, partly on test patients of one rotation.

## Setup
Windows, Python 3.11, NVIDIA GPU (RTX 4090 used; peak memory under 10 GB).

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124

Stage 1: `bash run_aapm.sh`. Rotations: `CV_SET=main FOLD=0 python src/ct_cv.py` (folds 0 to 4, `CV_SET=tcia` for the
second set), then `src/ct_cv_hand.py`, then `python src/ct_cv_summary.py`.
