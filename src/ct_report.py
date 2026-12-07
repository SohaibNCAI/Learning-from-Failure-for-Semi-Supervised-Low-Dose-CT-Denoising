"""Builds the CV research report (HTML for the PDF, and DOCX). Table values are read from the result files.

python src/ct_report.py "<output folder>"
"""
import html
import json
import re
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Mm, Pt

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ct_data import RESULTS, get_split, load
from ct_eval import edges, grad, run_net

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
EXTRA = RESULTS / "extra"
J = lambda p: json.loads(p.read_text())


def table_frame(path):
    df = pd.read_csv(path, header=[0, 1], index_col=0)
    return df[df.index.notna()]


main_t, extra_t = table_frame(RESULTS / "tables" / "summary.csv"), table_frame(EXTRA / "summary.csv")
per_p = pd.read_csv(RESULTS / "tables" / "per_patient.csv")
check = J(EXTRA / "score_comparison.json")
split = J(RESULTS.parent.parent / "data" / "ct" / "split.json")

FMT = dict(psnr="{:.2f}", ssim="{:.4f}", rmse_hu="{:.2f}", edge_f="{:.4f}", grad_err_hu="{:.2f}")
HEAD = ["Method", "PSNR (dB)", "SSIM", "RMSE (HU)", "Edge F", "Gradient error (HU)"]


def row(t, key, label=None):
    cells = [label or key]
    for m, f in FMT.items():
        mean, std = float(t.loc[key, (m, "mean")]), float(t.loc[key, (m, "std")])
        cells.append(f.format(mean) + ("" if np.isnan(std) else " ± " + f.format(std)))
    return cells


MAIN_ROWS = [row(main_t, k, l) for k, l in [
    ("Low dose", "Low-dose input"), ("BM3D", "BM3D"), ("A supervised", "A: supervised only"),
    ("B +reliable", "B: A + reliable targets"), ("C +contrastive", "C: B + contrastive loss"),
    ("D full", "D: C + phase loss (full)"), ("NAFNet supervised", "NAFNet, A"), ("NAFNet full", "NAFNet, D")]]
EXTRA_ROWS = [row(main_t, "B +reliable", "B (planned, wavelet/edge score)"), row(extra_t, "B without selection", "B without any selection"),
              row(main_t, "C +contrastive", "C (planned, wavelet/edge score)"), row(extra_t, "C with NIQE", "C with NIQE score"),
              row(extra_t, "C with oracle selection", "C with PSNR-based selection*"),
              row(main_t, "D full", "D (planned, wavelet/edge score)"), row(extra_t, "D with NIQE", "D with NIQE score")]
NOISE_ROWS = [row(main_t, "BM3D"), row(main_t, "A supervised", "A: supervised, white noise"),
              row(extra_t, "Correlated noise, supervised", "Supervised, correlated noise"),
              row(extra_t, "Correlated noise + C", "Correlated noise, then C"),
              row(extra_t, "Supervised on real pairs", "Supervised, real pairs†")]

PP = per_p.set_index(["patient", "method"])
test = get_split()["test"]
PATIENT_HEAD = ["Method"] + [f"{p} {n}" for p in test for n in ("PSNR", "SSIM", "Edge F")]
PATIENT_ROWS = [[m] + [FMT[k].format(PP.loc[(p, m), k]) for p in test for k in ("psnr", "ssim", "edge_f")]
                for m in ["Low dose", "BM3D", "A supervised", "B +reliable", "C +contrastive", "D full", "NAFNet supervised", "NAFNet full"]]

names = {"input": "Low-dose input", "unet": "U-Net output (pre-trained)", "gauss0.7": "Gaussian blur, σ = 0.7",
         "gauss1.5": "Gaussian blur, σ = 1.5", "gauss3.0": "Gaussian blur, σ = 3.0"}
SCORE_HEAD = ["Candidate", "PSNR (dB)", "Wavelet/edge score", "1 / NIQE"]
SCORE_ROWS = [[names[c], f"{check['mean_psnr'][i]:.2f}", f"{check['wavelet_edge']['mean_score'][i]:.3f}",
               f"{check['niqe']['mean_score'][i]:.3f}"] for i, c in enumerate(check["candidates"])]
SCORE_ROWS += [["Mean per-slice Spearman correlation with PSNR", "", f"{check['wavelet_edge']['mean_spearman']:.2f}", f"{check['niqe']['mean_spearman']:.2f}"],
               ["Slices where it ranks U-Net output vs input as PSNR does", "", f"{check['wavelet_edge']['output_vs_input_agreement']:.0%}",
                f"{check['niqe']['output_vs_input_agreement']:.0%}"]]

info = {i["patient"]: i for i in split["info"]}
DATA_HEAD = ["Role", "Patients", "Slices", "Images used in training or testing"]
DATA_ROWS = []
for role, key, use in [("Labeled", "labeled", "Full-dose only; noise is added synthetically"),
                       ("Unlabeled", "unlabeled", "Low-dose only (1,115 slices); 126 further slices for validation"),
                       ("Test", "test", "Low-dose input, full-dose reference")]:
    ps = split["split"][key]
    DATA_ROWS.append([role, ", ".join(ps), str(sum(info[p]["slices"] for p in ps)), use])


# ---------------------------------------------------------------- figure
def figure(path, edge_path):
    methods = [("Low dose", None, None), ("BM3D", None, None), ("A: white noise", RESULTS, "A_s0"), ("D: full method", RESULTS, "D_s0"),
               ("Correlated noise", EXTRA, "x_corr_A_s0"), ("Real pairs", EXTRA, "x_real_s0"), ("Full dose", None, None)]
    import bm3d
    sigma = J(RESULTS / "tables" / "bm3d_sigma.json")["chosen"]
    rows, maps = [], []
    for patient in test:
        x = load(patient, "low").float().clamp(0, 1).numpy()
        ref = load(patient, "full").float().clamp(0, 1).numpy()
        k = int((0.35 if patient == test[0] else 0.65) * len(x))
        r = ref[k]
        ed = cv2.Canny(cv2.GaussianBlur(np.round(r * 255).astype(np.uint8), (0, 0), 1.0), 30, 90).astype(np.float32)
        e = cv2.boxFilter(ed, -1, (128, 128))
        e[:96], e[-96:], e[:, :96], e[:, -96:] = 0, 0, 0, 0
        y, c = np.unravel_index(e.argmax(), e.shape)
        ims = []
        for name, root, tag in methods:
            if name == "Low dose":
                o = x[k]
            elif name == "Full dose":
                o = r
            elif name == "BM3D":
                o = np.clip(bm3d.bm3d(x[k], sigma_psd=sigma), 0, 1)
            else:
                o = run_net(root / "models" / f"{tag}.pt", x[k:k + 1])[0]
            ims.append(o[y - 64:y + 64, c - 64:c + 64])
        rows.append((f"{patient}: zoom", ims, dict(cmap="gray", vmin=0, vmax=1)))
        rows.append((f"{patient}: difference", [i - ims[-1] for i in ims], dict(cmap="RdBu_r", vmin=-.25, vmax=.25)))
        maps.append((f"{patient}: Canny", [edges(i) for i in ims], dict(cmap="gray")))
        maps.append((f"{patient}: gradient", [grad(i.astype(np.float32)) for i in ims], dict(cmap="magma", vmin=0, vmax=.15)))
    for out_path, panel in ((path, rows), (edge_path, maps)):
        draw(out_path, panel, methods)


def draw(path, rows, methods):
    fig, ax = plt.subplots(len(rows), len(methods), figsize=(10.5, 6.2))
    for i, (title, ims, kw) in enumerate(rows):
        for j, im in enumerate(ims):
            ax[i, j].imshow(im, interpolation="nearest", **kw)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(methods[j][0], fontsize=9)
        ax[i, 0].set_ylabel(title, fontsize=9)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=220)
    plt.close(fig)


TCIA = RESULTS.parent / "ct_tcia"
t_main, t_extra = table_frame(TCIA / "tables" / "summary.csv"), table_frame(TCIA / "extra" / "summary.csv")
REP_HEAD = ["Method", "Challenge: PSNR", "SSIM", "Edge F", "Second set: PSNR", "SSIM", "Edge F"]
REP_ROWS = []
for src, key, label in [("m", "Low dose", "Low-dose input"), ("m", "BM3D", "BM3D"), ("m", "A supervised", "A: supervised only"),
                        ("m", "B +reliable", "B"), ("m", "C +contrastive", "C"), ("m", "D full", "D (full method)"),
                        ("e", "Correlated noise, supervised", "Supervised, correlated noise"),
                        ("e", "Supervised on real pairs", "Supervised, real pairs")]:
    cells = [label]
    for t in ((main_t if src == "m" else extra_t), (t_main if src == "m" else t_extra)):
        cells += [FMT[k].format(float(t.loc[key, (k, "mean")])) for k in ("psnr", "ssim", "edge_f")]
    REP_ROWS.append(cells)

FIG, FIG2 = OUT / "figure_comparison.png", OUT / "figure_edges.png"
figure(FIG, FIG2)

# ---------------------------------------------------------------- text
TITLE = "Learning from Failure for Low-Dose CT Image Restoration"
META = ["Sohaib Aamir (Reg. No. 538108) | Abdul Rafeh (Reg. No. 450126) | Mahmood Ul Hassan (Reg. No. 624084)",
        "School of Electrical Engineering and Computer Science, NUST Islamabad",
        "CS867 Computer Vision, Fall 2026 | Instructor: Dr. Jameel Malik, Associate Professor, SEECS",
        "Research report"]

C = []   # content blocks
H = lambda t: C.append(("h", t))
S = lambda t: C.append(("s", t))
P = lambda t: C.append(("p", t))
T = lambda cap, head, rows, widths, note="": C.append(("t", cap, head, rows, widths, note))

H("Abstract")
P("We study whether a restoration network can learn from its own unreliable outputs to denoise low-dose CT. We adapt a simplified version of a "
  "semi-supervised method for adverse-weather removal [1] to grayscale CT, using the ten training patients of the 2016 AAPM-Mayo Low Dose CT Grand "
  "Challenge: synthetic pairs from three patients, unpaired quarter-dose slices from five and two held-out test patients. The full method improves on "
  "the supervised baseline in PSNR (30.09 against 29.75 dB), SSIM and edge F-score, which meets our stated target, but the gain is small, the Fourier "
  "phase loss slightly reduces it, and classical BM3D is better than every network trained this way (31.64 dB). Our no-reference quality score tracks "
  "PSNR poorly. Follow-up experiments indicate that the main limit is the white synthetic noise: spatially correlated noise raises the supervised "
  "network to 32.12 dB, while selecting pseudo targets with the full-dose reference adds only 0.04 dB to the contrastive configuration. A first run "
  "on ten other patients from a public Mayo collection shows the same main pattern.")

H("1. Introduction")
P("Lowering the radiation dose of a CT scan raises noise and streak artifacts, which blur edges and can hide small structures. Supervised denoisers "
  "need paired low-dose and full-dose images, which are rarely available in practice. Cap and Cham [1] propose a teacher–student scheme in which good "
  "teacher outputs become positive examples, failed outputs become negative examples, and the Fourier phase constrains structure. It was designed for "
  "rain, haze and snow in outdoor photographs. Our question is the one set in the proposal: can a restoration model learn from its own failed outputs "
  "and recover a cleaner CT image without losing structure? Our target was higher PSNR, SSIM and edge F-score than the supervised baseline on the test "
  "patients.")

H("2. Data")
P("We use the ten training patients of the 2016 AAPM-Mayo Low Dose CT Grand Challenge [10], contrast-enhanced abdominal scans distributed through the "
  "AAPM data repository: 3 mm slices, B30 kernel, full dose and quarter dose. The quarter-dose images were simulated by the data providers by inserting "
  "noise into the projection data. The patients are split in order of identifier, giving 2,378 paired 512×512 slices in total.")
T("Table 1. Patient split.", DATA_HEAD, DATA_ROWS, (22, 50, 16, 82))
P("Slices are converted to Hounsfield units and mapped from the soft-tissue window [−160, 240] HU to [0, 1]. Quarter-dose images of the labeled patients "
  "are not used in the planned experiments. Every tenth slice of each unlabeled patient is held out for validation, and the full-dose images of those "
  "126 slices are used only to check the quality score and to choose settings. No setting was chosen using the test patients' reference images.")

H("3. Method")
S("3.1 Networks and synthetic pairs")
P("The main restoration network is a small residual U-Net [2] with 1.93 million parameters. As an additional comparison with a more recent backbone we "
  "use a small NAFNet [14] with 2.65 million parameters. Synthetic inputs are made from labeled full-dose patches x by adding zero-mean white Gaussian "
  "noise with variance σ² + a·x, a Gaussian approximation of Poisson–Gaussian noise, with σ drawn from [0.02, 0.08] and a from [0.001, 0.008].")
S("3.2 Teacher, student and image databases")
P("The teacher is an exponential moving average (decay 0.999) of the student [3]. Following Algorithm 1 of [1], each unlabeled slice has a reliable and "
  "an unreliable entry. Every 1,000 iterations the teacher output becomes the reliable entry if its quality score exceeds the scores of the input, the "
  "student output and the stored reliable image; otherwise it may replace the unreliable entry if it scores higher than the entry stored there.")
S("3.3 Quality score")
P("In place of the natural-image quality model of [1], the score is the product of an edge term, the correlation between smoothed Sobel gradient "
  "magnitudes of output and input, and a noise term exp(−σ̂/0.05), where σ̂ is the noise level estimated from the median absolute value of the finest "
  "diagonal Haar coefficients [4].")
S("3.4 Losses")
P("The supervised term is the L1 distance on synthetic pairs. The unsupervised terms, weighted by 0.2, are an L1 distance to the reliable image and, "
  "from configuration C, the contrastive loss of Eq. 4 in [1] on five layers of an ImageNet VGG-19 [6], which pulls the student output toward the "
  "reliable image and away from the unreliable image and the noisy input. Configuration D adds a phase-consistency loss [7] with weight β: the L1 "
  "distance between unit-magnitude Fourier spectra, taken to the reliable image with weight w = z_r / (z_x + z_r) and to the input with 1 − w, where "
  "z_r and z_x are their quality scores. The poorer the input scores, the more the output follows the reliable image.")

S("3.5 Differences from the base method")
P("The database update rule, the appearance and contrastive losses and the adaptive phase weight follow [1]. The remaining choices differ, mainly "
  "because of the task and the compute available, so our results are not a reproduction of that paper.")
T("Table 2. Main differences between [1] and this work.", ["Item", "Base method [1]", "This work"], [
    ["Task and images", "Adverse-weather removal, natural photographs", "Low-dose denoising, grayscale CT"],
    ["Restoration network", "MSBDN backbone", "Small U-Net; small NAFNet for comparison"],
    ["Quality score", "RALI, a learned no-reference metric", "Wavelet noise and edge term; NIQE as a follow-up"],
    ["Training", "200 epochs, 8 labeled + 8 unlabeled images, Adam 2×10⁻⁵, two H100 GPUs",
     "10,000 + 15,000 iterations, 4 + 4 patches, Adam 2×10⁻⁴, one RTX 4090"],
    ["Loss weights", "α = β = 0.2", "α = 0.2; β = 0.01, chosen on validation"],
    ["Database update", "Applied batch by batch", "All unlabeled slices every 1,000 iterations"],
    ["Phase term", "L1 distance between phase spectra", "L1 distance between unit-magnitude Fourier spectra"],
], (36, 66, 72))

H("4. Experimental setup")
P("A, supervised only; B, A plus reliable targets; C, B plus the contrastive loss; D, C plus the phase loss. All four start from the same supervised "
  "checkpoint (10,000 iterations) and run 15,000 further iterations with Adam (learning rate 2×10⁻⁴), gradient clipping and batches of four 128×128 "
  "synthetic patches, plus four unlabeled patches in B–D. We evaluate the teacher weights. β was chosen from {0.2, 0.05, 0.01} on the validation slices "
  "with seed 0; validation PSNR was 28.66, 28.74 and 28.81 dB, so 0.01 was used instead of the 0.2 of [1]. Learned methods are run with three seeds, and ± denotes the standard "
  "deviation across seeds. BM3D [9] uses the noise level with the best validation PSNR (0.12). Our first range of levels ended at 0.10, which was the "
  "best value, so we extended it. Training used one RTX 4090; peak GPU memory was about 4.1 GB for A, 6.7 GB for D and 8.9 GB for NAFNet D.")
P("Metrics are computed per 512×512 slice in the windowed range and averaged over the 455 test slices: PSNR, SSIM [11] with an 11×11 Gaussian window, "
  "RMSE in HU, an edge F-score between Canny [8] maps (Gaussian σ = 1, thresholds 30 and 90, one-pixel tolerance), and the mean absolute difference of "
  "gradient magnitudes. Background pixels are included, so absolute PSNR and SSIM depend on this choice.")

H("5. Results")
T("Table 3. Planned experiments on the two test patients.", HEAD, MAIN_ROWS, (46, 27, 27, 25, 27, 22))
P("Target. D improves on A by 0.33 dB PSNR, 0.0043 SSIM and 0.0029 edge F-score, with a positive difference for each of the three seeds. Averaged over "
  "seeds, the difference is positive on all 455 test slices in PSNR and SSIM and on 97% of them in edge F-score. The target is therefore met, by a small "
  "margin.")
P("Ablation. Reliable targets add 0.26 dB (B against A) and the contrastive loss a further 0.10 dB (C against B). The phase loss removes 0.03 dB (D "
  "against C) and lowers SSIM and edge F-score slightly; the validation search moved β to the smallest value offered, which points the same way. The "
  "signs of these three differences are the same for every seed. C, not the full method, is our best learned configuration among those planned.")
P("Classical baseline. BM3D is 1.53 dB better than C and has a clearly higher edge F-score. NAFNet trained only on synthetic pairs is worse than the "
  "U-Net (29.37 against 29.75 dB). The full method raises it by 0.30 dB, which still leaves it below the supervised U-Net.")
T("Table 4. Planned experiments per test patient (means over seeds).", PATIENT_HEAD, PATIENT_ROWS, (38, 23, 23, 23, 23, 23, 23))
P("The ordering A < B < D < C < BM3D in PSNR holds for both patients.")
C.append(("f", FIG, "Figure 1. Zoomed regions and differences from the full-dose image (one slice per test patient, seed 0). Red and blue mark "
          "positive and negative errors."))
P("In the zoomed regions, the networks trained on white noise leave much of the grain of the quarter-dose input. BM3D removes more of it and also "
  "smooths fine soft-tissue texture that is present in the full-dose image, so its higher scores should not be read as proof that it preserves anatomy "
  "better. The networks trained with correlated noise or on real pairs (Section 6) also look smoother than the full-dose image. We did not have a "
  "radiologist assess the images.")
C.append(("f", FIG2, "Figure 2. Canny edge maps and gradient magnitudes of the same regions."))
P("The edge and gradient maps show the same trade-off. The input and the networks trained on white noise produce many short edges that are absent from "
  "the full-dose maps. BM3D removes most of these but also loses some weaker structures that the full-dose image contains.")
S("5.1 Does the quality score work?")
T("Table 5. Quality scores compared with PSNR on the 126 validation slices (higher score = judged better).", SCORE_HEAD, SCORE_ROWS, (82, 24, 36, 28))
P("The wavelet/edge score fails as a general quality measure. It rates a blur with σ = 1.5 above the U-Net output although the blurred image is more "
  "than 3 dB worse, because blurring lowers the wavelet noise estimate while smoothed gradients stay correlated with the input. It does rank the U-Net "
  "output above the noisy input on every slice, which is closer to the comparison made while filling the databases. NIQE [5], the fallback named in the "
  "proposal, correlates better across all candidates but agrees with PSNR on only a quarter of the slices for that comparison. Neither is a reliable "
  "stand-in for a reference.")

H("6. Follow-up experiments")
P("These experiments were not in the proposal. We designed them after seeing the results of the first run (Section 7), to explain them, and then applied "
  "them to the challenge patients with unchanged settings. They should be read as diagnosis.")
S("6.1 How much does selection matter?")
T("Table 6. Effect of how reliable targets are selected (U-Net, three seeds).", HEAD, EXTRA_ROWS, (46, 27, 27, 25, 27, 22),
  "*The reliable image is chosen by PSNR against the full-dose slice among the same candidates. It uses references the method is not allowed to have.")
P("Without any selection (the reliable target is simply the current teacher output) B loses only 0.04 dB against B with our score. Selecting by PSNR "
  "against the reference improves C by 0.04 dB. With NIQE, C and D gain 0.09 and 0.07 dB on average, but NIQE accepted a reliable image for only about "
  "a quarter of the unlabeled slices, and for C the sign of the gain differs between seeds. All these effects are small beside the 1.44 dB between the "
  "best of these runs and BM3D.")
S("6.2 How much does the synthetic noise matter?")
T("Table 7. Effect of the training noise (U-Net, three seeds).", HEAD, NOISE_ROWS, (46, 27, 27, 25, 27, 22),
  "†Real pairs: supervised on the quarter-dose and full-dose images of the three labeled patients, 25,000 iterations. It shows what paired data would give.")
P("We replaced the white noise with noise of the same signal-dependent variance passed through a Gaussian filter (σ = 0.7 pixel), keeping everything "
  "else. The supervised network rises from 29.75 to 32.12 dB, 0.48 dB above BM3D, and closes about 74% of the gap between A and training on real pairs "
  "(32.96 dB). In edge F-score it equals BM3D (0.8430 against 0.8433), and training on real pairs is the best on this measure. Adding configuration C on "
  "top of the better pre-training raises PSNR by 0.17 dB but lowers SSIM and edge F-score.")

H("7. Replication on a second set of patients")
P("Before we obtained the challenge repository, we ran the same code, split rule and settings on ten other liver patients from the Mayo collection on "
  "The Cancer Imaging Archive [12], [13] (5 mm slices; 3 labeled, 5 unlabeled, 2 test patients, 419 test slices). According to the case mapping in the "
  "AAPM repository, none of them is one of the ten training patients used above.")
T("Table 8. Main results on both patient sets (means over seeds).", REP_HEAD, REP_ROWS, (56, 20, 20, 20, 20, 20, 20))
P("On both sets D beats A, C beats D, BM3D beats every network trained with white noise, and correlated noise beats BM3D in PSNR and SSIM. Selection "
  "effects differ in detail: on the second set, B with our score matched B without selection, and NIQE improved C about as much as PSNR-based selection "
  "(0.08 and 0.09 dB). Absolute values are not comparable between the sets, because slice thickness and noise level differ.")

H("8. Discussion and limitations")
P("Learning from unreliable outputs helped consistently but modestly. Its pseudo targets come from a teacher that is a slowly averaged copy of a "
  "student pre-trained on noise unlike that of the test images, so the targets inherit the same weakness; this is our interpretation of why better "
  "selection gains so little. Validation PSNR during supervised pre-training with white noise peaked early and then declined (29.24 dB at 2,500 "
  "iterations, 28.71 dB at 10,000 for seed 0), consistent with the network specialising to the synthetic noise. We kept the planned schedule. For "
  "this task, effort on a realistic noise model paid off far more than effort on the semi-supervised losses.")
P("Limitations. Each run tests only two patients, from one institution, one body region and scanners of one vendor, so the figures do not establish "
  "general performance. Our split differs from the leave-one-patient-out or single-test-patient protocols common in the literature, so our numbers should "
  "not be compared directly with published ones. Our method is a simplified version of [1]. Networks are 2D and small. BM3D's noise level and β were "
  "chosen with a few reference slices, which a setting without any full-dose data would not provide. PSNR, SSIM and edge scores do not measure "
  "diagnostic value.")

H("9. Conclusion")
P("The full method met our target over the supervised baseline, with reliable targets as its largest single addition. The phase loss did not help, the "
  "proposed quality score was unreliable, and BM3D remained stronger until the synthetic noise was made spatially correlated. The next steps we would "
  "take are a noise model estimated from the unlabeled low-dose scans, a quality measure validated before use, and a larger test set.")

REFS = [
    "Cap Dang Xuan Kiet and T.-J. Cham, “Learning from failure: Leveraging unreliable predictions in semi-supervised real-world adverse weather removal,” arXiv:2610.02051, 2026 (preprint).",
    "O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in Proc. MICCAI, 2015, pp. 234–241.",
    "A. Tarvainen and H. Valpola, “Mean teachers are better role models,” in Proc. NeurIPS, 2017.",
    "D. L. Donoho and I. M. Johnstone, “Ideal spatial adaptation by wavelet shrinkage,” Biometrika, vol. 81, no. 3, pp. 425–455, 1994.",
    "A. Mittal, R. Soundararajan, and A. C. Bovik, “Making a ‘completely blind’ image quality analyzer,” IEEE Signal Process. Lett., vol. 20, no. 3, pp. 209–212, 2013.",
    "K. Simonyan and A. Zisserman, “Very deep convolutional networks for large-scale image recognition,” in Proc. ICLR, 2015.",
    "A. V. Oppenheim and J. S. Lim, “The importance of phase in signals,” Proc. IEEE, vol. 69, no. 5, pp. 529–541, 1981.",
    "J. Canny, “A computational approach to edge detection,” IEEE Trans. Pattern Anal. Mach. Intell., vol. PAMI-8, no. 6, pp. 679–698, 1986.",
    "K. Dabov, A. Foi, V. Katkovnik, and K. Egiazarian, “Image denoising by sparse 3-D transform-domain collaborative filtering,” IEEE Trans. Image Process., vol. 16, no. 8, pp. 2080–2095, 2007.",
    "C. H. McCollough et al., “Low-dose CT for the detection and classification of metastatic liver lesions: Results of the 2016 Low Dose CT Grand Challenge,” Med. Phys., vol. 44, no. 10, pp. e339–e352, 2017. doi: 10.1002/mp.12345. Data: https://aapm.app.box.com/s/eaw4jddb53keg1bptavvvd1sf4x3pe9h.",
    "Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, “Image quality assessment: From error visibility to structural similarity,” IEEE Trans. Image Process., vol. 13, no. 4, pp. 600–612, 2004.",
    "T. R. Moen et al., “Low-dose CT image and projection dataset,” Med. Phys., vol. 48, no. 2, pp. 902–911, 2021. doi: 10.1002/mp.14594.",
    "C. McCollough, B. Chen, D. Holmes III, X. Duan, Z. Yu, L. Yu, S. Leng, and J. Fletcher, “Low Dose CT Image and Projection Data (LDCT-and-Projection-data) (Version 8)” [dataset], The Cancer Imaging Archive, 2020. doi: 10.7937/9npb-2637.",
    "L. Chen, X. Chu, X. Zhang, and J. Sun, “Simple baselines for image restoration,” in Proc. ECCV, 2022, pp. 17–33.",
]
ACK = ("Data acknowledgement: we thank the Mayo Clinic (Dr. C. McCollough) and the American Association of Physicists in Medicine for the CT data, "
       "supported by grants EB017095 and EB017185 from the National Institute of Biomedical Imaging and Bioengineering. The second patient set was "
       "provided through The Cancer Imaging Archive.")


# ---------------------------------------------------------------- writers
def build_html(path):
    e = lambda s: html.escape(str(s), quote=False)
    b = [f"<h1>{e(TITLE)}</h1><div class='meta'>{'<br>'.join(map(e, META))}</div>"]
    for item in C:
        k = item[0]
        if k == "h":
            b.append(f"<h2>{e(item[1])}</h2>")
        elif k == "s":
            b.append(f"<h3>{e(item[1])}</h3>")
        elif k == "p":
            b.append(f"<p>{e(item[1])}</p>")
        elif k == "t":
            _, cap, head, rows, widths, note = item
            total = sum(widths)
            cols = "".join(f"<col style='width:{100 * w / total:.1f}%'>" for w in widths)
            b.append(f"<div class='block'><div class='cap'>{e(cap)}</div><table><colgroup>{cols}</colgroup><thead><tr>"
                     + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr></thead><tbody>"
                     + "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in rows)
                     + "</tbody></table>" + (f"<div class='note'>{e(note)}</div>" if note else "") + "</div>")
        else:
            b.append(f"<div class='block'><img src='{item[1].name}'><div class='note'>{e(item[2])}</div></div>")
    b.append("<h2>References</h2><ol class='refs'>" + "".join(f"<li><span>[{i}]</span><div>{e(r)}</div></li>" for i, r in enumerate(REFS, 1))
             + f"</ol><p class='note'>{e(ACK)}</p>")
    css = """@page{size:A4;margin:15mm 17mm;@bottom-center{content:counter(page);font-size:9pt}}
body{font-family:'Times New Roman',serif;font-size:10.6pt;line-height:1.22;margin:0}
h1{font-size:15pt;text-align:center;margin:0 0 6pt}.meta{text-align:center;margin-bottom:8pt;font-size:10pt}
h2{font-size:12pt;margin:9pt 0 4pt;break-after:avoid}h3{font-size:11pt;margin:6pt 0 3pt;break-after:avoid;font-style:italic}
p{text-align:justify;margin:0 0 5pt;hyphens:auto}.block{break-inside:avoid;margin:3pt 0 7pt}
table{border-collapse:collapse;width:100%;font-size:8.4pt;line-height:1.18}
th,td{border:0.6pt solid #444;padding:2.5pt 3pt;vertical-align:top;text-align:left}th{background:#e8e8e8}
.cap{font-size:9.5pt;font-weight:bold;margin-bottom:3pt}.note{font-size:8.8pt;margin-top:3pt}img{width:86%;display:block;margin:0 auto}
.refs{list-style:none;padding:0;font-size:9.2pt}.refs li{display:flex;margin-bottom:2pt;break-inside:avoid}.refs span{flex:0 0 24pt}"""
    path.write_text(f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{e(TITLE)}</title><style>{css}</style></head><body>{''.join(b)}</body></html>", encoding="utf-8")


def build_docx(path):
    d = Document()
    s = d.sections[0]
    s.page_height, s.page_width = Mm(297), Mm(210)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Mm(18)
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Times New Roman", Pt(10.8)
    d.styles["Normal"].paragraph_format.space_after = Pt(5)
    for name, size in (("Heading 1", 12), ("Heading 2", 11), ("Title", 15)):
        st = d.styles[name]
        st.font.name, st.font.size = "Times New Roman", Pt(size)
        st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Times New Roman")

    def para(text, size=None, bold=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=None):
        q = d.add_paragraph()
        r = q.add_run(text)
        r.bold = bold
        if size:
            r.font.size = Pt(size)
        q.alignment = align
        if after is not None:
            q.paragraph_format.space_after = Pt(after)
        return q

    d.add_heading(TITLE, 0).alignment = WD_ALIGN_PARAGRAPH.CENTER
    for m in META:
        para(m, 10, align=WD_ALIGN_PARAGRAPH.CENTER, after=0)
    for item in C:
        k = item[0]
        if k in "hs":
            d.add_heading(item[1], 1 if k == "h" else 2)
        elif k == "p":
            para(item[1])
        elif k == "t":
            _, cap, head, rows, widths, note = item
            para(cap, 9.5, True, WD_ALIGN_PARAGRAPH.LEFT, 3).paragraph_format.keep_with_next = True
            t = d.add_table(rows=1, cols=len(head))
            t.style = "Table Grid"
            scale = 174 / sum(widths)
            for i, r in enumerate([head] + rows):
                cells = t.rows[0].cells if i == 0 else t.add_row().cells
                for c, v, w in zip(cells, r, widths):
                    c.width = Mm(w * scale)
                    c.text = v
                    q = c.paragraphs[0]
                    q.paragraph_format.space_after = Pt(0)
                    for run in q.runs:
                        run.font.size, run.bold = Pt(8), i == 0
            t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            para(note, 8.8, after=4)
        else:
            d.add_picture(str(item[1]), width=Mm(174))
            para(item[2], 8.8)
    d.add_heading("References", 1)
    for i, r in enumerate(REFS, 1):
        para(f"[{i}] {r}", 9.2, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
    para(ACK, 8.8)
    d.save(path)


build_html(OUT / "CV_research_report.html")
build_docx(OUT / "CV_research_report.docx")
text = " ".join(i[1] for i in C if i[0] == "p") + " ".join(" ".join(i[2]) for i in C if i[0] == "t")
cited = set()
for g in re.findall(r"\[(\d+)\]", text):
    cited.add(int(g))
print("uncited references:", sorted(set(range(1, len(REFS) + 1)) - cited))
