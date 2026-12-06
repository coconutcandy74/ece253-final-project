# Exposure Correction and Motion Deblurring for Robust Scene Text Recognition

**ECE 253 Final Project | UC San Diego | Team Phainon**

Zhuoting Yang and Linglin Shuai

## Overview
We evaluate whether restoring degraded images improves downstream scene text recognition. The pipeline restores full images, extracts identical annotated word crops, and evaluates them using a fixed Tesseract 5 OCR configuration.

## Dataset and protocol
- 21 scenes: 11 ICDAR 2013 images (52 eligible words) and 10 personally collected images (37 words).
- 89 eligible words, 515 characters; 16 development scenes and 5 evaluation scenes.
- Synthetic exposure: -4/+4 EV, with linear-light scaling and clipping.
- Linear motion blur: 5, 9 and 15 pixels; deterministic seed 253.
- Metrics: exact case-sensitive word accuracy, CER, PSNR, SSIM, runtime.

## Methods
Exposure: CLAHE, fixed blend, brightness-adaptive CLAHE, and pretrained ECM.
Motion blur: known-kernel Wiener (K=0.01), reflective padding, padding plus border taper, and pretrained MPRNet.
Combined: conventional, modified, and deep-learning pairs in both orders, with untreated and single-stage controls.

## Results
Word accuracy (%) across all 89 eligible words:

### Exposure only
| Method | -4 EV | +4 EV |
|---|---:|---:|
| Untreated | 96.6 | 60.7 |
| CLAHE | 95.5 | 65.2 |
| Fixed blend | 95.5 | 65.2 |
| Adaptive CLAHE | 95.5 | 64.0 |
| ECM | 95.5 | 60.7 |

### Motion blur only
| Method | 5 px | 9 px | 15 px |
|---|---:|---:|---:|
| Untreated | 97.75 | 84.27 | 59.55 |
| Wiener | 97.75 | 97.75 | 93.26 |
| Wiener + padding | 97.75 | 97.75 | 95.51 |
| Wiener + padding + taper | 97.75 | 97.75 | 94.38 |
| MPRNet | 97.75 | 96.63 | 94.38 |

### Combined artifacts (15 px blur)
| Method | -4 EV | +4 EV |
|---|---:|---:|
| Untreated | 57.30 | 35.96 |
| Modified Wiener only | 95.51 | 57.30 |
| MPRNet only | 96.63 | 57.30 |
| CLAHE → Wiener | 91.01 | 55.06 |
| Wiener → CLAHE | 93.26 | 57.30 |
| Adaptive CLAHE → Modified Wiener | 93.26 | 59.55 |
| Modified Wiener → Adaptive CLAHE | 93.26 | 57.30 |
| ECM → MPRNet | 76.40 | 46.07 |
| MPRNet → ECM | 95.51 | 61.80 |

Deblurring substantially improves severe-blur OCR. For the learned pair, deblurring first performs better at 9 and 15 px. Higher image fidelity does not necessarily improve OCR.

## Reproduction
Use Google Colab with a CUDA GPU (Tesla T4 in our experiments), Tesseract 5 and Python dependencies in requirements.txt. The notebooks contain model setup and inference instructions.

1. Obtain authorized copies of the reference datasets and pretrained checkpoints.
2. Prepare a Drive project directory containing Dataset/, Personal_dataset/, checkpoints/, and copies of the notebooks. Images and ground truth must be paired by filename (e.g., 151.jpg and gt_151.txt). Ground-truth lines contain x1 y1 x2 y2 "word".
3. Set the notebook PROJECT paths to your Drive folder. Preserve the exposure notebook filenames because the main notebook extracts exposure code from them.
4. Run the two exposure notebooks for exposure-only experiments, and ECE253_restoration_final.ipynb in order for blur and combined experiments. The standalone scripts are extracted from notebook code cells.
5. For pretrained weights and upstream dependencies, consult [MPRNet](https://github.com/swz30/MPRNet) and [ExposureCorrection](https://github.com/yamand16/ExposureCorrection). Required checkpoint names: model_deblurring.pth and 100_net_G.pth.

## Limitations
The dataset is small and degradations are synthetic. Wiener receives the ground-truth PSF, unlike MPRNet. Exposure settings were selected on scenes also used for reporting; the five-scene subset is not strictly independent for combined evaluation. Deep-model runtime includes startup and I/O, while traditional timing measures processing. Fine-grained combined ablations were not completed.

## Repository contents
- notebooks/: final experiment notebooks (execution outputs and personal execution metadata removed).
- scripts/: reusable restoration and evaluation code.
- results/: exported experiment tables and protocols.
- docs/: revised project proposal.

Slides, obsolete pilots, raw images, third-party weights and bulk derived images are excluded. Obtain authorized data and model copies separately. Third-party materials remain subject to their original terms.
