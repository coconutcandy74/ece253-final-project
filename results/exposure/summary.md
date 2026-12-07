# Exposure correction pilot — 11 scenes (100, 118, 151, 164, 175, 187, 213, 214, 222, 302, 323), 52 words

Reference (no degradation): word acc 98.1%, CER 0.3%

## OCR — each cell: word accuracy (%) / CER (%) / change vs untreated (pp)

| Method | Underexposed (-4 EV) | Overexposed (+4 EV) |
|---|---|---|
| Untreated input | 98.1 / 0.3 / +0.0 | 73.1 / 11.0 / +0.0 |
| CLAHE (clip 2, 8x8 tiles) | 96.2 / 0.7 / -1.9 | 78.8 / 10.4 / +5.8 |
| Fixed-strength blend (a = 1) | 96.2 / 0.7 / -1.9 | 78.8 / 10.4 / +5.8 |
| Brightness-adaptive CLAHE (a = 1, sigma = 3) | 96.2 / 0.7 / -1.9 | 76.9 / 10.7 / +3.8 |
| Pretrained ECM | 96.2 / 0.7 / -1.9 | 71.2 / 15.7 / -1.9 |

## Image quality (secondary) — PSNR (dB) / SSIM vs reference, full image

| Method | Underexposed (-4 EV) | Overexposed (+4 EV) |
|---|---|---|
| Untreated input | 8.9 / 0.317 | 6.6 / 0.491 |
| CLAHE (clip 2, 8x8 tiles) | 10.4 / 0.557 | 7.2 / 0.474 |
| Fixed-strength blend (a = 1) | 10.4 / 0.557 | 7.2 / 0.474 |
| Brightness-adaptive CLAHE (a = 1, sigma = 3) | 10.2 / 0.539 | 6.7 / 0.481 |
| Pretrained ECM | 20.5 / 0.776 | 15.6 / 0.641 |

## Development sweeps (scene-avg word acc %, mean over exposure conditions; selection metric)

CLAHE grid:

| clip \ tiles | 4x4 | 8x8 |
|---|---|---|
| 1 | 88.1 | 88.8 |
| 2 | 87.5 | 89.3 |
| 3 | 87.2 | 88.6 |

Blends (same CLAHE setting):

| a | fixed | adaptive sigma=3 | adaptive sigma=7 |
|---|---|---|---|
| 0.5 | 87.5 | 87.2 | 87.2 |
| 0.75 | 88.1 | 87.2 | 87.2 |
| 1 | 89.3 | 88.1 | 87.2 |

Per-condition breakdown of the selected methods (scene-avg word acc %):

| Method | Underexposed (-4 EV) | Overexposed (+4 EV) |
|---|---|---|
| Untreated input | 98.2 | 76.3 |
| CLAHE (clip 2, 8x8 tiles) | 96.4 | 82.2 |
| Fixed-strength blend (a = 1) | 96.4 | 82.2 |
| Brightness-adaptive CLAHE (a = 1, sigma = 3) | 96.4 | 79.9 |
| Pretrained ECM | 96.4 | 75.0 |

Exposure is simulated: sRGB -> linear, gain 2^EV, clip to [0,1], -> sRGB.
The brightness-adaptive modification targets underexposure; overexposure is a stress test.
Pilot uses the same scenes for parameter selection and reporting (development data only).
