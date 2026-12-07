# Exposure correction pilot — 10 scenes (1, 10, 11, 13, 2, 3, 4, 5, 6, 7), 37 words

Reference (no degradation): word acc 97.3%, CER 0.5%

## OCR — each cell: word accuracy (%) / CER (%) / change vs untreated (pp)

| Method | Underexposed (-4 EV) | Overexposed (+4 EV) |
|---|---|---|
| Untreated input | 97.3 / 0.9 / +0.0 | 45.9 / 35.2 / +0.0 |
| CLAHE (clip 1, 8x8 tiles) | 97.3 / 0.5 / +0.0 | 48.6 / 34.3 / +2.7 |
| Fixed-strength blend (a = 0.75) | 97.3 / 0.5 / +0.0 | 48.6 / 34.3 / +2.7 |
| Brightness-adaptive CLAHE (a = 1, sigma = 3) | 97.3 / 0.5 / +0.0 | 48.6 / 32.9 / +2.7 |
| Pretrained ECM | 97.3 / 0.5 / +0.0 | 48.6 / 37.0 / +2.7 |

## Image quality (secondary) — PSNR (dB) / SSIM vs reference, full image

| Method | Underexposed (-4 EV) | Overexposed (+4 EV) |
|---|---|---|
| Untreated input | 8.3 / 0.381 | 6.8 / 0.631 |
| CLAHE (clip 1, 8x8 tiles) | 9.0 / 0.516 | 6.9 / 0.630 |
| Fixed-strength blend (a = 0.75) | 8.8 / 0.487 | 6.8 / 0.631 |
| Brightness-adaptive CLAHE (a = 1, sigma = 3) | 8.9 / 0.505 | 6.8 / 0.630 |
| Pretrained ECM | 18.7 / 0.814 | 14.1 / 0.727 |

## Development sweeps (scene-avg word acc %, mean over exposure conditions; selection metric)

CLAHE grid:

| clip \ tiles | 4x4 | 8x8 |
|---|---|---|
| 1 | 74.8 | 77.3 |
| 2 | 76.6 | 74.6 |
| 3 | 74.1 | 72.1 |

Blends (same CLAHE setting):

| a | fixed | adaptive sigma=3 | adaptive sigma=7 |
|---|---|---|---|
| 0.5 | 77.3 | 77.3 | 73.6 |
| 0.75 | 77.3 | 77.3 | 73.6 |
| 1 | 77.3 | 77.3 | 76.1 |

Per-condition breakdown of the selected methods (scene-avg word acc %):

| Method | Underexposed (-4 EV) | Overexposed (+4 EV) |
|---|---|---|
| Untreated input | 97.5 | 54.6 |
| CLAHE (clip 1, 8x8 tiles) | 97.5 | 57.1 |
| Fixed-strength blend (a = 0.75) | 97.5 | 57.1 |
| Brightness-adaptive CLAHE (a = 1, sigma = 3) | 97.5 | 57.1 |
| Pretrained ECM | 97.5 | 57.1 |

Exposure is simulated: sRGB -> linear, gain 2^EV, clip to [0,1], -> sRGB.
The brightness-adaptive modification targets underexposure; overexposure is a stress test.
Pilot uses the same scenes for parameter selection and reporting (development data only).
