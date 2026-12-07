# Exposure Correction and Motion Deblurring for Robust Scene Text Recognition

**ECE 253 Final Project | UC San Diego | Team Phainon**

Zhuoting Yang and Linglin Shuai

## Overview

We evaluate whether restoring degraded images improves downstream scene text recognition. Full images are restored before identical annotated word crops are evaluated with fixed Tesseract 5. Restoration models use pretrained checkpoints without training or fine-tuning.

## Dataset and protocol

- 21 reference scenes: 11 ICDAR scenes (52 eligible words) and 10 personally collected scenes (37 eligible words); 89 eligible words and 515 reference characters in total.
- Images are downscaled, if needed, to a maximum dimension of 1024 pixels. Eligible words contain English letters and digits, with a minimum height of 10 pixels after resizing.
- Synthetic exposure on both data sources: sRGB-to-linear conversion, gains of 2^-4 and 2^4, clipping, and conversion back to sRGB. Personal images are self-captured references, not real bracketed exposure pairs.
- Linear motion blur: 5, 9, and 15 pixels. Seed 253 and a scene/length hash determine reproducible PSF angles.
- Motion blur uses 16 development scenes (11 public and 5 personal) and 5 other personal evaluation scenes containing 14 words. See [dataset_split.json](results/motion_blur/dataset_split.json).
- Exposure settings are selected and reported on the same scenes, separately by data source. Combined experiments reuse the blur partition, but exposure selection has already used those scenes; the combined subset is not a strictly independent test.
- Primary metrics: case-sensitive exact word accuracy and pooled CER. Secondary metrics: PSNR, SSIM, and runtime. Word accuracy pools correct words; CER pools edits and reference characters. Scene averages are identified separately.

The implemented exploratory protocol differs from the proposal/update plan in scene counts, partition sizes, exposure severity, and synthetic exposure for personal images. Results describe these implemented conditions rather than a fully held-out camera-exposure study.

## Methods

- Exposure: luminance CLAHE, fixed-strength blending, brightness-adaptive CLAHE, and pretrained ECM.
- Motion blur: known-kernel Wiener (K=0.01), reflective padding, padding plus border taper, and pretrained MPRNet. Same-K and individually tuned variants are retained in the result files.
- Combined: conventional, modified, and learned pairs in both orders, with untreated and single-stage controls. Degradations are generated exposure first, then blur. Modified Wiener means padding plus taper.

## Results

### Exposure only

Each cell is **word accuracy (%) / CER (%)**, recomputed from the archived word-level predictions. Public results use 52 words; personal results use 37 words. [Public summary](results/exposure/summary.md), [personal summary](results/exposure_personal/summary.md), and [score counts](results/exposure_summary.csv) provide the supporting records.

| Method | Public -4 EV | Public +4 EV | Personal -4 EV | Personal +4 EV |
|---|---:|---:|---:|---:|
| Untreated | 98.1 / 0.3 | 73.1 / 11.0 | 97.3 / 0.9 | 45.9 / 35.2 |
| CLAHE | 96.2 / 0.7 | 78.8 / 10.4 | 97.3 / 0.5 | 48.6 / 34.3 |
| Fixed blend | 96.2 / 0.7 | 78.8 / 10.4 | 97.3 / 0.5 | 48.6 / 34.3 |
| Adaptive CLAHE | 96.2 / 0.7 | 76.9 / 10.7 | 97.3 / 0.5 | 48.6 / 32.9 |
| ECM | N/A | N/A | 97.3 / 0.5 | 48.6 / 37.0 |

All 16 exposure files are archived. The public export contains no `ecm` accuracy rows, so its ECM scores are **N/A (not archived), not zero**. Personal ECM has 37 matched words per EV condition. ECM timing records are available for both sources; timing measurements do not replace missing accuracy records.

Pooled results below use all 89 words and 515 reference characters for each available method, retaining the separately selected public/personal settings. A pooled ECM score is omitted because the public predictions are absent.

| Method | -4 EV: accuracy / CER | +4 EV: accuracy / CER |
|---|---:|---:|
| Untreated | 97.8 / 0.6 | 61.8 / 21.2 |
| CLAHE | 96.6 / 0.6 | 66.3 / 20.4 |
| Fixed blend | 96.6 / 0.6 | 66.3 / 20.4 |
| Adaptive CLAHE | 96.6 / 0.6 | 65.2 / 20.0 |
| ECM | N/A | N/A |

At +4 EV, pooled accuracy rises from 61.8% untreated to 66.3% with CLAHE or fixed blending, and 65.2% with adaptive CLAHE. At -4 EV, these restorations slightly reduce accuracy. On personal images, ECM raises +4 EV accuracy from 45.9% to 48.6%, while CER increases from 35.2% to 37.0%. These results support analyzing both recognition metrics instead of assuming that restoration helps.

Reproduce the available-record summary without rerunning restoration or OCR:

```bash
python scripts/summarize_exposure.py --allow-missing-ecm
```

The flag permits entirely absent ECM groups and reports them as N/A. It still rejects incomplete present groups, mismatched word sets, or inconsistent OCR settings. Without the flag, the script requires complete ECM records from both sources. It never changes annotations or predictions.

### Motion blur only

Word accuracy (%) across all 89 words. These are descriptive full-dataset results; development and evaluation summaries are also in [final_summary.csv](results/motion_blur/final_summary.csv).

| Method | 5 px | 9 px | 15 px |
|---|---:|---:|---:|
| Untreated | 97.75 | 84.27 | 59.55 |
| Wiener | 97.75 | 97.75 | 93.26 |
| Wiener + padding | 97.75 | 97.75 | 95.51 |
| Wiener + padding + taper | 97.75 | 97.75 | 94.38 |
| MPRNet | 97.75 | 96.63 | 94.38 |

### Combined artifacts (15 px blur)

Word accuracy (%) across all 89 words. These are descriptive full-dataset results. Complete 5/9/15 px results, CER, and quality metrics are in [combined_summary.csv](results/combined_artifacts/combined_summary.csv).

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

Deblurring improves severe-blur OCR. For the learned pair, deblurring first performs better at 9 and 15 px. Higher image fidelity does not necessarily improve OCR. Proposed modifications are not assumed to outperform every baseline.

## Runtime

Runtime is retained with each measurement scope stated. Times are milliseconds per image unless noted otherwise. Both exposure timing exports are archived; their gain, image-scaling, and selected-parameter records match their respective exposure protocols. Accuracy-record coverage is reported separately above.

### Archived public exposure benchmark

The [runtime summary](results/exposure/runtime_summary.csv) and [runtime information](results/exposure/runtime_info.txt) record 11 public scenes and 52 words on an Intel Xeon CPU with 2 available CPUs. ECM used **CPU**, not CUDA, for this benchmark.

| Method | Restoration, -4 EV | Restoration, +4 EV | Restoration + OCR, -4 EV | Restoration + OCR, +4 EV |
|---|---:|---:|---:|---:|
| Untreated | 0.0 | 0.0 | 914.7 | 945.0 |
| CLAHE | 11.5 | 11.6 | 827.7 | 911.6 |
| Fixed blend | 15.8 | 17.1 | 794.6 | 865.6 |
| Adaptive CLAHE | 22.9 | 23.3 | 773.9 | 823.0 |
| ECM | 13339.6 | 13817.5 | 14210.3 | 14713.6 |

Restoration uses one warm-up and three measurements per image. ECM includes preprocessing, device transfers, and postprocessing, with CUDA synchronization when applicable. OCR is one measured serial pass including cropping, resizing, and Tesseract startup. `total_ms` adds mean restoration time and the OCR pass. Model loading, file I/O, exposure simulation, tuning, and quality metrics are excluded. OCR latency varies with image content and is not evidence that a restoration algorithm itself is faster.

### Personal exposure benchmark

The [personal runtime summary](results/exposure_personal/runtime_summary.csv), [per-image measurements](results/exposure_personal/runtime_details.csv), and [runtime information](results/exposure_personal/runtime_info.txt) record 10 scenes and 37 words. This run also used an Intel Xeon CPU with 2 available CPUs; ECM ran on **CPU**. The measurement protocol is the same as the public exposure benchmark.

| Method | Restoration, -4 EV | Restoration, +4 EV | Restoration + OCR, -4 EV | Restoration + OCR, +4 EV |
|---|---:|---:|---:|---:|
| Untreated | 0.0 | 0.0 | 687.1 | 565.9 |
| CLAHE | 20.9 | 21.5 | 641.4 | 594.0 |
| Fixed blend | 35.1 | 33.5 | 728.7 | 579.0 |
| Adaptive CLAHE | 53.3 | 47.7 | 701.6 | 557.8 |
| ECM | 24837.1 | 24488.4 | 25515.2 | 25121.9 |

Both exposure notebooks share [measure_exposure_runtime.py](scripts/measure_exposure_runtime.py). Each dataset has its own timing files; personal values are measured directly rather than inferred from the public run.


### Motion-blur and combined runtime

| Record | Device and scope |
|---|---|
| Wiener variants in [image_metrics.csv](results/motion_blur/image_metrics.csv) | CPU restoration only, one measurement per output; no OCR or image file I/O. |
| [mprnet_runtime.csv](results/motion_blur/mprnet_runtime.csv) | CUDA MPRNet batch wall time divided by 21 images; includes startup, model loading, image file I/O, and transfers; excludes OCR. |
| Traditional methods in [combined_image_metrics.csv](results/combined_artifacts/combined_image_metrics.csv) | CPU restoration only, one measurement per output; no OCR or image file I/O. |
| [dl_runtime.csv](results/combined_artifacts/dl_runtime.csv) | Learned batch wall time divided by 21 images; includes startup, model loading, image file I/O, and transfers; excludes OCR. Two-stage times add stage means. |

MPRNet batch times are 2776.0, 2984.9, and 3183.6 ms/image for 5, 9, and 15 px blur. Its per-image restoration field in the blur summary is empty because the batch measurement has a different scope. Combined learned manifests assign condition-level batch means to scene rows; subgroup means are not independently measured subgroup timings. The archived blur/combined files do not record a GPU model name.

Batch wall times, CPU processing times, and exposure restoration-plus-OCR times are different measurements. Do not rank them together as a common inference-latency benchmark.

## Reproduction

Use Google Colab. Exposure supports CPU or CUDA; MPRNet and combined learned pipelines require CUDA. A GPU is recommended for ECM. Tesseract 5 and English language data are required.

1. Clone or download this repository and copy its contents to a Drive project folder, for example `MyDrive/ECE253`. Keep `scripts/`, `requirements.txt`, both datasets, and notebooks together as shown below. Obtain model weights separately.
2. Open a notebook in Colab and set `PROJECT` in Section 1. All three use `/content/drive/MyDrive/ECE253` as the example. Section 3 installs `requirements.txt`, Tesseract 5, and English language data and prints detected software versions and CUDA availability. Dependencies are not fully pinned; the public timing file records the versions used for that archived benchmark.
3. Run [ECE253_exposure_public.ipynb](notebooks/ECE253_exposure_public.ipynb) and [ECE253_exposure_personal.ipynb](notebooks/ECE253_exposure_personal.ipynb) from top to bottom. Section 5 writes traditional-only tables into `OUT/preliminary`, preserving any final tables. Section 7 runs ECM; Section 8 writes final tables including ECM directly into `OUT`; Section 10 measures runtime. Export files after the final sections complete.
4. Run [ECE253_restoration.ipynb](notebooks/ECE253_restoration.ipynb) for blur and combined artifacts. Scripts are copied from `PROJECT/scripts/` to `/content`; code is not extracted from another notebook. Exposure notebooks no longer need to be copied to the project root or kept at a particular filename. Combined exposure parameters stay frozen at their recorded values.
5. Checkpoint setup downloads missing weights and preserves shared Drive copies under `PROJECT/checkpoints/`. Expected names: `model_deblurring.pth` and `100_net_G.pth`. Sources: [MPRNet](https://github.com/swz30/MPRNet), its [checkpoint mirror](https://huggingface.co/deepinv/MPRNet), and [ExposureCorrection](https://github.com/yamand16/ExposureCorrection).
6. Live notebook outputs go to `PROJECT/exposure_results/`, `PROJECT/personal_exposure_results/`, `PROJECT/blur_results_final/`, and `PROJECT/combined_results_final/`. Selected exports are archived under repository `results/`; these are different locations.

```text
MyDrive/ECE253/
├── dataset/
├── personal_dataset/
├── scripts/
├── requirements.txt
├── notebooks/
│   ├── ECE253_exposure_public.ipynb
│   ├── ECE253_exposure_personal.ipynb
│   └── ECE253_restoration.ipynb
└── checkpoints/
    ├── 100_net_G.pth
    └── model_deblurring.pth
```

Images and annotations pair by name, such as `151.jpg` and `gt_151.txt`. Annotation lines contain `x1 y1 x2 y2 "word"`. Existing annotations are preserved and evaluation is case-sensitive. Missing, unreadable, or incorrectly sized ECM outputs stop the final exposure stage rather than producing partial scores or being silently resized.

## Archived exposure result files

Both source folders contain all eight expected files:

```text
word_results.csv
summary.md
protocol.json
example_grid.png
example_full.png
runtime_details.csv
runtime_summary.csv
runtime_info.txt
```

| Drive source | Repository archive | Word-level CSV rows | Runtime detail rows | ECM accuracy rows (-4 / +4 EV) |
|---|---|---:|---:|---:|
| `ECE253/exposure_results/` | [results/exposure/](results/exposure/) | 1716 | 110 | 0 / 0 (not archived) |
| `ECE253/personal_exposure_results/` | [results/exposure_personal/](results/exposure_personal/) | 1295 | 100 | 37 / 37 |

The word-level CSVs include the parameter sweeps as well as selected configurations; their row totals are not counts of independent words. The personal ECM export covers 74 word-condition records. Each runtime summary has 10 rows: five methods across two EV conditions. The [derived exposure summary](results/exposure_summary.csv) contains 26 available method/source/condition groups; it does not invent public or pooled ECM scores.

File presence, PNG readability, duplicate word keys, eligible-word/character counts, runtime parameter consistency, and runtime aggregation were checked against these archives. Existing annotations and raw result files are preserved. Restored-image caches under `ecm_out`/`ecm_out_4EV` are not part of the required eight-file exports.

### Upload directly from Drive using Colab

Mount Drive in Colab, install GitHub CLI, and authenticate with `GH_PROMPT_DISABLED=1 gh auth login --hostname github.com --git-protocol https --web`, followed by `gh auth setup-git --hostname github.com`. The environment setting skips terminal questions while retaining browser authorization. Clone this repository into a fresh Colab directory and run:

```bash
python scripts/upload_exposure_results.py --project /content/drive/MyDrive/ECE253 --push
```

By default, the helper copies the 16 named files unchanged and commits only the two result directories. It does not inspect ECM evaluation records, regenerate results, copy `ecm_out` folders, or change annotations. Only missing physical files stop the upload. Uploading existing files does not require rerunning ECM or OCR. Add `--summarize` only when you also want strict evaluation-record validation and a pooled summary CSV; incomplete evaluation records then stop that optional operation. The CSV may lack ECM scores even when inference code and restored images already exist; these are separate artifacts.

### Complete public ECM scoring from existing images

When the saved public ECM images correspond to the -4/+4 EV run, add only their missing OCR scores:

```bash
python scripts/score_cached_ecm.py --data /content/drive/MyDrive/ECE253/dataset --out /content/drive/MyDrive/ECE253/exposure_results --ecm /content/drive/MyDrive/ECE253/exposure_results/ecm_out_4EV --workers 2
```

This reads 22 saved images and recognizes 104 word crops. It does not load model weights, rerun restoration, select parameters, or measure runtime. It keeps the original CSV bytes as a prefix and appends ECM records using the existing reference-row transcriptions. Annotation files, previous predictions, runtime files, and example figures stay unchanged. It updates the public score summary and protocol, and saves the previous three files in a Drive backup folder. The installed Tesseract version must match the recorded experiment version. Repeating the operation reuses complete ECM records without duplicate rows or repeated OCR.

Then synchronize the completed records, pooled CSV, and README tables:

```bash
python scripts/upload_exposure_results.py --project /content/drive/MyDrive/ECE253 --summarize --refresh-readme --push
```

The `--refresh-readme` option requires `--summarize`; it replaces N/A values only after complete word records are available for both data sources.

## Limitations

The dataset is small and degradations are synthetic. Wiener receives the ground-truth PSF, unlike MPRNet. Exposure selection and reporting share scenes; combined evaluation is not strictly independent. Possible overlap of public scenes with pretraining data is not ruled out. Runtime scopes and hardware differ across experiments. Fine-grained combined ablations were not completed. Negative restoration results remain part of the analysis.

## Repository contents

- `dataset/`: 11 ICDAR reference images and annotations.
- `personal_dataset/`: 10 self-captured reference images and annotations.
- `notebooks/`: three named experiment notebooks, with execution outputs removed.
- `scripts/`: restoration/evaluation code, shared exposure timing, and export validation/aggregation.
- `results/exposure/`: all eight public exposure files, containing traditional-method accuracy and five-method CPU timing; public ECM accuracy records are not archived.
- `results/exposure_personal/`: all eight personal exposure files, including ECM accuracy, examples, protocols, and CPU timing.
- `results/exposure_summary.csv`: per-source and pooled recognition counts computed from available archived predictions.
- `results/motion_blur/`: motion deblurring tables, protocols, runtime, and examples.
- `results/combined_artifacts/`: combined restoration tables, protocols, runtime, and figures.
- `docs/`: the revised proposal, retained as the planning document.

Slides, third-party weights, and bulk derived images are excluded. Included reference images and annotations remain subject to original dataset terms; inclusion does not grant a new license. Obtain pretrained weights from their upstream projects.
