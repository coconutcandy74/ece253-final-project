#!/usr/bin/env python3
"""
ECE 253 — exposure half: simulated under/overexposure (sRGB -> linear, gain 2^EV, clip, -> sRGB)
-> CLAHE / fixed-strength blend / brightness-adaptive CLAHE (/ optional pretrained ECM outputs)
-> frozen Tesseract word recognition. Same scene loader, crop rule and OCR settings as blur_pilot.py.

Inputs: a folder with reference images and ICDAR-style ground truth
  dataset/image_151.jpg   dataset/gt_151.txt        (gt lines: x1 y1 x2 y2 "word"  or  x1, y1, x2, y2, "word")

Usage
  python exposure_pilot.py --data Dataset --out exposure_results --ev -4 4 --export-inputs ecm_in
  #   ... run ECM on ecm_in/under and ecm_in/over -> ecm_out/under/<scene>.png, ecm_out/over/<scene>.png
  python exposure_pilot.py --data Dataset --out exposure_results --ev -4 4 --ecm ecm_out
"""
import argparse, csv, glob, itertools, json, math, os, re
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

# ------------------------------------------------------------------ frozen protocol (shared with blur_pilot.py)
MAX_DIM = 1024
DEFAULT_EV = (-4.0, 4.0)          # final synthetic stress-test levels
CLAHE_CLIPS = (1.0, 2.0, 3.0)
CLAHE_TILES = (4, 8)
BLEND_A = (0.5, 0.75, 1.0)
ADAPT_SIGMA = (3, 7)
CROP_MARGIN, CROP_HEIGHT, CROP_PAD = 0.15, 64, 12
WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
TESS_CONFIG = f"--oem 1 --psm 8 -c tessedit_char_whitelist={WHITELIST}"
WORD_RE = re.compile(r"^[A-Za-z0-9]+$")
IMG_EXT = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
CONDS, COND_LABEL, EXPOSURE_GAINS = (), {}, {}   # filled from --ev in main()


def set_conditions(evs):
    """condition keys 'under' / 'over' for the proposal's two levels; 'ev-3', 'ev+4', ... for any others"""
    global CONDS, COND_LABEL, EXPOSURE_GAINS
    keys = []
    for ev in evs:
        if len(evs) == 2 and sorted(evs) == [evs[0], evs[1]] and evs[0] < 0 < evs[1]:
            k = "under" if ev < 0 else "over"
        else:
            k = f"ev{ev:+g}"
        keys.append(k)
        COND_LABEL[k] = f"{'Underexposed' if ev < 0 else 'Overexposed'} ({ev:+g} EV)"
        EXPOSURE_GAINS[k] = 2.0 ** ev
    CONDS = tuple(keys)


# ------------------------------------------------------------------ data
def parse_gt(path):
    out = []
    for line in open(path, encoding="utf-8-sig"):
        m = re.match(r'\s*(-?\d+)\s*,?\s*(-?\d+)\s*,?\s*(-?\d+)\s*,?\s*(-?\d+)\s*,?\s*"(.*)"\s*$', line)
        if m:
            x1, y1, x2, y2 = map(int, m.groups()[:4])
            out.append(((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)), m.group(5)))
    return out


def find_gt(d, stem):
    """gt_<stem>.txt first (img_5 -> gt_img_5.txt), then without an image_/img_ prefix (image_296 -> gt_296.txt)."""
    for s in (stem, re.sub(r"^(image|img)_", "", stem)):
        p = os.path.join(d, f"gt_{s}.txt")
        if os.path.exists(p):
            return p
    return None


def load_scenes(d, min_h):
    scenes = []
    for p in sorted(p for p in glob.glob(os.path.join(d, "*")) if p.endswith(IMG_EXT)):
        stem = os.path.splitext(os.path.basename(p))[0]
        gt = find_gt(d, stem)
        if gt is None:
            print(f"[warn] no ground-truth file for {os.path.basename(p)} -> skipped")
            continue
        img = cv2.imread(p)
        h, w = img.shape[:2]
        boxes = parse_gt(gt)
        bad = [(b, t) for b, t in boxes if b[2] > w + 2 or b[3] > h + 2]
        if bad:
            raise SystemExit(
                f"[error] {os.path.basename(p)} is {w}x{h}, but {os.path.basename(gt)} has boxes outside the image, "
                f"e.g. {bad[0][1]!r} at {bad[0][0]}.\n        The image was probably resized. "
                f"Use the original ICDAR 2013 image (unmodified) so the boxes line up.")
        s = min(1.0, MAX_DIM / max(h, w))
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        words = [(tuple(v * s for v in b), t) for b, t in boxes
                 if t != "###" and WORD_RE.match(t) and (b[3] - b[1]) * s >= min_h]
        print(f"{os.path.basename(p)} ({w}x{h}) + {os.path.basename(gt)}: {len(words)}/{len(boxes)} eligible words")
        if words:
            scenes.append(dict(name=stem, ref=img, words=words))
    if not scenes:
        raise SystemExit("[error] no usable scenes found")
    return scenes


# ------------------------------------------------------------------ exposure simulation
def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


def simulate_exposure(img_u8, gain):
    lin = srgb_to_linear(img_u8.astype(np.float64) / 255.0)
    return np.clip(np.round(linear_to_srgb(np.clip(lin * gain, 0, 1)) * 255), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ exposure correction
def _lab(img_u8):
    lab = cv2.cvtColor(img_u8, cv2.COLOR_BGR2LAB)
    return lab, lab[:, :, 0]


def clahe(img_u8, clip, tiles):
    """Original CLAHE on the luminance (L of CIELAB) channel."""
    lab, L = _lab(img_u8)
    lab = lab.copy()
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(L)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def clahe_blend(img_u8, clip, tiles, a, sigma=None):
    """Y_out = (1 - w) Y + w C(Y).
    sigma=None -> fixed-strength blend, w = a  (ablation)
    sigma=s    -> brightness-adaptive blend, w = a * clip(1 - L, 0, 1), L = Gaussian-smoothed luminance (our modification)"""
    lab, L = _lab(img_u8)
    Y = L.astype(np.float64) / 255.0
    C = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(L).astype(np.float64) / 255.0
    if sigma is None:
        w = a
    else:
        w = a * np.clip(1.0 - cv2.GaussianBlur(Y, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT), 0, 1)
    lab = lab.copy()
    lab[:, :, 0] = np.clip(np.round(((1 - w) * Y + w * C) * 255), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ------------------------------------------------------------------ OCR + metrics
def crop_word(img, box):
    x1, y1, x2, y2 = box
    m = CROP_MARGIN * (y2 - y1)
    H, W = img.shape[:2]
    c = img[max(0, int(y1 - m)):min(H, int(math.ceil(y2 + m))), max(0, int(x1 - m)):min(W, int(math.ceil(x2 + m)))]
    s = CROP_HEIGHT / c.shape[0]
    c = cv2.resize(c, (max(1, round(c.shape[1] * s)), CROP_HEIGHT), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    return cv2.copyMakeBorder(c, CROP_PAD, CROP_PAD, CROP_PAD, CROP_PAD, cv2.BORDER_REPLICATE)


def _ocr(task):
    import pytesseract
    crop, cfg = task
    return pytesseract.image_to_string(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), lang="eng", config=cfg).strip()


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(rows):
    """(pooled word accuracy %, pooled CER %, scene-averaged word accuracy %, scene-averaged CER %)"""
    acc = 100 * np.mean([r["pred"] == r["gt"] for r in rows])
    cer = 100 * sum(lev(r["pred"], r["gt"]) for r in rows) / sum(len(r["gt"]) for r in rows)
    by = defaultdict(list)
    for r in rows:
        by[r["scene"]].append(r)
    acc_s = float(np.mean([100 * np.mean([r["pred"] == r["gt"] for r in v]) for v in by.values()]))
    cer_s = float(np.mean([100 * sum(lev(r["pred"], r["gt"]) for r in v) / sum(len(r["gt"]) for r in v)
                           for v in by.values()]))
    return acc, cer, acc_s, cer_s


def psnr_ssim(ref, img):
    from skimage.metrics import structural_similarity
    mse = np.mean((ref.astype(np.float64) - img.astype(np.float64)) ** 2)
    psnr = 10 * np.log10(255 ** 2 / mse) if mse > 0 else float("inf")
    return psnr, structural_similarity(ref, img, channel_axis=2, data_range=255)


def load_ecm_output(folder, condition, scene, expected_shape):
    """Require an aligned ECM output for every evaluated image."""
    path = next((os.path.join(folder, condition, scene + ext) for ext in IMG_EXT
                 if os.path.isfile(os.path.join(folder, condition, scene + ext))), None)
    if path is None:
        raise SystemExit(f"[error] missing ECM output: {condition}/{scene}. Run Section 7 first.")
    image = cv2.imread(path)
    if image is None:
        raise SystemExit(f"[error] unreadable ECM output: {path}")
    if image.shape != expected_shape:
        raise SystemExit(f"[error] ECM size mismatch: {path}: {image.shape} != {expected_shape}. "
                         "Regenerate the output in native mode; do not resize it for evaluation.")
    return image


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-height", type=float, default=10)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--ev", type=float, nargs="+", default=list(DEFAULT_EV),
                    help="exposure levels in EV (default: -4 4, final stress-test protocol)")
    ap.add_argument("--export-inputs", help="save degraded inputs as <dir>/<condition>/<scene>.png for ECM")
    ap.add_argument("--ecm", help="dir of ECM outputs laid out as <dir>/<condition>/<scene>.png")
    a = ap.parse_args()
    set_conditions(sorted(a.ev))
    print("conditions:", ", ".join(f"{k} = {COND_LABEL[k]}" for k in CONDS))
    os.makedirs(a.out, exist_ok=True)

    scenes = load_scenes(a.data, a.min_height)
    byname = {s["name"]: s for s in scenes}
    nw = sum(len(s["words"]) for s in scenes)
    print(f"{len(scenes)} scenes, {nw} eligible words: " + ", ".join(f"{s['name']} ({len(s['words'])})" for s in scenes))

    # degraded inputs
    degraded = {}
    for sc in scenes:
        for c, g in EXPOSURE_GAINS.items():
            degraded[sc["name"], c] = simulate_exposure(sc["ref"], g)
            if a.export_inputs:
                os.makedirs(os.path.join(a.export_inputs, c), exist_ok=True)
                cv2.imwrite(os.path.join(a.export_inputs, c, f"{sc['name']}.png"), degraded[sc["name"], c])
    if a.export_inputs:
        print(f"degraded inputs exported to {a.export_inputs}/<condition>/<scene>.png  ({', '.join(CONDS)})")

    # every configuration in the predefined grids (selection happens after OCR, on these development scenes)
    outs = {}
    for sc in scenes:
        n = sc["name"]
        outs[n, "reference", "untreated"] = sc["ref"]
        for c in CONDS:
            x = degraded[n, c]
            outs[n, c, "untreated"] = x
            for clip, t in itertools.product(CLAHE_CLIPS, CLAHE_TILES):
                outs[n, c, f"clahe_c{clip:g}_t{t}"] = clahe(x, clip, t)
            if a.ecm:
                outs[n, c, "ecm"] = load_ecm_output(a.ecm, c, n, x.shape)

    rows, crops = run_ocr(outs, byname, a.workers)
    idx = index(rows)

    def sel_key(m):
        """equal average over the exposure conditions of scene-averaged accuracy; tie-break lower CER"""
        s = [score(idx[c, m]) for c in CONDS]
        return (np.mean([x[2] for x in s]), -np.mean([x[3] for x in s]))

    # 1) baseline CLAHE setting
    clahe_cfgs = [(clip, t) for clip, t in itertools.product(CLAHE_CLIPS, CLAHE_TILES)]
    clip, tiles = max(clahe_cfgs, key=lambda ct: sel_key(f"clahe_c{ct[0]:g}_t{ct[1]}"))
    print(f"selected CLAHE: clip={clip:g}, tiles={tiles}x{tiles}")

    # 2) fixed-strength and brightness-adaptive blends with the same CLAHE setting
    outs2 = {}
    for sc in scenes:
        n = sc["name"]
        for c in CONDS:
            x = degraded[n, c]
            for bl in BLEND_A:
                outs2[n, c, f"fixed_a{bl:g}"] = clahe_blend(x, clip, tiles, bl)
                for sg in ADAPT_SIGMA:
                    outs2[n, c, f"adapt_a{bl:g}_s{sg}"] = clahe_blend(x, clip, tiles, bl, sg)
    rows2, crops2 = run_ocr(outs2, byname, a.workers)
    rows += rows2; crops.update(crops2); outs.update(outs2)
    idx = index(rows)
    a_fix = max(BLEND_A, key=lambda bl: sel_key(f"fixed_a{bl:g}"))
    a_ad, s_ad = max(itertools.product(BLEND_A, ADAPT_SIGMA), key=lambda p: sel_key(f"adapt_a{p[0]:g}_s{p[1]}"))

    m_clahe, m_fix, m_ad = f"clahe_c{clip:g}_t{tiles}", f"fixed_a{a_fix:g}", f"adapt_a{a_ad:g}_s{s_ad}"
    methods = [("Untreated input", "untreated"),
               (f"CLAHE (clip {clip:g}, {tiles}x{tiles} tiles)", m_clahe),
               (f"Fixed-strength blend (a = {a_fix:g})", m_fix),
               (f"Brightness-adaptive CLAHE (a = {a_ad:g}, sigma = {s_ad})", m_ad)]
    if any(m == "ecm" for _, m in idx):
        methods.append(("Pretrained ECM", "ecm"))

    write_outputs(a, scenes, outs, crops, rows, idx, methods, sel_key,
                  dict(clahe=dict(clip=clip, tiles=tiles), fixed_blend=dict(a=a_fix),
                       adaptive=dict(a=a_ad, sigma=s_ad)))


def run_ocr(outs, byname, workers):
    tasks, meta, crops = [], [], {}
    for (sn, cond, m), img in outs.items():
        for wi, (box, text) in enumerate(byname[sn]["words"]):
            c = crop_word(img, box)
            crops[sn, cond, m, wi] = c
            tasks.append((c, TESS_CONFIG))
            meta.append(dict(scene=sn, condition=cond, method=m, word_idx=wi, gt=text))
    print(f"running OCR on {len(tasks)} crops ...")
    with Pool(workers) as pool:
        preds = pool.map(_ocr, tasks, chunksize=8)
    return [dict(r, pred=p) for r, p in zip(meta, preds)], crops


def index(rows):
    idx = defaultdict(list)
    for r in rows:
        idx[r["condition"], r["method"]].append(r)
    return idx


def write_outputs(a, scenes, outs, crops, rows, idx, methods, sel_key, selected):
    byname = {s["name"]: s for s in scenes}
    nw = sum(len(s["words"]) for s in scenes)

    def cell(c, m):
        if not idx.get((c, m)):
            return "—"
        acc, cer, _, _ = score(idx[c, m])
        return f"{acc:.1f} / {cer:.1f} / {acc - score(idx[c, 'untreated'])[0]:+.1f}"

    def iq_cell(c, m):
        v = [psnr_ssim(byname[s["name"]]["ref"], outs[s["name"], c, m]) for s in scenes if (s["name"], c, m) in outs]
        return f"{np.mean([x[0] for x in v]):.1f} / {np.mean([x[1] for x in v]):.3f}" if v else "—"

    ref = score(idx["reference", "untreated"])
    md = [f"# Exposure correction pilot — {len(scenes)} scenes ({', '.join(s['name'] for s in scenes)}), {nw} words",
          "", f"Reference (no degradation): word acc {ref[0]:.1f}%, CER {ref[1]:.1f}%", "",
          "## OCR — each cell: word accuracy (%) / CER (%) / change vs untreated (pp)", "",
          "| Method | " + " | ".join(COND_LABEL[c] for c in CONDS) + " |", "|---" * (len(CONDS) + 1) + "|"]
    md += [f"| {lbl} | " + " | ".join(cell(c, m) for c in CONDS) + " |" for lbl, m in methods]
    md += ["", "## Image quality (secondary) — PSNR (dB) / SSIM vs reference, full image", "",
           "| Method | " + " | ".join(COND_LABEL[c] for c in CONDS) + " |", "|---" * (len(CONDS) + 1) + "|"]
    md += [f"| {lbl} | " + " | ".join(iq_cell(c, m) for c in CONDS) + " |" for lbl, m in methods]

    md += ["", "## Development sweeps (scene-avg word acc %, mean over exposure conditions; selection metric)", "",
           "CLAHE grid:", "", "| clip \\ tiles | " + " | ".join(f"{t}x{t}" for t in CLAHE_TILES) + " |",
           "|---" * (len(CLAHE_TILES) + 1) + "|"]
    md += [f"| {cl:g} | " + " | ".join(f"{sel_key(f'clahe_c{cl:g}_t{t}')[0]:.1f}" for t in CLAHE_TILES) + " |"
           for cl in CLAHE_CLIPS]
    md += ["", "Blends (same CLAHE setting):", "",
           "| a | fixed | " + " | ".join(f"adaptive sigma={s}" for s in ADAPT_SIGMA) + " |",
           "|---" * (len(ADAPT_SIGMA) + 2) + "|"]
    md += [f"| {bl:g} | {sel_key(f'fixed_a{bl:g}')[0]:.1f} | " +
           " | ".join(f"{sel_key(f'adapt_a{bl:g}_s{s}')[0]:.1f}" for s in ADAPT_SIGMA) + " |" for bl in BLEND_A]
    md += ["", "Per-condition breakdown of the selected methods (scene-avg word acc %):", "",
           "| Method | " + " | ".join(COND_LABEL[c] for c in CONDS) + " |", "|---" * (len(CONDS) + 1) + "|"]
    md += [f"| {lbl} | " + " | ".join(f"{score(idx[c, m])[2]:.1f}" if idx.get((c, m)) else "—" for c in CONDS) + " |"
           for lbl, m in methods]
    md += ["", "Exposure is simulated: sRGB -> linear, gain 2^EV, clip to [0,1], -> sRGB.",
           "The brightness-adaptive modification targets underexposure; overexposure is a stress test.",
           "Pilot uses the same scenes for parameter selection and reporting (development data only)."]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    with open(os.path.join(a.out, "word_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "condition", "method", "word_idx", "gt", "pred"])
        w.writeheader(); w.writerows(rows)
    json.dump(dict(evaluation_stage="with_ecm" if a.ecm else "traditional_only",
                   n_scenes=len(scenes), n_words=nw, min_height=a.min_height,
                   tesseract_config=TESS_CONFIG, max_dim=MAX_DIM, conditions=COND_LABEL, gains=EXPOSURE_GAINS, selected=selected,
                   crop=dict(margin=CROP_MARGIN, height=CROP_HEIGHT, pad=CROP_PAD)),
              open(os.path.join(a.out, "protocol.json"), "w"), indent=1)
    figures(a.out, scenes, outs, crops, idx, methods)


def figures(out, scenes, outs, crops, idx, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pred = {(r["scene"], r["condition"], r["method"], r["word_idx"]): r["pred"] for v in idx.values() for r in v}

    # pick the word whose untreated input fails (preferably when underexposed) and that most methods recover
    cand = [(s["name"], wi, t) for s in scenes for wi, (_, t) in enumerate(s["words"])]
    def merit(c):
        sn, wi, t = c
        sc = 0.0
        for cond in CONDS:
            wgt = 10 if EXPOSURE_GAINS[cond] < 1 else 3
            ok = [pred.get((sn, cond, m, wi)) == t for _, m in methods]
            sc += wgt * (not ok[0]) + sum(ok[1:])
        return sc + 0.01 * len(t)
    sn, wi, gt = max(cand, key=merit)

    # 1) grid: rows = exposure condition, cols = methods  (slide 6 example)
    fig, ax = plt.subplots(len(CONDS), len(methods), figsize=(2.9 * len(methods), 1.3 * len(CONDS) + 0.7), squeeze=False)
    for i, c in enumerate(CONDS):
        for j, (lbl, m) in enumerate(methods):
            a_ = ax[i, j]
            cr = crops.get((sn, c, m, wi))
            if cr is not None:
                a_.imshow(cv2.cvtColor(cr, cv2.COLOR_BGR2RGB))
                p = pred[(sn, c, m, wi)]
                a_.set_xlabel(f'"{p}"', fontsize=8, color="#1a7f37" if p == gt else "#c62828", labelpad=1)
            a_.set_xticks([]); a_.set_yticks([])
            if i == 0:
                a_.set_title(lbl.split(" (")[0], fontsize=9)
            if j == 0:
                a_.set_ylabel(COND_LABEL[c].replace(" (", "\n("), fontsize=8)
    fig.suptitle(f'Ground truth: "{gt}"  /  scene {sn}', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "example_grid.png"), dpi=200)
    plt.close(fig)

    # 2) full images: reference + each method for both conditions
    fig, ax = plt.subplots(len(CONDS), len(methods) + 1, figsize=(3.0 * (len(methods) + 1), 2.6 * len(CONDS)), squeeze=False)
    for i, c in enumerate(CONDS):
        keys = [("Reference", "reference", "untreated")] + [(lbl.split(" (")[0], c, m) for lbl, m in methods]
        for j, (lbl, cond, m) in enumerate(keys):
            ax[i, j].axis("off")
            if (sn, cond, m) in outs:
                ax[i, j].imshow(cv2.cvtColor(outs[sn, cond, m], cv2.COLOR_BGR2RGB))
            ax[i, j].set_title(lbl if i == 0 else "", fontsize=9)
        ax[i, 0].text(-0.05, 0.5, COND_LABEL[c], transform=ax[i, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    fig.suptitle(f"Scene {sn} — full image", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "example_full.png"), dpi=150)
    plt.close(fig)
    print(f"figures: example_grid.png (word {gt!r}), example_full.png")


if __name__ == "__main__":
    main()
