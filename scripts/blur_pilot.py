#!/usr/bin/env python3
"""
ECE 253 — motion-blur half: synthetic linear motion blur -> Wiener / Wiener+padding / Wiener+padding+taper
(/ optional pretrained MPRNet outputs) -> frozen Tesseract word recognition.

Inputs: a folder with reference images and ICDAR-style ground truth
  scenes/100.jpg   scenes/gt_100.txt        (gt lines: x1 y1 x2 y2 "word"  or  x1, y1, x2, y2, "word")
  scenes/img_5.jpg scenes/gt_img_5.txt

Usage
  python blur_pilot.py --data scenes --out blur_results --export-inputs mprnet_in
  #   ... run MPRNet (official repo, pretrained deblurring checkpoint) on mprnet_in/blur*/  -> mprnet_out/blur*/<scene>.png
  python blur_pilot.py --data scenes --out blur_results --mprnet mprnet_out

Requirements: pip install opencv-python numpy matplotlib pytesseract scikit-image ; tesseract 5 binary
"""
import argparse, csv, glob, json, math, os, re
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

# ------------------------------------------------------------------ frozen protocol
MAX_DIM = 1024
PSF_LENGTHS = (5, 9, 15)
WIENER_K = (1e-4, 1e-3, 1e-2)
CROP_MARGIN, CROP_HEIGHT, CROP_PAD = 0.15, 64, 12
WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
TESS_CONFIG = f"--oem 1 --psm 8 -c tessedit_char_whitelist={WHITELIST}"
WORD_RE = re.compile(r"^[A-Za-z0-9]+$")
IMG_EXT = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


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
    """gt_<stem>.txt first (e.g. img_5 -> gt_img_5.txt), then without an image_/img_ prefix (image_296 -> gt_296.txt)."""
    for s in (stem, re.sub(r"^(image|img)_", "", stem)):
        p = os.path.join(d, f"gt_{s}.txt")
        if os.path.exists(p):
            return p
    return None


def load_scenes(d, min_h):
    scenes = []
    imgs = sorted(p for p in glob.glob(os.path.join(d, "*")) if p.endswith(IMG_EXT))
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        gt = find_gt(d, stem)
        if gt is None:
            print(f"[warn] no ground-truth file for {os.path.basename(p)} -> skipped")
            continue
        img = cv2.imread(p)  # applies EXIF rotation
        if img is None:
            print(f"[warn] cannot read {os.path.basename(p)} (HEIC? convert to JPG) -> skipped")
            continue
        h, w = img.shape[:2]
        boxes = parse_gt(gt)
        bad = [(b, t) for b, t in boxes if b[2] > w + 2 or b[3] > h + 2]
        if bad:
            print(f"[warn] {os.path.basename(p)} ({w}x{h}): {len(bad)} box(es) outside the image, "
                  f"e.g. {bad[0][1]!r} at {bad[0][0]}. Image probably resized or rotated -> SCENE SKIPPED.")
            continue
        s = min(1.0, MAX_DIM / max(h, w))
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        words = [(tuple(v * s for v in b), t) for b, t in boxes
                 if t != "###" and WORD_RE.match(t) and (b[3] - b[1]) * s >= min_h and (b[2] - b[0]) * s >= 2]
        print(f"{os.path.basename(p)} ({w}x{h}) + {os.path.basename(gt)}: "
              f"{len(words)}/{len(boxes)} eligible words")
        if words:
            scenes.append(dict(name=stem, ref=img, words=words))
    if not scenes:
        raise SystemExit("[error] no usable scenes found")
    return scenes


# ------------------------------------------------------------------ blur + Wiener
def motion_psf(length, angle_deg, oversample=16):
    size = length if length % 2 else length + 1
    psf = np.zeros((size, size))
    c, th = (size - 1) / 2, math.radians(angle_deg)
    for t in np.linspace(-(length - 1) / 2, (length - 1) / 2, length * oversample):
        x, y = c + t * math.cos(th), c - t * math.sin(th)
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= x0 + dx < size and 0 <= y0 + dy < size:
                psf[y0 + dy, x0 + dx] += wt
    return psf / psf.sum()


def blur(img, psf):
    out = cv2.filter2D(img.astype(np.float64), -1, psf[::-1, ::-1], borderType=cv2.BORDER_REFLECT)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def psf2otf(psf, shape):
    pad = np.zeros(shape)
    pad[:psf.shape[0], :psf.shape[1]] = psf
    return np.fft.fft2(np.roll(pad, (-(psf.shape[0] // 2), -(psf.shape[1] // 2)), axis=(0, 1)))


def _per_channel(img, filt):
    return np.stack([np.real(np.fft.ifft2(filt * np.fft.fft2(img[:, :, c]))) for c in range(img.shape[2])], -1)


def wiener(img_u8, psf, K, pad=False, taper=False):
    """Baseline: direct FFT inversion. pad: reflective padding (2x PSF size). taper: raised-cosine border blend
    toward a circularly blurred copy (edgetaper-style, width = PSF size). Output cropped to the input size."""
    img = img_u8.astype(np.float64) / 255.0
    p = 2 * psf.shape[0] if pad else 0
    if p:
        img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REFLECT)
    H = psf2otf(psf, img.shape[:2])
    if taper:
        wd = psf.shape[0]
        def ramp(n):
            r = np.ones(n); t = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, wd)); r[:wd] = t; r[-wd:] = t[::-1]
            return r
        a = np.outer(ramp(img.shape[0]), ramp(img.shape[1]))[:, :, None]
        img = a * img + (1 - a) * _per_channel(img, H)
    out = _per_channel(img, np.conj(H) / (np.abs(H) ** 2 + K))
    if p:
        out = out[p:-p, p:-p]
    return np.clip(np.round(out * 255), 0, 255).astype(np.uint8)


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
    acc = 100 * np.mean([r["pred"] == r["gt"] for r in rows])
    cer = 100 * sum(lev(r["pred"], r["gt"]) for r in rows) / sum(len(r["gt"]) for r in rows)
    by = defaultdict(list)
    for r in rows:
        by[r["scene"]].append(r["pred"] == r["gt"])
    return acc, cer, float(np.mean([100 * np.mean(v) for v in by.values()]))


def psnr_ssim(ref, img):
    from skimage.metrics import structural_similarity
    mse = np.mean((ref.astype(np.float64) - img.astype(np.float64)) ** 2)
    psnr = 10 * np.log10(255 ** 2 / mse) if mse > 0 else float("inf")
    return psnr, structural_similarity(ref, img, channel_axis=2, data_range=255)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=253)
    ap.add_argument("--min-height", type=float, default=10)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--export-inputs", help="save blurred inputs as <dir>/blur<L>/<scene>.png for MPRNet")
    ap.add_argument("--mprnet", help="dir of MPRNet outputs laid out as <dir>/blur<L>/<scene>.png")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    scenes = load_scenes(a.data, a.min_height)
    nw = sum(len(s["words"]) for s in scenes)
    print(f"{len(scenes)} scenes, {nw} eligible words: " + ", ".join(f"{s['name']} ({len(s['words'])})" for s in scenes))
    rng = np.random.default_rng(a.seed)

    # degraded inputs: one seeded angle per (scene, length)
    psfs, blurred = {}, {}
    for sc in scenes:
        for L in PSF_LENGTHS:
            ang = float(rng.uniform(0, 180))
            psfs[sc["name"], L] = (motion_psf(L, ang), ang)
            blurred[sc["name"], L] = blur(sc["ref"], psfs[sc["name"], L][0])
            if a.export_inputs:
                d = os.path.join(a.export_inputs, f"blur{L}")
                os.makedirs(d, exist_ok=True)
                cv2.imwrite(os.path.join(d, f"{sc['name']}.png"), blurred[sc["name"], L])

    # restored images: (scene, cond, method) -> image
    outs = {}
    for sc in scenes:
        outs[sc["name"], "reference", "untreated"] = sc["ref"]
        for L in PSF_LENGTHS:
            b, psf = blurred[sc["name"], L], psfs[sc["name"], L][0]
            outs[sc["name"], f"blur{L}", "untreated"] = b
            for K in WIENER_K:
                outs[sc["name"], f"blur{L}", f"wiener_K{K:g}"] = wiener(b, psf, K)
                outs[sc["name"], f"blur{L}", f"pad_K{K:g}"] = wiener(b, psf, K, pad=True)
                outs[sc["name"], f"blur{L}", f"padtaper_K{K:g}"] = wiener(b, psf, K, pad=True, taper=True)
            if a.mprnet:
                p = next((os.path.join(a.mprnet, f"blur{L}", sc["name"] + e) for e in IMG_EXT
                          if os.path.exists(os.path.join(a.mprnet, f"blur{L}", sc["name"] + e))), None)
                if p:
                    im = cv2.imread(p)
                    outs[sc["name"], f"blur{L}", "mprnet"] = cv2.resize(im, (b.shape[1], b.shape[0])) \
                        if im.shape[:2] != b.shape[:2] else im
                else:
                    print(f"[warn] MPRNet output missing: blur{L}/{sc['name']}")

    # OCR on identical word crops
    byname = {s["name"]: s for s in scenes}
    tasks, meta, crops = [], [], {}
    for (sn, cond, m), img in outs.items():
        for wi, (box, text) in enumerate(byname[sn]["words"]):
            c = crop_word(img, box)
            crops[sn, cond, m, wi] = c
            tasks.append((c, TESS_CONFIG))
            meta.append(dict(scene=sn, condition=cond, method=m, word_idx=wi, gt=text))
    print(f"running OCR on {len(tasks)} crops ...")
    with Pool(a.workers) as pool:
        preds = pool.map(_ocr, tasks, chunksize=8)
    rows = [dict(r, pred=p) for r, p in zip(meta, preds)]
    idx = defaultdict(list)
    for r in rows:
        idx[r["condition"], r["method"]].append(r)

    # K selection: equal average over the three PSF lengths of scene-averaged accuracy (tie: lower CER)
    def sel_key(prefix, K):
        s = [score(idx[f"blur{L}", f"{prefix}_K{K:g}"]) for L in PSF_LENGTHS]
        return (np.mean([x[2] for x in s]), -np.mean([x[1] for x in s]))
    K = max(WIENER_K, key=lambda k: sel_key("wiener", k))

    methods = [("Untreated input", "untreated"), (f"Wiener (K={K:g})", f"wiener_K{K:g}"),
               ("Wiener + padding", f"pad_K{K:g}"), ("Wiener + padding + taper", f"padtaper_K{K:g}")]
    if a.mprnet and any(m == "mprnet" for _, m in idx):
        methods.append(("Pretrained MPRNet", "mprnet"))

    # image-quality diagnostics (secondary)
    iq = {}
    for (sn, cond, m), img in outs.items():
        if cond != "reference":
            iq[sn, cond, m] = psnr_ssim(byname[sn]["ref"], img)

    def cell(cond, m):
        if not idx.get((cond, m)):
            return "—"
        acc, cer, _ = score(idx[cond, m])
        d = acc - score(idx[cond, "untreated"])[0]
        return f"{acc:.1f} / {cer:.1f} / {d:+.1f}"

    def iq_cell(cond, m):
        v = [iq[s["name"], cond, m] for s in scenes if (s["name"], cond, m) in iq]
        return f"{np.mean([x[0] for x in v]):.1f} / {np.mean([x[1] for x in v]):.3f}" if v else "—"

    ref = score(idx["reference", "untreated"])
    L_ = list(PSF_LENGTHS)
    md = [f"# Motion deblurring pilot — {len(scenes)} scenes ({', '.join(s['name'] for s in scenes)}), {nw} words",
          "", f"Reference (no blur): word acc {ref[0]:.1f}%, CER {ref[1]:.1f}%", "",
          "## OCR — each cell: word accuracy (%) / CER (%) / change vs untreated (pp)", "",
          "| Method | " + " | ".join(f"{L} px" for L in L_) + " |", "|---" * (len(L_) + 1) + "|"]
    md += [f"| {lbl} | " + " | ".join(cell(f"blur{L}", m) for L in L_) + " |" for lbl, m in methods]
    md += ["", "## Image quality (secondary) — PSNR (dB) / SSIM vs reference, full image", "",
           "| Method | " + " | ".join(f"{L} px" for L in L_) + " |", "|---" * (len(L_) + 1) + "|"]
    md += [f"| {lbl} | " + " | ".join(iq_cell(f"blur{L}", m) for L in L_) + " |" for lbl, m in methods]
    md += ["", "## Wiener K sweep (scene-avg acc %, mean over PSF lengths)", "",
           "| K | Wiener | + padding | + padding + taper |", "|---|---|---|---|"]
    md += [f"| {k:g} | " + " | ".join(f"{sel_key(p, k)[0]:.1f}" for p in ("wiener", "pad", "padtaper")) + " |"
           for k in WIENER_K]
    md += ["", f"Selected K = {K:g} (by baseline Wiener); variants use the same K.",
           "PSF angles: " + ", ".join(f"{s['name']}/{L}px={psfs[s['name'], L][1]:.0f}°" for s in scenes for L in L_),
           "Wiener receives the known synthetic PSF; MPRNet receives only pixels.",
           "Pilot uses the same scenes for K selection and reporting (development data only)."]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    with open(os.path.join(a.out, "word_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "condition", "method", "word_idx", "gt", "pred"])
        w.writeheader(); w.writerows(rows)
    json.dump(dict(tesseract_config=TESS_CONFIG, seed=a.seed, K=K, max_dim=MAX_DIM,
                   crop=dict(margin=CROP_MARGIN, height=CROP_HEIGHT, pad=CROP_PAD),
                   psf_angles={f"{s}/{L}": round(v[1], 2) for (s, L), v in psfs.items()}),
              open(os.path.join(a.out, "protocol.json"), "w"), indent=1)

    figures(a.out, scenes, outs, crops, idx, methods, psfs)


def figures(out, scenes, outs, crops, idx, methods, psfs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pred = {(r["scene"], r["condition"], r["method"], r["word_idx"]): r["pred"] for v in idx.values() for r in v}

    # pick the word where untreated fails and most restored versions succeed (largest blur)
    Lmax = PSF_LENGTHS[-1]
    cand = [(s["name"], wi, t) for s in scenes for wi, (_, t) in enumerate(s["words"])]
    def merit(c):
        sn, wi, t = c
        ok = [pred.get((sn, f"blur{Lmax}", m, wi)) == t for _, m in methods]
        return (not ok[0]) * 10 + sum(ok[1:]) + 0.01 * len(t)
    sn, wi, gt = max(cand, key=merit)

    # 1) grid: rows = PSF length, cols = methods  (slide 7 example)
    fig, ax = plt.subplots(len(PSF_LENGTHS), len(methods), figsize=(2.9 * len(methods), 1.25 * len(PSF_LENGTHS) + 0.7),
                           squeeze=False)
    for i, L in enumerate(PSF_LENGTHS):
        for j, (lbl, m) in enumerate(methods):
            a_ = ax[i, j]
            c = crops.get((sn, f"blur{L}", m, wi))
            if c is not None:
                a_.imshow(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
                p = pred[(sn, f"blur{L}", m, wi)]
                a_.set_xlabel(f'"{p}"', fontsize=8, color="#1a7f37" if p == gt else "#c62828", labelpad=1)
            a_.set_xticks([]); a_.set_yticks([])
            if i == 0:
                a_.set_title(lbl.split(" (")[0], fontsize=9)
            if j == 0:
                a_.set_ylabel(f"{L} px, {psfs[sn, L][1]:.0f}°", fontsize=8)
    fig.suptitle(f'Ground truth: "{gt}"  /  scene {sn}', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "example_grid.png"), dpi=200)
    plt.close(fig)

    # 2) full-image view at the largest blur: shows ringing near borders and the effect of padding/taper
    keys = [("Reference", "reference", "untreated")] + [(lbl.split(" (")[0], f"blur{Lmax}", m) for lbl, m in methods]
    fig, ax = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3))
    for a_, (lbl, cond, m) in zip(ax, keys):
        a_.imshow(cv2.cvtColor(outs[sn, cond, m], cv2.COLOR_BGR2RGB))
        a_.set_title(lbl, fontsize=9); a_.axis("off")
    fig.suptitle(f"Scene {sn}, PSF {Lmax} px — full image", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "example_full.png"), dpi=150)
    plt.close(fig)
    print(f"figures: example_grid.png (word {gt!r}), example_full.png")


if __name__ == "__main__":
    main()
