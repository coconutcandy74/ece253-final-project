#!/usr/bin/env python3
"""
Run the pretrained ECM generator (Eyiokur et al., CVPRW 2022; github.com/yamand16/ExposureCorrection) on a folder.

Uses the authors' generator definition (models/networks_mine.py: GlobalGenerator, ngf=64, 4 downsamplings,
9 residual blocks, instance norm) and their normalization (inputs to [-1, 1], tanh output mapped back to [0, 255]).

  --mode native  (default) run at the image's own resolution, reflect-padded to a multiple of 16, then cropped back.
                 The generator is fully convolutional; this keeps small text intact.
  --mode square  reproduce the authors' test.py preprocessing: bicubic resize to SIZE x SIZE ('resize_same'),
                 run, then resize the output back to the input size.

  python ecm_infer.py --repo ExposureCorrection --ckpt ExposureCorrection/checkpoints/100_net_G.pth \
                      --input_dir ecm_in/under --output_dir ecm_out/under
"""
import argparse, glob, os, sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--repo", required=True, help="path to the cloned ExposureCorrection repository")
ap.add_argument("--ckpt", required=True, help="path to the pretrained generator, e.g. 100_net_G.pth")
ap.add_argument("--input_dir", required=True)
ap.add_argument("--output_dir", required=True)
ap.add_argument("--mode", choices=["native", "square"], default="native")
ap.add_argument("--size", type=int, default=256, help="square size for --mode square (README uses 256)")
a = ap.parse_args()

sys.path.insert(0, os.path.join(a.repo, "models"))
from networks_mine import GlobalGenerator, get_norm_layer  # authors' code

dev = "cuda" if torch.cuda.is_available() else "cpu"
net = GlobalGenerator(input_nc=3, output_nc=3, ngf=64, n_downsampling=4, n_blocks=9,
                      norm_layer=get_norm_layer("instance"))
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
if isinstance(sd, dict) and "state_dict" in sd:
    sd = sd["state_dict"]
sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
missing, unexpected = net.load_state_dict(sd, strict=False)
if missing or unexpected:
    raise SystemExit(f"[error] checkpoint does not match the generator: missing={missing[:5]} unexpected={unexpected[:5]}")
net.to(dev).eval()
print(f"loaded {a.ckpt} on {dev}; mode={a.mode}")

os.makedirs(a.output_dir, exist_ok=True)
files = sorted(p for p in glob.glob(os.path.join(a.input_dir, "*")) if p.lower().endswith((".png", ".jpg", ".jpeg")))
if not files:
    raise SystemExit(f"[error] no images in {a.input_dir}")
for p in files:
    bgr = cv2.imread(p)
    if bgr is None:
        raise SystemExit(f"[error] unreadable input image: {p}")
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if a.mode == "square":
        rgb = cv2.resize(rgb, (a.size, a.size), interpolation=cv2.INTER_CUBIC)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).mul(2).sub(1).unsqueeze(0).to(dev)
    H, W = x.shape[2:]
    ph, pw = (-H) % 16, (-W) % 16
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    with torch.no_grad():
        y = net(x)[:, :, :H, :W]
    out = ((y[0].clamp(-1, 1) + 1) / 2 * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    if a.mode == "square":
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    name = os.path.splitext(os.path.basename(p))[0] + ".png"
    if not cv2.imwrite(os.path.join(a.output_dir, name), cv2.cvtColor(out, cv2.COLOR_RGB2BGR)):
        raise SystemExit(f"[error] could not save output: {name}")
    print(f"  {os.path.basename(p)} ({w}x{h}) -> {name}")
print(f"saved {len(files)} images to {a.output_dir}")
