"""Measure restoration and serial OCR latency using a saved exposure protocol."""

import statistics
import time


def _measure_call(function, image, repeats=3, warmup=1, sync=lambda: None):
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be >= 1 and warmup >= 0")

    for _ in range(warmup):
        function(image)

    samples = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        result = function(image)
        sync()
        samples.append(1000 * (time.perf_counter() - start))

    return result, statistics.mean(samples), statistics.median(samples)


def measure_exposure_runtime(DATA, OUT, EV, CKPT, repeats=3, warmup=1):
    import importlib.util
    import json
    import os
    import platform
    import sys
    from pathlib import Path

    import cv2
    import pandas as pd
    import pytesseract
    import torch
    import torch.nn.functional as F

    out = Path(OUT)
    assert (out / "protocol.json").is_file(), "Run Section 8 first."
    assert Path(CKPT).is_file(), "Complete the ECM setup first."

    protocol = json.loads((out / "protocol.json").read_text())

    # Import existing functions without executing the original main().
    spec = importlib.util.spec_from_file_location(
        "timing_pilot", "/content/exposure_pilot.py"
    )
    pilot = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pilot
    spec.loader.exec_module(pilot)

    pilot.set_conditions(sorted(map(float, EV.split())))

    assert protocol["gains"] == pilot.EXPOSURE_GAINS, \
        "EV settings changed. Rerun Section 8."
    assert protocol["tesseract_config"] == pilot.TESS_CONFIG, \
        "OCR settings changed. Rerun Section 8."
    assert protocol["max_dim"] == pilot.MAX_DIM, \
        "Image scaling settings changed. Rerun Section 8."
    assert protocol["crop"] == dict(
        margin=pilot.CROP_MARGIN,
        height=pilot.CROP_HEIGHT,
        pad=pilot.CROP_PAD
    ), "Crop settings changed. Rerun Section 8."

    # Match the minimum word height used by the existing notebook.
    scenes = pilot.load_scenes(str(DATA), min_h=protocol.get("min_height", 10))

    saved = pd.read_csv(
        out / "word_results.csv",
        dtype=str,
        keep_default_na=False
    )
    old_words = set(
        saved[["scene", "word_idx", "gt"]]
        .itertuples(index=False, name=None)
    )
    new_words = {
        (scene["name"], str(i), text)
        for scene in scenes
        for i, (_, text) in enumerate(scene["words"])
    }
    assert old_words == new_words, \
        "Scene names or GT labels changed. Rerun Section 8 before timing."

    for condition in pilot.CONDS:
        ecm_rows = saved[
            (saved["condition"] == condition) & (saved["method"] == "ecm")
        ]
        ecm_words = set(
            ecm_rows[["scene", "word_idx", "gt"]]
            .itertuples(index=False, name=None)
        )
        assert ecm_words == new_words and len(ecm_rows) == len(new_words), \
            "The final ECM evaluation is incomplete. Run Section 8 before timing."

    # Load the same ECM architecture and checkpoint outside the timing window.
    sys.path.insert(0, "/content/ExposureCorrection/models")
    from networks_mine import GlobalGenerator, get_norm_layer

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    net = GlobalGenerator(
        input_nc=3,
        output_nc=3,
        ngf=64,
        n_downsampling=4,
        n_blocks=9,
        norm_layer=get_norm_layer("instance")
    )

    weights = torch.load(
        CKPT, map_location="cpu", weights_only=False
    )
    if isinstance(weights, dict) and "state_dict" in weights:
        weights = weights["state_dict"]

    weights = {
        k[7:] if k.startswith("module.") else k: v
        for k, v in weights.items()
    }

    net.load_state_dict(weights, strict=True)
    net.to(device).eval()

    def sync_gpu():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @torch.no_grad()
    def ecm_restore(bgr):
        # Match the native-resolution mode in ecm_infer.py.
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        x = torch.from_numpy(rgb).permute(2, 0, 1).float()
        x = x.div(255).mul(2).sub(1).unsqueeze(0).to(device)

        h, w = x.shape[2:]
        ph, pw = (-h) % 16, (-w) % 16
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")

        y = net(x)[:, :, :h, :w]

        rgb = ((y[0].clamp(-1, 1) + 1) / 2 * 255)
        rgb = rgb.round().byte().permute(1, 2, 0).cpu().numpy()

        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Benchmark only the parameters selected in the completed evaluation.
    selected = protocol["selected"]
    c = selected["clahe"]

    methods = {
        "Untreated": lambda im: im,
        "CLAHE": lambda im: pilot.clahe(im, **c),
        "Fixed blend": lambda im: pilot.clahe_blend(
            im, **c, a=selected["fixed_blend"]["a"]
        ),
        "Adaptive CLAHE": lambda im: pilot.clahe_blend(
            im, **c, **selected["adaptive"]
        ),
        "ECM": ecm_restore,
    }

    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda" else "none"
    )
    gpu_label = (
        f"CUDA / {gpu_name}" if device.type == "cuda" else "CPU"
    )

    # Warm up Tesseract once before collecting measurements.
    first_crop = pilot.crop_word(
        scenes[0]["ref"], scenes[0]["words"][0][0]
    )
    pilot._ocr((first_crop, pilot.TESS_CONFIG))

    rows = []

    for scene in scenes:
        for condition, gain in pilot.EXPOSURE_GAINS.items():
            # Exposure simulation is excluded from restoration timing.
            image = pilot.simulate_exposure(scene["ref"], gain)

            for name, function in methods.items():
                if name == "Untreated":
                    restored = image
                    restore_ms = median_ms = 0.0
                else:
                    sync = sync_gpu if name == "ECM" else (lambda: None)

                    restored, restore_ms, median_ms = _measure_call(
                        function,
                        image,
                        repeats=repeats,
                        warmup=warmup,
                        sync=sync
                    )

                # Measure serial cropping, resizing, and OCR for all words.
                start = time.perf_counter()

                for box, _ in scene["words"]:
                    crop = pilot.crop_word(restored, box)
                    pilot._ocr((crop, pilot.TESS_CONFIG))

                ocr_ms = 1000 * (time.perf_counter() - start)

                rows.append({
                    "scene": scene["name"],
                    "condition": condition,
                    "method": name,
                    "restoration_device": (
                        gpu_label if name == "ECM" else "CPU"
                    ),
                    "width": image.shape[1],
                    "height": image.shape[0],
                    "n_words": len(scene["words"]),
                    "restoration_ms": restore_ms,
                    "restoration_median_ms": median_ms,
                    "ocr_ms": ocr_ms,
                    "total_ms": restore_ms + ocr_ms,
                })

            print(
                f"Completed: scene {scene['name']} / {condition}",
                flush=True
            )

    details = pd.DataFrame(rows)

    summary = details.groupby(
        ["condition", "method", "restoration_device"],
        sort=False
    ).agg(
        n_images=("scene", "size"),
        n_words=("n_words", "sum"),
        restoration_ms=("restoration_ms", "mean"),
        ocr_ms=("ocr_ms", "mean"),
        total_ms=("total_ms", "mean"),
        ocr_sum_ms=("ocr_ms", "sum"),
    ).reset_index()

    summary["ocr_ms_per_word"] = (
        summary.pop("ocr_sum_ms") / summary["n_words"]
    )

    details.to_csv(out / "runtime_details.csv", index=False)
    summary.to_csv(out / "runtime_summary.csv", index=False)

    cpuinfo = Path("/proc/cpuinfo")
    cpu = platform.processor()

    if cpuinfo.exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu
        )

    info = {
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "gpu": gpu_name,
        "opencv_threads": cv2.getNumThreads(),
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "tesseract": str(pytesseract.get_tesseract_version()),
        "ECM_checkpoint": str(CKPT),
        "max_dim": pilot.MAX_DIM,
        "gains": protocol["gains"],
        "selected_parameters": selected,
        "restoration_repeats": repeats,
        "warmup_per_image": warmup,
        "ECM_mode": (
            "native; FP32; batch size 1; preprocessing, "
            "CPU/GPU transfers, and postprocessing included"
        ),
        "OCR": (
            "serial cropping, resizing, and Tesseract; "
            "one measured pass; process startup included"
        ),
        "total": "mean restoration latency plus measured OCR time",
        "excluded": (
            "model loading, file I/O, exposure simulation, "
            "grid search, and image-quality metrics"
        ),
    }

    (out / "runtime_info.txt").write_text(
        json.dumps(info, indent=2, ensure_ascii=False)
    )

    print(f"\nResults saved to: {out}")
    print(f"Classical restoration: CPU; ECM: {gpu_label}; OCR: CPU, serial.")

    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return details, summary
