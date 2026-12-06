import os
import cv2
import csv
import json
import time
import argparse
import hashlib
import numpy as np
import pandas as pd

from collections import defaultdict
from multiprocessing import Pool

from blur_pilot import (
    load_scenes,
    motion_psf,
    blur,
    wiener,
    crop_word,
    score,
    psnr_ssim,
    _ocr,
    MAX_DIM,
    PSF_LENGTHS,
    WIENER_K,
    TESS_CONFIG,
    CROP_MARGIN,
    CROP_HEIGHT,
    CROP_PAD
)

# ============================================================
# 1. Experiment configuration
# ============================================================

SEED = 253
MIN_HEIGHT = 10

VARIANTS = {
    "wiener": (False, False),
    "pad": (True, False),
    "padtaper": (True, True)
}

# ============================================================
# 2. Load both datasets
# ============================================================

def load_all_scenes(icdar_path, personal_path):

    scenes = []

    for dataset, path in [
        ("ICDAR", icdar_path),
        ("Personal", personal_path)
    ]:
        loaded = load_scenes(path, MIN_HEIGHT)

        for sc in loaded:
            sc["original_name"] = sc["name"]
            sc["name"] = (
                f'{dataset.lower()}_{sc["name"]}'
            )
            sc["dataset"] = dataset
            scenes.append(sc)

    assert len({s["name"] for s in scenes}) == len(scenes)

    return scenes


# ============================================================
# 3. Fixed development/test split
# ============================================================

def assign_split(scenes, out):

    split_path = os.path.join(out, "dataset_split.json")

    names = sorted(s["name"] for s in scenes)

    if os.path.isfile(split_path):

        with open(split_path) as f:
            split = json.load(f)

        assert sorted(split.keys()) == names, (
            "Dataset differs from saved split."
        )

    else:

        personal = sorted(
            s["name"] for s in scenes
            if s["dataset"] == "Personal"
        )

        rng = np.random.default_rng(SEED)
        rng.shuffle(personal)

        test_names = set(
            personal[len(personal) // 2:]
        )

        split = {
            s["name"]: (
                "test" if s["name"] in test_names
                else "development"
            )
            for s in scenes
        }

        with open(split_path, "w") as f:
            json.dump(split, f, indent=2)

    for sc in scenes:
        sc["split"] = split[sc["name"]]

    return split


# ============================================================
# 4. Dataset summary
# ============================================================

def dataset_summary(scenes, out):

    records = []

    for sc in scenes:

        records.append({
            "scene": sc["name"],
            "dataset": sc["dataset"],
            "split": sc["split"],
            "words": len(sc["words"]),
            "characters": sum(
                len(t) for _, t in sc["words"]
            )
        })

    df = pd.DataFrame(records)

    df.to_csv(
        os.path.join(out, "scene_manifest.csv"),
        index=False
    )

    summary = df.groupby(
        ["dataset", "split"]
    ).agg(
        scenes=("scene", "count"),
        words=("words", "sum"),
        characters=("characters", "sum")
    )

    print("\nDATASET SUMMARY")
    print(summary.to_string())

    print("\nTotal scenes:", len(df))
    print("Total words:", df["words"].sum())
    print("Total characters:", df["characters"].sum())

    assert len(df) == 21, "Unexpected scene count"
    assert df["words"].sum() == 89, "Unexpected word count"
    assert df["characters"].sum() == 515, (
        "Unexpected character count"
    )


# ============================================================
# 5. Deterministic motion PSF
# ============================================================

def get_psf(scene_name, length):

    key = f"{SEED}/{scene_name}/{length}"

    digest = hashlib.sha256(
        key.encode()
    ).digest()

    seed = int.from_bytes(
        digest[:8], "little"
    )

    rng = np.random.default_rng(seed)

    angle = float(rng.uniform(0, 180))

    return motion_psf(length, angle), angle


# ============================================================
# 6. OCR evaluation
# ============================================================

def evaluate_image(
    pool, scene, image, condition, method
):

    tasks = [
        (crop_word(image, box), TESS_CONFIG)
        for box, _ in scene["words"]
    ]

    predictions = pool.map(
        _ocr, tasks, chunksize=8
    )

    rows = []

    for wi, ((box, gt), pred) in enumerate(
        zip(scene["words"], predictions)
    ):

        rows.append({
            "scene": scene["name"],
            "dataset": scene["dataset"],
            "split": scene["split"],
            "condition": condition,
            "method": method,
            "word_idx": wi,
            "gt": gt,
            "pred": pred
        })

    return rows


# ============================================================
# 7. Development-only Wiener parameter sweep
# ============================================================

def tune_wiener(scenes, pool, out):

    development = [
        sc for sc in scenes
        if sc["split"] == "development"
    ]

    rows = []

    for sc in development:

        print(f'Tuning: {sc["name"]}', flush=True)

        for length in PSF_LENGTHS:

            psf, angle = get_psf(
                sc["name"], length
            )

            degraded = blur(sc["ref"], psf)

            for K in WIENER_K:

                for variant, (pad, taper) in VARIANTS.items():

                    restored = wiener(
                        degraded,
                        psf,
                        K,
                        pad=pad,
                        taper=taper
                    )

                    rows.extend(
                        evaluate_image(
                            pool,
                            sc,
                            restored,
                            f"blur{length}",
                            f"{variant}_K{K:g}"
                        )
                    )

    grouped = defaultdict(list)

    for r in rows:
        grouped[
            r["condition"],
            r["method"]
        ].append(r)

    sweep = []

    for variant in VARIANTS:

        for K in WIENER_K:

            results = [
                score(grouped[
                    f"blur{length}",
                    f"{variant}_K{K:g}"
                ])
                for length in PSF_LENGTHS
            ]

            sweep.append({
                "variant": variant,
                "K": K,
                "word_accuracy": float(
                    np.mean([r[0] for r in results])
                ),
                "CER": float(
                    np.mean([r[1] for r in results])
                ),
                "scene_accuracy": float(
                    np.mean([r[2] for r in results])
                )
            })

    df = pd.DataFrame(sweep)

    df.to_csv(
        os.path.join(out, "development_k_sweep.csv"),
        index=False
    )

    selected = {}

    for variant in VARIANTS:

        best = (
            df[df["variant"] == variant]
            .sort_values(
                ["scene_accuracy", "CER"],
                ascending=[False, True]
            )
            .iloc[0]
        )

        selected[variant] = float(best["K"])

    pd.DataFrame(rows).to_csv(
        os.path.join(out, "development_word_results.csv"),
        index=False
    )

    print("\nDEVELOPMENT K SWEEP")
    print(df.to_string(index=False))

    print("\nSelected K values:", selected)

    return selected


# ============================================================
# 8. Export blurred inputs for MPRNet
# ============================================================

def export_mprnet_inputs(scenes, export_dir):

    for length in PSF_LENGTHS:

        folder = os.path.join(
            export_dir, f"blur{length}"
        )

        os.makedirs(folder, exist_ok=True)

        for sc in scenes:

            psf, angle = get_psf(
                sc["name"], length
            )

            degraded = blur(sc["ref"], psf)

            path = os.path.join(
                folder, f'{sc["name"]}.png'
            )

            assert cv2.imwrite(path, degraded)

        print(
            f"blur{length}: "
            f"{len(scenes)} inputs exported"
        )


# ============================================================
# 9. Final evaluation using frozen parameters
# ============================================================

def final_evaluation(
    scenes, pool, selected, mprnet_dir, out
):

    rows = []
    image_metrics = []

    common_K = selected["wiener"]

    for sc in scenes:

        print(f'Evaluating: {sc["name"]}', flush=True)

        reference = sc["ref"]

        rows.extend(
            evaluate_image(
                pool, sc, reference,
                "reference", "untreated"
            )
        )

        for length in PSF_LENGTHS:

            condition = f"blur{length}"

            psf, angle = get_psf(
                sc["name"], length
            )

            degraded = blur(reference, psf)

            outputs = {
                "untreated": (degraded, 0.0)
            }

            # Same-K comparison for controlled ablation
            for variant, (pad, taper) in VARIANTS.items():

                start = time.perf_counter()

                restored = wiener(
                    degraded,
                    psf,
                    common_K,
                    pad=pad,
                    taper=taper
                )

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                outputs[variant] = (
                    restored, elapsed
                )

            # Individually tuned modified Wiener
            for variant in ("pad", "padtaper"):

                if selected[variant] == common_K:

                    outputs[f"{variant}_tuned"] = (
                        outputs[variant]
                    )

                else:

                    pad, taper = VARIANTS[variant]

                    start = time.perf_counter()

                    restored = wiener(
                        degraded,
                        psf,
                        selected[variant],
                        pad=pad,
                        taper=taper
                    )

                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000

                    outputs[f"{variant}_tuned"] = (
                        restored, elapsed
                    )

            # Load pretrained MPRNet result
            path = os.path.join(
                mprnet_dir,
                condition,
                f'{sc["name"]}.png'
            )

            restored = cv2.imread(path)

            assert restored is not None, (
                f"Missing MPRNet output: {path}"
            )

            assert restored.shape == degraded.shape, (
                f"MPRNet size mismatch: {path}"
            )

            outputs["mprnet"] = (restored, np.nan)

            for method, (image, elapsed) in outputs.items():

                rows.extend(
                    evaluate_image(
                        pool,
                        sc,
                        image,
                        condition,
                        method
                    )
                )

                psnr, ssim = psnr_ssim(
                    reference, image
                )

                image_metrics.append({
                    "scene": sc["name"],
                    "dataset": sc["dataset"],
                    "split": sc["split"],
                    "condition": condition,
                    "method": method,
                    "psf_angle": angle,
                    "PSNR": psnr,
                    "SSIM": ssim,
                    "runtime_ms": elapsed
                })

    pd.DataFrame(rows).to_csv(
        os.path.join(out, "word_results.csv"),
        index=False
    )

    pd.DataFrame(image_metrics).to_csv(
        os.path.join(out, "image_metrics.csv"),
        index=False
    )

    return rows, image_metrics


# ============================================================
# 10. Aggregate evaluation metrics
# ============================================================

def summarize(rows, image_metrics, out):

    results = []

    word_df = pd.DataFrame(rows)
    image_df = pd.DataFrame(image_metrics)

    groups = {
        "All": word_df,
        "ICDAR": word_df[
            word_df["dataset"] == "ICDAR"
        ],
        "Personal": word_df[
            word_df["dataset"] == "Personal"
        ],
        "Development": word_df[
            word_df["split"] == "development"
        ],
        "Test": word_df[
            word_df["split"] == "test"
        ]
    }

    for group_name, group in groups.items():

        if group.empty:
            continue

        for (condition, method), sub in group.groupby(
            ["condition", "method"]
        ):

            acc, cer, scene_acc = score(
                sub.to_dict("records")
            )

            baseline = group[
                (group["condition"] == condition)
                & (group["method"] == "untreated")
            ]

            base_acc = score(
                baseline.to_dict("records")
            )[0]

            scenes = set(sub["scene"])

            iq = image_df[
                image_df["scene"].isin(scenes)
                & (image_df["condition"] == condition)
                & (image_df["method"] == method)
            ]

            results.append({
                "group": group_name,
                "condition": condition,
                "method": method,
                "scenes": len(scenes),
                "words": len(sub),
                "word_accuracy": acc,
                "CER": cer,
                "scene_accuracy": scene_acc,
                "delta_accuracy_pp": acc - base_acc,
                "PSNR": iq["PSNR"].mean(),
                "SSIM": iq["SSIM"].mean(),
                "runtime_ms": iq["runtime_ms"].mean()
            })

    df = pd.DataFrame(results)

    df.to_csv(
        os.path.join(out, "final_summary.csv"),
        index=False
    )

    for group in groups:

        sub = df[
            (df["group"] == group)
            & (df["condition"] != "reference")
        ]

        print(f"\n{group.upper()} WORD ACCURACY (%)")

        table = sub.pivot(
            index="method",
            columns="condition",
            values="word_accuracy"
        )

        print(
            table.reindex(
                columns=["blur5", "blur9", "blur15"]
            ).round(2).to_string()
        )


# ============================================================
# 11. Main experiment
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--icdar", required=True)
    parser.add_argument("--personal", required=True)
    parser.add_argument("--out", required=True)

    parser.add_argument("--export-inputs")
    parser.add_argument("--mprnet")

    parser.add_argument(
        "--workers", type=int, default=2
    )

    args = parser.parse_args()

    assert bool(args.export_inputs) != bool(args.mprnet), (
        "Specify either --export-inputs or --mprnet."
    )

    os.makedirs(args.out, exist_ok=True)

    scenes = load_all_scenes(
        args.icdar, args.personal
    )

    split = assign_split(scenes, args.out)

    dataset_summary(scenes, args.out)

    protocol_path = os.path.join(
        args.out, "protocol.json"
    )

    with Pool(args.workers) as pool:

        if args.export_inputs:

            # Stage 1: development-only tuning
            selected = tune_wiener(
                scenes, pool, args.out
            )

            protocol = {
                "seed": SEED,
                "max_dim": MAX_DIM,
                "min_height": MIN_HEIGHT,
                "blur_lengths": list(PSF_LENGTHS),
                "selected_K": selected,
                "common_K": selected["wiener"],
                "tesseract_config": TESS_CONFIG,
                "crop": {
                    "margin": CROP_MARGIN,
                    "height": CROP_HEIGHT,
                    "pad": CROP_PAD
                },
                "split": split,
                "psf_angles": {
                    f'{sc["name"]}/{length}':
                    get_psf(sc["name"], length)[1]
                    for sc in scenes
                    for length in PSF_LENGTHS
                }
            }

            with open(protocol_path, "w") as f:
                json.dump(protocol, f, indent=2)

            export_mprnet_inputs(
                scenes, args.export_inputs
            )

            print("\nDEVELOPMENT STAGE COMPLETED")
            print("Parameters and split saved.")
            print("Test OCR has not been evaluated.")

        else:

            # Stage 2: final evaluation
            assert os.path.isfile(protocol_path), (
                "Run development stage first."
            )

            with open(protocol_path) as f:
                protocol = json.load(f)

            assert protocol["split"] == split
            assert protocol["seed"] == SEED
            assert protocol["tesseract_config"] == TESS_CONFIG

            selected = protocol["selected_K"]

            rows, image_metrics = final_evaluation(
                scenes,
                pool,
                selected,
                args.mprnet,
                args.out
            )

            summarize(
                rows, image_metrics, args.out
            )

            print("\nFINAL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
