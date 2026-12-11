import argparse
from pathlib import Path

def parse_paths():
    parser = argparse.ArgumentParser(description="Research stage; use isolated working copies only.")
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--allow-write", action="store_true", required=True)
    args = parser.parse_args()
    for p in (args.research_root, args.project_root, args.external_root):
        if not p.is_dir(): parser.error(f"Working directory missing: {p}")
    return args

if __name__ == "__main__":
    args = parse_paths()
    # Original notebook cell 124

    # STEP 52B: Grad-CAM perturbation-based faithfulness
    # No model training or explanation optimization

    import json
    import time
    import hashlib
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import keras
    import matplotlib.pyplot as plt

    from pathlib import Path
    from scipy.special import softmax

    START = time.perf_counter()

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    DRIVE_ROOT = args.research_root

    PROJECT_ROOT = args.project_root

    FINAL_DIR = (
        DRIVE_ROOT / "federated_final/final_experiments"
    )

    TEST_EVAL_DIR = FINAL_DIR / "final_test_evaluation"

    XAI_DIR = TEST_EVAL_DIR / "explainability_analysis"

    FAITH_DIR = XAI_DIR / "faithfulness_analysis"

    DATA_DIR = (
        PROJECT_ROOT /
        "experiments/leakage_aware_v2/phase5/v001/data"
    )

    MODEL_PATH = (
        FINAL_DIR / "fedavg_seed123/best_model.keras"
    )

    FAITH_DIR.mkdir(parents=True, exist_ok=True)

    CLASS_NAMES = [
        "glioma", "meningioma", "pituitary", "notumor"
    ]

    SAMPLES_PER_CLASS = 50
    RANDOM_REPEATS = 5
    RANDOM_SEED = 20261206

    GRID_SIZE = 14
    IMAGE_SIZE = 224
    PATCH_SIZE = IMAGE_SIZE // GRID_SIZE

    FRACTIONS = np.linspace(0, 1, 11)

    BATCH_SIZE = 32

    rng = np.random.default_rng(RANDOM_SEED)

    print("=" * 75)
    print("GRAD-CAM PERTURBATION FAITHFULNESS EVALUATION")
    print("=" * 75)

    def sha256_file(path):

        return hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()

    # ============================================================
    # 2. VERIFY ORIGINAL MODEL AND SAVED EXPLANATIONS
    # ============================================================

    checkpoint_hash = sha256_file(MODEL_PATH)

    with open(
        TEST_EVAL_DIR /
        "fedavg_seed123/test_inference_summary.json"
    ) as f:

        inference_meta = json.load(f)

    assert checkpoint_hash == (
        inference_meta["checkpoint_sha256"]
    )

    test_path = DATA_DIR / "test.csv"

    df = pd.read_csv(test_path)

    assert len(df) == 1080

    assert sha256_file(test_path) == (
        inference_meta["test_manifest_sha256"]
    )

    with np.load(
        XAI_DIR / "test_gradcam_heatmaps.npz",
        allow_pickle=False
    ) as data:

        heatmaps = data["heatmaps"].astype(
            np.float32
        )

        sample_ids = data["sample_ids"].astype(str)

        cam_targets = data["predicted_classes"]

    assert heatmaps.shape == (1080, 224, 224)

    assert np.array_equal(
        sample_ids,
        df["sample_id"].astype(str).to_numpy()
    )

    with np.load(
        TEST_EVAL_DIR /
        "fedavg_seed123/test_inference_outputs.npz",
        allow_pickle=False
    ) as data:

        original_logits = data["logits"]

        original_predictions = data["y_pred"]

        original_labels = data["y_true"]

    assert np.array_equal(
        cam_targets,
        original_predictions
    )

    assert np.array_equal(
        original_labels,
        df["class_index"].to_numpy()
    )

    assert np.isfinite(heatmaps).all()

    print("Original checkpoint: VERIFIED")
    print("Saved Grad-CAM heatmaps: VERIFIED")
    print("Original prediction targets: VERIFIED")

    # ============================================================
    # 3. SELECT CLASS-BALANCED EVALUATION SUBSET
    # ============================================================

    # Select one representative per exact pixel hash.
    # Sampling does not depend on correctness or confidence.

    unique_df = (
        df.sort_values("sample_id")
        .drop_duplicates("pixel_sha256")
    )

    selected_indices = []

    for c in range(4):

        candidates = unique_df[
            unique_df["class_index"] == c
        ].index.to_numpy()

        chosen = rng.choice(
            candidates,
            size=SAMPLES_PER_CLASS,
            replace=False
        )

        selected_indices.extend(chosen.tolist())

    selected_indices = np.asarray(
        selected_indices,
        dtype=int
    )

    assert len(selected_indices) == 200

    subset = df.loc[selected_indices].copy()

    subset["original_predicted_class"] = (
        original_predictions[selected_indices]
    )

    subset["original_prediction_correct"] = (
        original_predictions[selected_indices] ==
        original_labels[selected_indices]
    )

    subset.to_csv(
        FAITH_DIR / "faithfulness_sample_manifest.csv",
        index=False
    )

    print("\nEvaluation subset")

    print(
        subset["class_name"].value_counts().to_string()
    )

    print("Total selected images:", len(subset))

    # ============================================================
    # 4. RESTORE SELECTED MODEL
    # ============================================================

    model = keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    assert model.count_params() == 1013492

    @tf.function(
        input_signature=[
            tf.TensorSpec(
                shape=[None, 224, 224, 3],
                dtype=tf.float32
            )
        ]
    )
    def predict_logits(images):

        return model(images, training=False)


    def load_image(path):

        image = tf.io.read_file(str(path))

        image = tf.io.decode_png(
            image, channels=3
        )

        image = tf.image.resize(
            image, (224, 224)
        )

        return tf.cast(
            image, tf.float32
        ).numpy()


    def predict_target_probability(images, target):

        scores = []

        for start in range(
            0, len(images), BATCH_SIZE
        ):

            batch = np.asarray(
                images[start:start+BATCH_SIZE],
                dtype=np.float32
            )

            logits = predict_logits(
                tf.convert_to_tensor(batch)
            ).numpy()

            probabilities = softmax(
                logits.astype(np.float64),
                axis=1
            )

            scores.extend(
                probabilities[:, target].tolist()
            )

        return np.asarray(scores)

    # ============================================================
    # 5. PATCH RANKING AND PERTURBATION
    # ============================================================

    # Use the same fixed patch grid for every strategy.
    # Gaussian-blurred image serves as perturbation baseline.

    def make_blurred_baseline(image):

        kernel_size = 31
        sigma = 8.0

        coordinates = np.arange(
            kernel_size, dtype=np.float32
        ) - kernel_size // 2

        kernel = np.exp(
            -(coordinates ** 2) /
            (2 * sigma ** 2)
        )

        kernel /= kernel.sum()

        kernel_2d = np.outer(
            kernel, kernel
        ).astype(np.float32)

        kernel_2d = np.tile(
            kernel_2d[:, :, None, None],
            (1, 1, 3, 1)
        )

        tensor = tf.convert_to_tensor(
            image[None, ...],
            dtype=tf.float32
        )

        pad = kernel_size // 2

        tensor = tf.pad(
            tensor,
            [
                [0, 0],
                [pad, pad],
                [pad, pad],
                [0, 0]
            ],
            mode="REFLECT"
        )

        blurred = tf.nn.depthwise_conv2d(
            tensor,
            kernel_2d,
            strides=[1, 1, 1, 1],
            padding="VALID"
        )

        return blurred[0].numpy()


    def patch_scores(cam):

        return cam.reshape(
            GRID_SIZE,
            PATCH_SIZE,
            GRID_SIZE,
            PATCH_SIZE
        ).mean(axis=(1, 3)).reshape(-1)


    def build_mask(order, fraction):

        n_patches = GRID_SIZE ** 2

        count = int(
            round(fraction * n_patches)
        )

        mask = np.zeros(
            n_patches,
            dtype=np.float32
        )

        mask[order[:count]] = 1.0

        mask = mask.reshape(
            GRID_SIZE, GRID_SIZE
        )

        mask = np.repeat(
            mask, PATCH_SIZE, axis=0
        )

        mask = np.repeat(
            mask, PATCH_SIZE, axis=1
        )

        return mask[:, :, None]


    def make_perturbation_curves(
        image, baseline, order
    ):

        deletion_images = []

        insertion_images = []

        for fraction in FRACTIONS:

            mask = build_mask(
                order, fraction
            )

            deletion_images.append(
                image * (1-mask) +
                baseline * mask
            )

            insertion_images.append(
                baseline * (1-mask) +
                image * mask
            )

        return deletion_images, insertion_images

    # ============================================================
    # 6. EVALUATE FAITHFULNESS
    # ============================================================

    records = []

    curve_records = []

    maximum_original_probability_difference = 0.0

    for count, idx in enumerate(
        selected_indices, start=1
    ):

        row = df.loc[idx]

        image_path = (
            PROJECT_ROOT / row["image_path"]
        )

        assert sha256_file(image_path) == (
            row["byte_sha256"]
        )

        image = load_image(image_path)

        baseline = make_blurred_baseline(image)

        target = int(
            original_predictions[idx]
        )

        cam = heatmaps[idx]

        scores = patch_scores(cam)

        # Random tie-breaking is shared between high
        # and low rankings and is independent of scores.

        tie_break = rng.random(len(scores))

        high_order = np.lexsort(
            (tie_break, -scores)
        )

        low_order = np.lexsort(
            (tie_break, scores)
        )

        strategies = [
            ("gradcam_high", 0, high_order),
            ("gradcam_low", 0, low_order)
        ]

        for repeat in range(RANDOM_REPEATS):

            strategies.append((
                "random",
                repeat,
                rng.permutation(GRID_SIZE ** 2)
            ))

        reference_probability = softmax(
            original_logits[idx].astype(np.float64)
        )[target]

        all_images = []

        for strategy, repeat, order in strategies:

            deletion, insertion = (
                make_perturbation_curves(
                    image, baseline, order
                )
            )

            all_images.extend(deletion)
            all_images.extend(insertion)

        all_scores = predict_target_probability(
            all_images, target
        )

        assert np.isfinite(all_scores).all()

        n = len(FRACTIONS)

        for s, (
            strategy, repeat, order
        ) in enumerate(strategies):

            offset = s * 2 * n

            deletion = all_scores[
                offset:offset+n
            ]

            insertion = all_scores[
                offset+n:offset+2*n
            ]

            assert np.isclose(
                deletion[0],
                insertion[-1],
                atol=1e-5
            )

            assert np.isclose(
                deletion[-1],
                insertion[0],
                atol=1e-5
            )

            difference = abs(
                deletion[0] -
                reference_probability
            )

            maximum_original_probability_difference = max(
                maximum_original_probability_difference,
                float(difference)
            )

            assert difference < 1e-3, (
                row["sample_id"],
                difference
            )

            records.append({
                "sample_id": row["sample_id"],
                "source": row["source"],
                "true_class": row["class_name"],
                "predicted_class": CLASS_NAMES[target],
                "correct_prediction": bool(
                    target == original_labels[idx]
                ),
                "strategy": strategy,
                "repeat": repeat,
                "original_probability": deletion[0],
                "baseline_probability": deletion[-1],
                "deletion_auc": np.trapezoid(
                    deletion, FRACTIONS
                ),
                "insertion_auc": np.trapezoid(
                    insertion, FRACTIONS
                ),
                "probability_drop_20":
                    deletion[0] - deletion[2],
                "probability_drop_50":
                    deletion[0] - deletion[5]
            })

            for j, fraction in enumerate(FRACTIONS):

                curve_records.append({
                    "sample_id": row["sample_id"],
                    "true_class": row["class_name"],
                    "strategy": strategy,
                    "repeat": repeat,
                    "fraction": fraction,
                    "deletion_probability": deletion[j],
                    "insertion_probability": insertion[j]
                })

        if count % 20 == 0:

            print(
                f"Processed {count}/"
                f"{len(selected_indices)} images | "
                f"{time.perf_counter()-START:.1f}s",
                flush=True
            )

    # ============================================================
    # 7. SAVE RAW EXPERIMENTAL RESULTS
    # ============================================================

    results = pd.DataFrame(records)

    curves = pd.DataFrame(curve_records)

    assert len(results) == 200 * 7

    assert len(curves) == 200 * 7 * 11

    results.to_csv(
        FAITH_DIR / "faithfulness_raw_metrics.csv",
        index=False
    )

    curves.to_csv(
        FAITH_DIR / "faithfulness_raw_curves.csv",
        index=False
    )

    # Average random repetitions within each image first.
    # Do not treat five random repeats as independent images.

    metrics = [
        "deletion_auc",
        "insertion_auc",
        "probability_drop_20",
        "probability_drop_50"
    ]

    per_image = results.groupby(
        [
            "sample_id",
            "true_class",
            "predicted_class",
            "correct_prediction",
            "strategy"
        ],
        as_index=False
    )[metrics].mean()

    per_image.to_csv(
        FAITH_DIR / "faithfulness_per_image_metrics.csv",
        index=False
    )

    summary = per_image.groupby(
        "strategy"
    )[metrics].agg(["mean", "std", "median"])

    summary.to_csv(
        FAITH_DIR / "faithfulness_strategy_summary.csv"
    )

    class_summary = per_image.groupby(
        ["true_class", "strategy"]
    )[metrics].agg(["mean", "std"])

    class_summary.to_csv(
        FAITH_DIR / "faithfulness_classwise_summary.csv"
    )

    # ============================================================
    # 8. PAIRED COMPARISONS AGAINST CONTROLS
    # ============================================================

    wide = per_image.pivot(
        index="sample_id",
        columns="strategy",
        values=metrics
    )

    paired_records = []

    for control in ["random", "gradcam_low"]:

        for metric in metrics:

            # Positive difference always favours Grad-CAM.

            if metric == "deletion_auc":

                differences = (
                    wide[(metric, control)] -
                    wide[(metric, "gradcam_high")]
                )

            else:

                differences = (
                    wide[(metric, "gradcam_high")] -
                    wide[(metric, control)]
                )

            paired_records.append({
                "control": control,
                "metric": metric,
                "samples": len(differences),
                "mean_favourable_difference":
                    differences.mean(),
                "std_difference":
                    differences.std(ddof=1),
                "median_difference":
                    differences.median(),
                "gradcam_win_fraction":
                    (differences > 0).mean(),
                "tie_fraction":
                    (differences == 0).mean()
            })

    paired = pd.DataFrame(paired_records)

    paired.to_csv(
        FAITH_DIR / "faithfulness_paired_comparisons.csv",
        index=False
    )

    # ============================================================
    # 9. PUBLICATION FIGURES
    # ============================================================

    mean_curves = (
        curves.groupby(
            ["sample_id", "strategy", "fraction"],
            as_index=False
        )[
            [
                "deletion_probability",
                "insertion_probability"
            ]
        ].mean()
        .groupby(
            ["strategy", "fraction"],
            as_index=False
        )[
            [
                "deletion_probability",
                "insertion_probability"
            ]
        ].mean()
    )

    mean_curves.to_csv(
        FAITH_DIR / "faithfulness_mean_curves.csv",
        index=False
    )

    names = {
        "gradcam_high": "Grad-CAM most relevant",
        "gradcam_low": "Grad-CAM least relevant",
        "random": "Random control"
    }

    for curve_type in ["deletion", "insertion"]:

        fig, ax = plt.subplots(
            figsize=(7.2, 4.5)
        )

        for strategy in [
            "gradcam_high",
            "random",
            "gradcam_low"
        ]:

            group = mean_curves[
                mean_curves["strategy"] == strategy
            ].sort_values("fraction")

            ax.plot(
                group["fraction"] * 100,
                group[f"{curve_type}_probability"],
                marker="o",
                markersize=4,
                linewidth=1.7,
                label=names[strategy]
            )

        ax.set_xlabel(
            "Image patches perturbed (%)"
            if curve_type == "deletion"
            else "Image patches restored (%)"
        )

        ax.set_ylabel(
            "Mean original predicted-class probability"
        )

        ax.set_ylim(0, 1.02)

        ax.legend(fontsize=9)

        ax.grid(alpha=0.2)

        fig.tight_layout()

        for ext in ["png", "pdf"]:

            fig.savefig(
                FAITH_DIR /
                f"gradcam_{curve_type}_faithfulness.{ext}",
                dpi=600,
                bbox_inches="tight"
            )

        plt.show()
        plt.close(fig)

    # ============================================================
    # 10. METHODOLOGICAL RECORD
    # ============================================================

    metadata = {
        "algorithm": "fedavg",
        "seed": 123,
        "checkpoint_sha256": checkpoint_hash,
        "test_manifest_sha256":
            sha256_file(test_path),
        "evaluation_samples": 200,
        "samples_per_true_class": SAMPLES_PER_CLASS,
        "sampling_seed": RANDOM_SEED,
        "exact_pixel_duplicates_removed": True,
        "sampling_based_on_correctness": False,
        "sampling_based_on_confidence": False,
        "target": "Original predicted class",
        "probability_type": "Uncalibrated softmax",
        "patch_grid": [GRID_SIZE, GRID_SIZE],
        "patch_size": [PATCH_SIZE, PATCH_SIZE],
        "perturbation_fractions": FRACTIONS.tolist(),
        "baseline": "Gaussian blurred input",
        "gaussian_kernel_size": 31,
        "gaussian_sigma": 8.0,
        "random_control_repetitions": RANDOM_REPEATS,
        "random_repeats_averaged_per_image": True,
        "maximum_reference_probability_difference":
            maximum_original_probability_difference,
        "analysis_status": "Exploratory post-hoc",
        "causal_clinical_validity_established": False,
        "perturbation_distribution_shift_possible": True,
        "model_weights_modified": False,
        "explanations_optimized_using_test_data": False,
        "retraining_performed": False,
        "elapsed_seconds": time.perf_counter() - START
    }

    with open(
        FAITH_DIR / "faithfulness_configuration.json",
        "w"
    ) as f:

        json.dump(metadata, f, indent=2)

    assert sha256_file(MODEL_PATH) == checkpoint_hash

    # ============================================================
    # 11. FINAL REPORT
    # ============================================================

    print("\n" + "=" * 75)
    print("GRAD-CAM FAITHFULNESS RESULTS")
    print("=" * 75)

    print("\nSTRATEGY SUMMARY")

    print(summary.round(6).to_string())

    print("\nPAIRED CONTROL COMPARISONS")

    print(paired.round(6).to_string(index=False))

    print("\nCLASS-WISE MEAN PERFORMANCE")

    print(
        per_image.groupby(
            ["true_class", "strategy"]
        )[metrics].mean().round(6).to_string()
    )

    print(
        "\nMaximum reference probability difference:",
        maximum_original_probability_difference
    )

    print("\nEvaluated images:", len(selected_indices))

    print("Random control repetitions:", RANDOM_REPEATS)

    print("Results directory:", FAITH_DIR)

    print(
        "Elapsed time:",
        round(time.perf_counter() - START, 2),
        "seconds"
    )

    print("\n" + "=" * 75)
    print("STEP 52B PASSED")
    print("Perturbation faithfulness evaluation completed.")
    print("Original model checkpoint unchanged.")
    print("No retraining performed.")
    print("Manuscript preparation not commenced.")
    print("=" * 75)
