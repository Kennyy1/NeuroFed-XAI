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
    # Original notebook cell 102

    # STEP 44: Integrated Grad-CAM and quantitative XAI evaluation

    import os
    import json
    import hashlib
    import zipfile
    import time
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import matplotlib.pyplot as plt

    from pathlib import Path
    from PIL import Image
    from scipy.special import softmax

    START_TIME = time.perf_counter()

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    DRIVE_ROOT = args.research_root

    PROJECT_ROOT = args.project_root

    FINAL_DIR = (
        DRIVE_ROOT /
        "federated_final/final_experiments"
    )

    TEST_EVAL_DIR = (
        FINAL_DIR / "final_test_evaluation"
    )

    XAI_DIR = TEST_EVAL_DIR / "explainability_analysis"
    FIGURE_DIR = XAI_DIR / "figures"

    XAI_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    MODEL_PATH = (
        FINAL_DIR / "fedavg_seed123/best_model.keras"
    )

    ARCHIVE_PATH = (
        DRIVE_ROOT / "brain_tumour_training_data.zip"
    )

    DATA_DIR = (
        PROJECT_ROOT /
        "experiments/leakage_aware_v2/phase5/v001/data"
    )

    TEMP_DIR = (
        TEST_EVAL_DIR /
        "calibration_analysis/temperature_scaling"
    )

    POLICY_DIR = (
        TEST_EVAL_DIR /
        "calibration_analysis/uncertainty_policy"
    )

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    DISPLAY_NAMES = [
        "Glioma",
        "Meningioma",
        "Pituitary",
        "No tumour"
    ]

    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 16

    # Fixed explanation thresholds.
    # 0.50 is the primary threshold.
    CAM_THRESHOLDS = [0.30, 0.50, 0.70]

    print("=" * 70)
    print("INTEGRATED GRAD-CAM EXPLAINABILITY EVALUATION")
    print("=" * 70)

    # ============================================================
    # 2. LOAD AND VERIFY ORIGINAL CHECKPOINT
    # ============================================================

    assert MODEL_PATH.is_file()
    assert tf.keras.__version__ == "3.14.1"

    with open(
        TEMP_DIR / "temperature_configuration.json"
    ) as f:
        temperature_config = json.load(f)

    with open(
        POLICY_DIR / "frozen_uncertainty_policy.json"
    ) as f:
        policy_config = json.load(f)

    TEMPERATURE = float(
        temperature_config["temperature"]
    )

    CONFIDENCE_THRESHOLD = float(
        policy_config["confidence_threshold"]
    )

    checkpoint_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert checkpoint_hash == (
        temperature_config["checkpoint_sha256"]
    )

    assert checkpoint_hash == (
        policy_config["checkpoint_sha256"]
    )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    assert model.count_params() == 1013492

    print("Selected checkpoint: VERIFIED")
    print("Temperature:", TEMPERATURE)
    print("Confidence threshold:", CONFIDENCE_THRESHOLD)

    # ============================================================
    # 3. LOAD FROZEN TEST RECORDS AND SAVED PREDICTIONS
    # ============================================================

    test_df = pd.read_csv(
        TEST_EVAL_DIR /
        "fedavg_seed123/test_predictions.csv"
    )

    assert len(test_df) == 1080
    assert test_df["sample_id"].is_unique

    frozen_df = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    for column in [
        "sample_id",
        "image_path",
        "pixel_sha256",
        "class_index"
    ]:
        np.testing.assert_array_equal(
            test_df[column].to_numpy(),
            frozen_df[column].to_numpy()
        )

    with np.load(
        TEMP_DIR / "test_calibrated_outputs.npz"
    ) as data:

        saved_logits = data["logits"].astype(np.float64)
        saved_predictions = data["y_pred"].astype(int)
        saved_labels = data["y_true"].astype(int)
        calibrated_probabilities = data["probabilities"]

    np.testing.assert_array_equal(
        saved_predictions,
        test_df["predicted_class_index"].to_numpy()
    )

    np.testing.assert_array_equal(
        saved_labels,
        test_df["true_class_index"].to_numpy()
    )

    test_df["calibrated_confidence"] = (
        calibrated_probabilities.max(axis=1)
    )

    test_df["accepted"] = (
        test_df["calibrated_confidence"]
        >= CONFIDENCE_THRESHOLD
    )

    test_df["correct"] = (
        saved_predictions == saved_labels
    )

    print("Frozen test records:", len(test_df))

    # ============================================================
    # 4. RECOVER AND VERIFY TUMOUR MASKS
    # ============================================================

    mask_candidates = test_df[
        test_df["mask_path"].notna() &
        test_df["mask_path"].astype(str).str.strip().ne("") &
        test_df["true_class_index"].ne(3)
    ].copy()

    mask_audit = []

    archive = (
        zipfile.ZipFile(ARCHIVE_PATH, "r")
        if ARCHIVE_PATH.is_file()
        else None
    )

    archive_members = (
        set(archive.namelist())
        if archive is not None
        else set()
    )

    for index, row in mask_candidates.iterrows():

        relative_path = str(row["mask_path"])
        mask_path = PROJECT_ROOT / relative_path

        expected_hash = str(
            row.get("mask_sha256", "")
        ).lower()

        status = "verified"
        recovered = False

        try:

            if not mask_path.is_file():

                if relative_path in archive_members:

                    mask_path.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    mask_path.write_bytes(
                        archive.read(relative_path)
                    )

                    recovered = True

                else:
                    status = "missing"

            if status == "verified":

                if len(expected_hash) != 64:
                    status = "missing_expected_hash"

                else:

                    actual_hash = hashlib.sha256(
                        mask_path.read_bytes()
                    ).hexdigest()

                    if actual_hash != expected_hash:
                        status = "hash_mismatch"

            if status == "verified":

                with Image.open(mask_path) as mask_image:

                    mask_array = np.asarray(mask_image)

                if not np.any(mask_array > 0):
                    status = "empty_mask"

        except Exception as exc:

            status = f"error: {str(exc)}"

        mask_audit.append({
            "row_index": index,
            "sample_id": row["sample_id"],
            "source": row["source"],
            "class_name": row["true_class"],
            "mask_path": relative_path,
            "recovered_from_archive": recovered,
            "status": status
        })

    if archive is not None:
        archive.close()

    mask_audit_df = pd.DataFrame(
        mask_audit,
        columns=[
            "row_index",
            "sample_id",
            "source",
            "class_name",
            "mask_path",
            "recovered_from_archive",
            "status"
        ]
    )

    mask_audit_df.to_csv(
        XAI_DIR / "tumour_mask_integrity_audit.csv",
        index=False
    )

    verified_masks = mask_audit_df[
        mask_audit_df["status"] == "verified"
    ].copy()

    print("\nTUMOUR MASK AUDIT")
    print("Candidate masks:", len(mask_candidates))
    print("Verified nonempty masks:", len(verified_masks))

    if len(mask_audit_df):
        print(
            mask_audit_df["status"]
            .value_counts()
            .to_string()
        )

    # ============================================================
    # 5. CONSTRUCT GRAD-CAM FEATURE EXTRACTOR
    # ============================================================

    backbone = model.get_layer("MobileNetV3Small")

    # Reuse the exact trained classification head.

    head_layers = model.layers[
        model.layers.index(backbone) + 1:
    ]

    feature_input = tf.keras.Input(
        shape=backbone.output_shape[1:]
    )

    x = feature_input

    for layer in head_layers:
        x = layer(x)

    classification_head = tf.keras.Model(
        feature_input,
        x,
        name="original_classification_head"
    )

    print("\nGRAD-CAM ARCHITECTURE")
    print("Backbone:", backbone.name)
    print("Feature map shape:", backbone.output_shape)

    print(
        "Classification head:",
        [layer.name for layer in head_layers]
    )

    # ============================================================
    # 6. ORIGINAL IMAGE PREPROCESSING
    # ============================================================

    def load_mri(path):

        image = tf.io.read_file(str(path))
        image = tf.io.decode_png(image, channels=3)

        image = tf.image.resize(
            image,
            IMAGE_SIZE,
            method="bilinear"
        )

        return tf.cast(image, tf.float32)


    # ============================================================
    # 7. BATCHED GRAD-CAM IMPLEMENTATION
    # ============================================================

    @tf.function(reduce_retracing=True)
    def generate_gradcam(images):

        features = backbone(
            images,
            training=False
        )

        with tf.GradientTape() as tape:

            tape.watch(features)

            logits = classification_head(
                features,
                training=False
            )

            predicted_classes = tf.argmax(
                logits,
                axis=1,
                output_type=tf.int32
            )

            target_scores = tf.gather(
                logits,
                predicted_classes,
                axis=1,
                batch_dims=1
            )

            objective = tf.reduce_sum(
                target_scores
            )

        gradients = tape.gradient(
            objective,
            features
        )

        weights = tf.reduce_mean(
            gradients,
            axis=(1, 2),
            keepdims=True
        )

        cams = tf.reduce_sum(
            features * weights,
            axis=-1
        )

        cams = tf.nn.relu(cams)

        cams = tf.image.resize(
            cams[..., tf.newaxis],
            IMAGE_SIZE,
            method="bilinear"
        )[..., 0]

        maxima = tf.reduce_max(
            cams,
            axis=(1, 2),
            keepdims=True
        )

        cams = tf.math.divide_no_nan(
            cams,
            maxima
        )

        return cams, logits


    # ============================================================
    # 8. SELECT QUALITATIVE EXPLANATION CASES
    # ============================================================

    # Deterministic case selection.
    # Correct cases: first sample ID per class.
    # Errors: highest calibrated confidence.
    # Deferred cases: lowest calibrated confidence.

    qualitative_cases = []

    for class_index in range(4):

        correct_cases = test_df[
            (test_df["true_class_index"] == class_index) &
            test_df["correct"]
        ].sort_values("sample_id")

        if not correct_cases.empty:

            qualitative_cases.append({
                "row_index": int(correct_cases.index[0]),
                "case_type": "correct_prediction"
            })

    high_confidence_errors = test_df[
        ~test_df["correct"]
    ].sort_values(
        ["calibrated_confidence", "sample_id"],
        ascending=[False, True]
    ).head(4)

    for index in high_confidence_errors.index:

        qualitative_cases.append({
            "row_index": int(index),
            "case_type": "high_confidence_error"
        })

    deferred_cases = test_df[
        ~test_df["accepted"]
    ].sort_values(
        ["calibrated_confidence", "sample_id"]
    ).head(4)

    for index in deferred_cases.index:

        qualitative_cases.append({
            "row_index": int(index),
            "case_type": "deferred_prediction"
        })

    qualitative_df = pd.DataFrame(
        qualitative_cases
    ).drop_duplicates(
        subset="row_index"
    )

    qualitative_indices = set(
        qualitative_df["row_index"].astype(int)
    )

    # ============================================================
    # 9. GENERATE EXPLANATIONS FOR ALL TEST IMAGES
    # ============================================================

    # Full test evaluation permits reporting explanation
    # availability, including no-tumour cases.

    all_cams = np.zeros(
        (len(test_df), 224, 224),
        dtype=np.float16
    )

    reconstructed_logits = []

    print("\nGENERATING GRAD-CAM HEATMAPS")

    for start in range(
        0, len(test_df), BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(test_df)
        )

        batch_df = test_df.iloc[start:end]

        images = tf.stack([
            load_mri(PROJECT_ROOT / p)
            for p in batch_df["image_path"]
        ])

        cams, logits = generate_gradcam(images)

        tf.debugging.assert_all_finite(
            cams,
            "Invalid Grad-CAM heatmap"
        )

        all_cams[start:end] = (
            cams.numpy().astype(np.float16)
        )

        reconstructed_logits.append(
            logits.numpy()
        )

        if end % 160 == 0 or end == len(test_df):

            print(
                f"Processed {end}/{len(test_df)} images",
                flush=True
            )

    reconstructed_logits = np.concatenate(
        reconstructed_logits,
        axis=0
    )

    # ============================================================
    # 10. VERIFY EXPLANATION MODEL EQUIVALENCE
    # ============================================================

    reconstructed_predictions = np.argmax(
        reconstructed_logits,
        axis=1
    )

    agreement = np.mean(
        reconstructed_predictions == saved_predictions
    )

    max_logit_difference = float(
        np.max(
            np.abs(
                reconstructed_logits - saved_logits
            )
        )
    )

    print("\nEXPLANATION MODEL EQUIVALENCE")
    print("Prediction agreement:", agreement)
    print("Maximum absolute logit difference:",
          max_logit_difference)

    # Do not silently accept changed target predictions.

    assert agreement == 1.0, (
        "Grad-CAM predictions differ from saved predictions. "
        "Stop and inspect model equivalence."
    )

    np.testing.assert_allclose(
        reconstructed_logits,
        saved_logits,
        atol=1e-3,
        rtol=1e-4
    )

    np.savez_compressed(
        XAI_DIR / "test_gradcam_heatmaps.npz",
        heatmaps=all_cams,
        sample_ids=test_df["sample_id"].astype(str).to_numpy(
            dtype=str
        ),
        predicted_classes=reconstructed_predictions
    )

    # ============================================================
    # 11. LOAD AND ALIGN VERIFIED MASKS
    # ============================================================

    def load_binary_mask(path, image_path):

        with Image.open(image_path) as original_image:
            original_size = original_image.size

        with Image.open(path) as mask_image:

            if mask_image.size != original_size:

                raise ValueError(
                    "Original image and mask dimensions differ"
                )

            mask_array = np.asarray(mask_image)

        if mask_array.ndim == 3:

            # Ignore alpha channels where present.
            mask_array = np.any(
                mask_array[..., :3] > 0,
                axis=-1
            )

        else:

            mask_array = mask_array > 0

        resized = tf.image.resize(
            mask_array.astype(np.float32)[..., None],
            IMAGE_SIZE,
            method="nearest"
        ).numpy()[..., 0]

        return resized > 0.5


    # ============================================================
    # 12. QUANTITATIVE EXPLANATION METRICS
    # ============================================================

    metric_records = []
    alignment_errors = []

    for _, mask_row in verified_masks.iterrows():

        index = int(mask_row["row_index"])

        row = test_df.iloc[index]

        cam = all_cams[index].astype(np.float32)

        try:

            mask = load_binary_mask(
                PROJECT_ROOT / mask_row["mask_path"],
                PROJECT_ROOT / row["image_path"]
            )

            if not mask.any():

                raise ValueError(
                    "Empty mask after resizing"
                )

        except Exception as exc:

            alignment_errors.append({
                "sample_id": row["sample_id"],
                "reason": str(exc)
            })

            continue

        cam_energy = float(cam.sum())

        valid_cam = cam_energy > 0

        if valid_cam:

            # Tie-aware pointing-game score:
            # fraction of maximum-valued pixels
            # lying inside the tumour mask.

            maximum_pixels = cam == cam.max()

            pointing_score = float(
                mask[maximum_pixels].mean()
            )

            energy_inside = float(
                cam[mask].sum() / cam_energy
            )

        else:

            pointing_score = 0.0
            energy_inside = 0.0

        for threshold in CAM_THRESHOLDS:

            predicted_region = (
                cam >= threshold
            )

            intersection = int(
                np.logical_and(
                    predicted_region, mask
                ).sum()
            )

            union = int(
                np.logical_or(
                    predicted_region, mask
                ).sum()
            )

            dice_denominator = (
                predicted_region.sum() +
                mask.sum()
            )

            dice = (
                2 * intersection /
                dice_denominator
            )

            iou = intersection / union

            metric_records.append({
                "sample_id": row["sample_id"],
                "source": row["source"],
                "true_class": row["true_class"],
                "predicted_class": row["predicted_class"],
                "correct_prediction": bool(row["correct"]),
                "accepted_prediction": bool(row["accepted"]),
                "calibrated_confidence": float(
                    row["calibrated_confidence"]
                ),
                "cam_threshold": threshold,
                "valid_nonzero_cam": valid_cam,
                "dice": float(dice),
                "iou": float(iou),
                "pointing_game_score": pointing_score,
                "energy_inside_tumour": energy_inside,
                "tumour_area_fraction": float(mask.mean()),
                "salient_area_fraction": float(
                    predicted_region.mean()
                )
            })

    metrics_df = pd.DataFrame(metric_records)

    pd.DataFrame(
        alignment_errors,
        columns=["sample_id", "reason"]
    ).to_csv(
        XAI_DIR / "mask_alignment_exclusions.csv",
        index=False
    )

    metrics_df.to_csv(
        XAI_DIR / "gradcam_quantitative_metrics.csv",
        index=False
    )

    # ============================================================
    # 13. QUANTITATIVE SUMMARY
    # ============================================================

    metric_columns = [
        "dice",
        "iou",
        "pointing_game_score",
        "energy_inside_tumour",
        "tumour_area_fraction"
    ]

    if not metrics_df.empty:

        primary_metrics = metrics_df[
            metrics_df["cam_threshold"] == 0.50
        ].copy()

        print("\nQUANTITATIVE EXPLANATION RESULTS")
        print("Primary CAM threshold: 0.50")
        print("Evaluated masks:", len(primary_metrics))

        print(
            primary_metrics[metric_columns]
            .agg(["mean", "std", "median"])
            .to_string(
                float_format=lambda x: f"{x:.6f}"
            )
        )

        summary_records = []

        for grouping in [
            "source",
            "true_class",
            "correct_prediction",
            "accepted_prediction"
        ]:

            for group, subset in primary_metrics.groupby(
                grouping
            ):

                record = {
                    "grouping": grouping,
                    "group": str(group),
                    "samples": len(subset)
                }

                for metric in metric_columns:

                    record[f"{metric}_mean"] = (
                        subset[metric].mean()
                    )

                    record[f"{metric}_std"] = (
                        subset[metric].std(ddof=1)
                    )

                summary_records.append(record)

        summary_df = pd.DataFrame(summary_records)

        summary_df.to_csv(
            XAI_DIR / "gradcam_grouped_summary.csv",
            index=False
        )

        print("\nSOURCE AND CLASS EXPLANATION PERFORMANCE")

        print(
            summary_df[
                [
                    "grouping",
                    "group",
                    "samples",
                    "dice_mean",
                    "iou_mean",
                    "pointing_game_score_mean",
                    "energy_inside_tumour_mean"
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

        threshold_summary = (
            metrics_df
            .groupby("cam_threshold")[metric_columns]
            .agg(["mean", "std"])
        )

        threshold_summary.to_csv(
            XAI_DIR / "gradcam_threshold_sensitivity.csv"
        )

        print("\nCAM THRESHOLD SENSITIVITY")

        print(
            metrics_df.groupby("cam_threshold")[
                metric_columns
            ].mean().to_string(
                float_format=lambda x: f"{x:.6f}"
            )
        )

        # Publication-quality quantitative figure.

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.boxplot(
            [
                primary_metrics[m].to_numpy()
                for m in metric_columns[:4]
            ],
            tick_labels=[
                "Dice",
                "IoU",
                "Pointing",
                "Energy"
            ],
            showmeans=True
        )

        ax.set_ylabel("Explanation alignment score")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR / "gradcam_quantitative_evaluation.png",
            dpi=600,
            bbox_inches="tight"
        )

        fig.savefig(
            FIGURE_DIR / "gradcam_quantitative_evaluation.pdf",
            bbox_inches="tight"
        )

        plt.show()
        plt.close(fig)

    else:

        print(
            "\nWARNING: No verified and aligned masks "
            "available for quantitative evaluation."
        )

    # ============================================================
    # 14. QUALITATIVE EXPLANATION FIGURES
    # ============================================================

    verified_mask_lookup = {
        int(row["row_index"]): row["mask_path"]
        for _, row in verified_masks.iterrows()
    }

    for case_type, cases in qualitative_df.groupby(
        "case_type",
        sort=False
    ):

        n = len(cases)

        fig, axes = plt.subplots(
            n,
            4,
            figsize=(12, 3.2 * n),
            squeeze=False
        )

        for plot_row, (_, case) in enumerate(
            cases.iterrows()
        ):

            index = int(case["row_index"])

            row = test_df.iloc[index]

            image = load_mri(
                PROJECT_ROOT / row["image_path"]
            ).numpy() / 255.0

            cam = all_cams[index].astype(np.float32)

            axes[plot_row, 0].imshow(image)

            axes[plot_row, 0].set_title(
                f"Actual: {DISPLAY_NAMES[int(row['true_class_index'])]}"
            )

            axes[plot_row, 1].imshow(
                cam,
                cmap="jet",
                vmin=0,
                vmax=1
            )

            axes[plot_row, 1].set_title(
                "Grad-CAM"
            )

            axes[plot_row, 2].imshow(image)

            axes[plot_row, 2].imshow(
                cam,
                cmap="jet",
                alpha=0.45 * cam,
                vmin=0,
                vmax=1
            )

            predicted_name = DISPLAY_NAMES[
                int(row["predicted_class_index"])
            ]

            confidence = (
                row["calibrated_confidence"] * 100
            )

            axes[plot_row, 2].set_title(
                f"{predicted_name} ({confidence:.2f}%)"
            )

            axes[plot_row, 3].imshow(image)

            mask_available = False

            if index in verified_mask_lookup:

                try:

                    mask = load_binary_mask(
                        PROJECT_ROOT /
                        verified_mask_lookup[index],
                        PROJECT_ROOT /
                        row["image_path"]
                    )

                    if mask.any():

                        axes[plot_row, 3].contour(
                            mask.astype(float),
                            levels=[0.5],
                            colors="lime",
                            linewidths=1.2
                        )

                        mask_available = True

                except Exception:
                    pass

            axes[plot_row, 3].set_title(
                "Tumour annotation"
                if mask_available
                else "No verified annotation"
            )

            for ax in axes[plot_row]:
                ax.axis("off")

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR / f"gradcam_{case_type}.png",
            dpi=600,
            bbox_inches="tight"
        )

        fig.savefig(
            FIGURE_DIR / f"gradcam_{case_type}.pdf",
            bbox_inches="tight"
        )

        plt.show()
        plt.close(fig)

    # Save exact case identifiers.

    qualitative_manifest = qualitative_df.merge(
        test_df.reset_index().rename(
            columns={"index": "row_index"}
        ),
        on="row_index",
        how="left"
    )

    qualitative_manifest.to_csv(
        XAI_DIR / "qualitative_explanation_cases.csv",
        index=False
    )

    # ============================================================
    # 15. EXPLANATION AVAILABILITY AUDIT
    # ============================================================

    nonzero_cams = (
        all_cams.max(axis=(1, 2)) > 0
    )

    availability_df = pd.DataFrame({
        "sample_id": test_df["sample_id"],
        "source": test_df["source"],
        "true_class": test_df["true_class"],
        "predicted_class": test_df["predicted_class"],
        "correct_prediction": test_df["correct"],
        "nonzero_gradcam": nonzero_cams
    })

    availability_df.to_csv(
        XAI_DIR / "gradcam_availability.csv",
        index=False
    )

    print("\nEXPLANATION AVAILABILITY")

    print(
        availability_df.groupby("true_class")[
            "nonzero_gradcam"
        ].agg(["count", "sum", "mean"]).to_string()
    )

    # ============================================================
    # 16. SAVE FINAL XAI CONFIGURATION
    # ============================================================

    elapsed = time.perf_counter() - START_TIME

    configuration = {
        "algorithm": "fedavg",
        "seed": 123,
        "selected_round": 27,
        "checkpoint_sha256": checkpoint_hash,
        "explanation_method": "Grad-CAM",
        "feature_layer": "MobileNetV3Small output",
        "target_class": "predicted_class",
        "target_score": "uncalibrated_class_logit",
        "test_images_explained": len(test_df),
        "nonzero_heatmaps": int(nonzero_cams.sum()),
        "mask_candidates": len(mask_candidates),
        "verified_masks": len(verified_masks),
        "quantitatively_evaluated_masks": (
            int(metrics_df["sample_id"].nunique())
            if not metrics_df.empty else 0
        ),
        "mask_alignment_exclusions": len(alignment_errors),
        "primary_cam_threshold": 0.50,
        "sensitivity_thresholds": CAM_THRESHOLDS,
        "pointing_game_definition": (
            "Fraction of tied maximum heatmap pixels "
            "inside the tumour mask"
        ),
        "zero_heatmap_alignment_score": 0,
        "prediction_agreement": float(agreement),
        "maximum_absolute_logit_difference": (
            max_logit_difference
        ),
        "temperature": TEMPERATURE,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "model_weights_modified": False,
        "retraining_performed": False,
        "elapsed_seconds": elapsed
    }

    with open(
        XAI_DIR / "gradcam_experiment_configuration.json",
        "w"
    ) as f:

        json.dump(configuration, f, indent=2)

    # ============================================================
    # 17. FINAL REPORT
    # ============================================================

    print("\n" + "=" * 70)
    print("FINAL EXPLAINABILITY EXPERIMENT REPORT")
    print("=" * 70)

    print(json.dumps(configuration, indent=2))

    print("\nSaved analysis files:")

    for path in sorted(XAI_DIR.iterdir()):
        print(path.name)

    print("\nSaved figures:")

    for path in sorted(FIGURE_DIR.iterdir()):
        print(path.name)

    print(f"\nTotal elapsed time: {elapsed:.2f} seconds")
    print("Results directory:", XAI_DIR)

    print("\n" + "=" * 70)

    if not metrics_df.empty:

        print("STEP 44 PASSED")
        print("Grad-CAM implementation completed.")
        print("Quantitative explanation evaluation completed.")
        print("Qualitative explanation figures generated.")

    else:

        print("STEP 44 PARTIALLY COMPLETED")
        print("Grad-CAM implementation completed.")
        print("Quantitative evaluation blocked by mask availability.")

    print("Original model predictions preserved.")
    print("Original model weights unchanged.")
    print("No retraining performed.")
    print("=" * 70)
