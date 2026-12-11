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
    # Original notebook cell 129

    # STEP 53C: Nine-model external generalization evaluation
    # Frozen models, frozen cohorts, no parameter optimization

    import os
    import gc
    import json
    import time
    import hashlib
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import matplotlib.pyplot as plt

    from pathlib import Path
    from scipy.special import softmax, logsumexp

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        balanced_accuracy_score,
        roc_auc_score,
        average_precision_score,
        matthews_corrcoef,
        cohen_kappa_score,
        confusion_matrix
    )

    START = time.perf_counter()

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    DRIVE_ROOT = args.research_root

    FINAL_DIR = (
        DRIVE_ROOT / "federated_final/final_experiments"
    )

    EXTERNAL_DIR = DRIVE_ROOT / "external_validation"

    FREEZE_DIR = EXTERNAL_DIR / "frozen_external_cohort"

    IMAGE_DIR = args.external_root / "dataset"

    RESULT_DIR = EXTERNAL_DIR / "nine_model_external_evaluation"

    FIGURE_DIR = RESULT_DIR / "figures"

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    CLASS_NAMES = [
        "glioma", "meningioma", "pituitary", "notumor"
    ]

    ALGORITHMS = ["centralized", "fedavg", "fedprox"]

    SEEDS = [42, 123, 2026]

    THRESHOLDS = [6, 8, 10]

    BATCH_SIZE = 32

    TEMPERATURE = 1.3641760447751972

    CONFIDENCE_THRESHOLD = 0.878

    EXPECTED_PRIMARY_HASH = (
        "f18f15abff5ba723a7921252aca1104e374"
        "3c65240a41109f1b254aa055a4bd6"
    )

    def sha256_file(path):
        return hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()

    print("=" * 75)
    print("NINE-MODEL EXTERNAL GENERALIZATION EVALUATION")
    print("=" * 75)

    # ============================================================
    # 2. VERIFY FROZEN COHORTS
    # ============================================================

    protocol = json.loads(
        (
            FREEZE_DIR /
            "external_evaluation_protocol.json"
        ).read_text()
    )

    assert protocol["manifest_frozen"]

    assert not protocol[
        "external_parameter_optimization_allowed"
    ]

    assert not protocol[
        "external_model_selection_allowed"
    ]

    registry = pd.read_csv(
        FREEZE_DIR / "frozen_manifest_registry.csv"
    )

    cohorts = {}

    expected_sizes = {
        6: 3079,
        8: 2421,
        10: 1422
    }

    for threshold in THRESHOLDS:

        path = (
            FREEZE_DIR /
            f"external_cohort_phash_gt{threshold}.csv"
        )

        registered_hash = registry.loc[
            registry["screening_threshold"] == threshold,
            "sha256"
        ].iloc[0]

        assert sha256_file(path) == registered_hash

        cohort = pd.read_csv(path)

        assert len(cohort) == expected_sizes[threshold]

        assert cohort["sample_id"].is_unique

        assert cohort["class_name"].nunique() == 4

        assert not cohort["any_exact_overlap"].any()

        assert (
            cohort["minimum_original_phash_distance"]
            > threshold
        ).all()

        assert np.array_equal(
            cohort["class_index"].to_numpy(),
            cohort["class_name"].map(
                {c: i for i, c in enumerate(CLASS_NAMES)}
            ).to_numpy()
        )

        cohorts[threshold] = cohort

        print(
            f"Cohort distance > {threshold}: "
            f"{len(cohort)} images | VERIFIED"
        )

    primary_path = (
        FREEZE_DIR / "external_cohort_phash_gt6.csv"
    )

    assert sha256_file(primary_path) == EXPECTED_PRIMARY_HASH

    primary = cohorts[6].copy().reset_index(drop=True)

    for threshold in [8, 10]:

        assert set(
            cohorts[threshold]["sample_id"]
        ).issubset(
            set(primary["sample_id"])
        )

    # ============================================================
    # 3. VERIFY EXTERNAL IMAGE INTEGRITY
    # ============================================================

    for _, row in primary.iterrows():

        path = IMAGE_DIR / row["image_path"]

        assert path.is_file(), str(path)

        assert sha256_file(path) == row["byte_sha256"], (
            "Image integrity mismatch",
            row["sample_id"]
        )

    print("\nPrimary external image integrity: VERIFIED")

    # ============================================================
    # 4. LOCATE AND VERIFY ALL NINE CHECKPOINTS
    # ============================================================

    checkpoint_registry = []

    for algorithm in ALGORITHMS:

        for seed in SEEDS:

            experiment_name = f"{algorithm}_seed{seed}"

            if algorithm == "centralized":

                candidates = [
                    FINAL_DIR / "centralized_baseline" /
                    experiment_name / "best_model.keras",

                    FINAL_DIR / "centralized_baseline" /
                    f"seed{seed}" / "best_model.keras"
                ]

            else:

                candidates = [
                    FINAL_DIR / experiment_name /
                    "best_model.keras"
                ]

            existing = [
                p for p in candidates if p.is_file()
            ]

            if not existing and algorithm == "centralized":

                matches = list(
                    (
                        FINAL_DIR / "centralized_baseline"
                    ).rglob("best_model.keras")
                )

                existing = [
                    p for p in matches
                    if any(
                        part in {
                            f"seed{seed}",
                            f"seed_{seed}",
                            experiment_name
                        }
                        for part in p.parts
                    )
                ]

            assert len(existing) == 1, (
                experiment_name,
                "Checkpoint location requires review",
                existing
            )

            path = existing[0]

            checkpoint_registry.append({
                "algorithm": algorithm,
                "seed": seed,
                "experiment_name": experiment_name,
                "checkpoint_path": str(path),
                "checkpoint_sha256": sha256_file(path)
            })

            print(f"{experiment_name}: CHECKPOINT FOUND")

    checkpoint_df = pd.DataFrame(checkpoint_registry)

    # Cross-check the exact deployed checkpoint.

    deployed_hash = checkpoint_df.loc[
        checkpoint_df["experiment_name"] == "fedavg_seed123",
        "checkpoint_sha256"
    ].iloc[0]

    assert deployed_hash == (
        "fc12a14da1ae558cf126a25035c24048e92"
        "d4568bc0998205c3d7766437b980b"
    )

    checkpoint_df.to_csv(
        RESULT_DIR / "external_checkpoint_registry.csv",
        index=False
    )

    # ============================================================
    # 5. ORIGINAL PREPROCESSING PIPELINE
    # ============================================================

    paths = [
        str(IMAGE_DIR / p)
        for p in primary["image_path"]
    ]

    y_true = primary["class_index"].to_numpy(
        dtype=np.int32
    )

    def load_image(path, label):

        image = tf.io.read_file(path)

        image = tf.io.decode_png(
            image, channels=3
        )

        image = tf.image.resize(
            image, (224, 224)
        )

        image = tf.cast(image, tf.float32)

        return image, tf.cast(label, tf.int32)

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, y_true)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    # Cache preprocessed external images in High-RAM.
    dataset = dataset.cache().prefetch(
        tf.data.AUTOTUNE
    )

    # Confirm order and input range.

    first_images, first_labels = next(iter(dataset))

    assert first_images.shape[1:] == (224, 224, 3)

    assert float(tf.reduce_min(first_images)) >= 0

    assert float(tf.reduce_max(first_images)) <= 255

    print("\nOriginal preprocessing pipeline: VERIFIED")

    # ============================================================
    # 6. EVALUATION FUNCTIONS
    # ============================================================

    def calculate_metrics(y, logits):

        probabilities = softmax(logits, axis=1)

        predictions = probabilities.argmax(axis=1)

        onehot = np.eye(4)[y]

        cm = confusion_matrix(
            y, predictions, labels=np.arange(4)
        )

        tp = np.diag(cm)

        fn = cm.sum(axis=1) - tp

        fp = cm.sum(axis=0) - tp

        tn = cm.sum() - tp - fn - fp

        specificity = tn / np.maximum(tn + fp, 1)

        npv = tn / np.maximum(tn + fn, 1)

        nll = np.mean(
            logsumexp(logits, axis=1) -
            logits[np.arange(len(y)), y]
        )

        return {
            "samples": len(y),

            "accuracy": accuracy_score(y, predictions),

            "macro_precision": precision_score(
                y, predictions, labels=np.arange(4),
                average="macro", zero_division=0
            ),

            "macro_recall": recall_score(
                y, predictions, labels=np.arange(4),
                average="macro", zero_division=0
            ),

            "macro_f1": f1_score(
                y, predictions, labels=np.arange(4),
                average="macro", zero_division=0
            ),

            "weighted_f1": f1_score(
                y, predictions,
                average="weighted", zero_division=0
            ),

            "balanced_accuracy": balanced_accuracy_score(
                y, predictions
            ),

            "macro_specificity": float(
                specificity.mean()
            ),

            "macro_npv": float(npv.mean()),

            "macro_roc_auc": roc_auc_score(
                onehot, probabilities,
                average="macro"
            ),

            "macro_average_precision":
                average_precision_score(
                    onehot, probabilities,
                    average="macro"
                ),

            "mcc": matthews_corrcoef(y, predictions),

            "cohen_kappa": cohen_kappa_score(
                y, predictions
            ),

            "test_loss": float(nll)
        }


    def calculate_classwise(y, logits):

        probabilities = softmax(logits, axis=1)

        predictions = probabilities.argmax(axis=1)

        cm = confusion_matrix(
            y, predictions, labels=np.arange(4)
        )

        rows = []

        for i, class_name in enumerate(CLASS_NAMES):

            tp = cm[i, i]

            fn = cm[i, :].sum() - tp

            fp = cm[:, i].sum() - tp

            tn = cm.sum() - tp - fn - fp

            rows.append({
                "class_name": class_name,
                "support": int(tp + fn),

                "precision": tp / max(tp + fp, 1),

                "sensitivity": tp / max(tp + fn, 1),

                "specificity": tn / max(tn + fp, 1),

                "f1_score":
                    2 * tp / max(2 * tp + fp + fn, 1),

                "roc_auc": roc_auc_score(
                    y == i, probabilities[:, i]
                ),

                "average_precision":
                    average_precision_score(
                        y == i, probabilities[:, i]
                    )
            })

        return rows, cm

    # ============================================================
    # 7. EXTERNAL INFERENCE
    # ============================================================

    overall_records = []
    classwise_records = []
    inference_records = []

    primary_ids = primary["sample_id"].to_numpy()

    subset_masks = {
        threshold: primary["sample_id"].isin(
            cohorts[threshold]["sample_id"]
        ).to_numpy()
        for threshold in THRESHOLDS
    }

    for record in checkpoint_registry:

        algorithm = record["algorithm"]

        seed = record["seed"]

        name = record["experiment_name"]

        model_dir = RESULT_DIR / name

        model_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "-" * 75)
        print("Evaluating:", name)

        model_start = time.perf_counter()

        tf.keras.backend.clear_session()

        model = tf.keras.models.load_model(
            record["checkpoint_path"],
            compile=False
        )

        assert model.count_params() == 1013492

        assert model.input_shape[1:] == (224, 224, 3)

        assert model.output_shape[-1] == 4

        logits_batches = []
        labels_batches = []

        for images, labels in dataset:

            batch_logits = model(
                images, training=False
            ).numpy()

            logits_batches.append(batch_logits)

            labels_batches.append(labels.numpy())

        logits = np.concatenate(logits_batches)

        observed_labels = np.concatenate(
            labels_batches
        )

        assert logits.shape == (3079, 4)

        assert np.isfinite(logits).all()

        assert np.array_equal(
            observed_labels, y_true
        )

        probabilities = softmax(logits, axis=1)

        predictions = probabilities.argmax(axis=1)

        np.savez_compressed(
            model_dir / "external_inference_outputs.npz",
            logits=logits,
            probabilities=probabilities,
            y_true=y_true,
            y_pred=predictions,
            sample_ids=primary_ids.astype(str)
        )

        prediction_df = primary.copy()

        prediction_df["predicted_class_index"] = (
            predictions
        )

        prediction_df["predicted_class"] = [
            CLASS_NAMES[i] for i in predictions
        ]

        prediction_df["correct"] = (
            predictions == y_true
        )

        prediction_df["confidence"] = (
            probabilities.max(axis=1)
        )

        for i, class_name in enumerate(CLASS_NAMES):

            prediction_df[f"logit_{class_name}"] = (
                logits[:, i]
            )

            prediction_df[f"prob_{class_name}"] = (
                probabilities[:, i]
            )

        prediction_df.to_csv(
            model_dir / "external_predictions.csv",
            index=False
        )

        for threshold in THRESHOLDS:

            mask = subset_masks[threshold]

            subset_y = y_true[mask]

            subset_logits = logits[mask]

            metrics = calculate_metrics(
                subset_y, subset_logits
            )

            overall_records.append({
                "algorithm": algorithm,
                "seed": seed,
                "screening_threshold": threshold,
                **metrics
            })

            class_rows, cm = calculate_classwise(
                subset_y, subset_logits
            )

            for row in class_rows:

                classwise_records.append({
                    "algorithm": algorithm,
                    "seed": seed,
                    "screening_threshold": threshold,
                    **row
                })

            pd.DataFrame(
                cm,
                index=CLASS_NAMES,
                columns=CLASS_NAMES
            ).to_csv(
                model_dir /
                f"confusion_matrix_gt{threshold}.csv"
            )

            print(
                f"pHash > {threshold} | "
                f"N={len(subset_y)} | "
                f"Accuracy={metrics['accuracy']:.6f} | "
                f"Macro-F1={metrics['macro_f1']:.6f} | "
                f"AUC={metrics['macro_roc_auc']:.6f}"
            )

        elapsed = time.perf_counter() - model_start

        inference_records.append({
            **record,
            "primary_samples": len(primary),
            "elapsed_seconds": elapsed,
            "checkpoint_unchanged": (
                sha256_file(record["checkpoint_path"])
                == record["checkpoint_sha256"]
            )
        })

        assert inference_records[-1][
            "checkpoint_unchanged"
        ]

        print(f"Completed in {elapsed:.2f} seconds")

        del model

        gc.collect()

    # ============================================================
    # 8. SAVE NINE-MODEL COMPARISON
    # ============================================================

    overall = pd.DataFrame(overall_records)

    classwise = pd.DataFrame(classwise_records)

    inference_audit = pd.DataFrame(inference_records)

    assert len(overall) == 27

    assert len(classwise) == 108

    assert len(inference_audit) == 9

    assert inference_audit[
        "checkpoint_unchanged"
    ].all()

    overall.to_csv(
        RESULT_DIR / "nine_model_external_metrics.csv",
        index=False
    )

    classwise.to_csv(
        RESULT_DIR / "nine_model_external_classwise.csv",
        index=False
    )

    inference_audit.to_csv(
        RESULT_DIR / "external_inference_audit.csv",
        index=False
    )

    metric_columns = [
        c for c in overall.columns
        if c not in {
            "algorithm", "seed",
            "screening_threshold", "samples"
        }
    ]

    summary = (
        overall.groupby(
            ["algorithm", "screening_threshold"]
        )[metric_columns]
        .agg(["mean", "std"])
    )

    summary.to_csv(
        RESULT_DIR / "external_algorithm_mean_std.csv"
    )

    print("\n" + "=" * 75)
    print("PRIMARY EXTERNAL COHORT RESULTS")
    print("=" * 75)

    print(
        overall.loc[
            overall["screening_threshold"] == 6,
            [
                "algorithm", "seed", "samples",
                "accuracy", "macro_f1",
                "macro_roc_auc",
                "macro_average_precision", "mcc"
            ]
        ].round(6).to_string(index=False)
    )

    print("\nALGORITHM SCREENING SENSITIVITY")

    print(
        summary[
            ["accuracy", "macro_f1", "macro_roc_auc"]
        ].round(6).to_string()
    )

    # ============================================================
    # 9. COMPARE INTERNAL AND EXTERNAL PERFORMANCE
    # ============================================================

    INTERNAL_DIR = (
        FINAL_DIR / "final_test_evaluation" /
        "nine_model_comparison"
    )

    # Locate the existing nine-model results table
    # without assuming an unverified filename.

    internal_candidates = []

    for path in INTERNAL_DIR.glob("*.csv"):

        frame = pd.read_csv(path)

        required = {
            "algorithm", "seed", "accuracy",
            "macro_f1", "macro_roc_auc"
        }

        if required.issubset(frame.columns) and len(frame) == 9:

            if frame["algorithm"].nunique() == 3:

                internal_candidates.append((path, frame))

    if internal_candidates:

        internal_path, internal = internal_candidates[0]

        # Ensure alternative matching tables agree.
        for other_path, other in internal_candidates[1:]:

            cols = [
                "algorithm", "seed",
                "accuracy", "macro_f1", "macro_roc_auc"
            ]

            a = internal[cols].sort_values(
                ["algorithm", "seed"]
            ).reset_index(drop=True)

            b = other[cols].sort_values(
                ["algorithm", "seed"]
            ).reset_index(drop=True)

            pd.testing.assert_frame_equal(
                a, b, check_exact=False
            )

        external_primary = overall[
            overall["screening_threshold"] == 6
        ]

        comparison = internal[
            [
                "algorithm", "seed", "accuracy",
                "macro_f1", "macro_roc_auc"
            ]
        ].merge(
            external_primary[
                [
                    "algorithm", "seed", "accuracy",
                    "macro_f1", "macro_roc_auc"
                ]
            ],
            on=["algorithm", "seed"],
            suffixes=("_internal", "_external"),
            validate="one_to_one"
        )

        assert len(comparison) == 9

        for metric in [
            "accuracy", "macro_f1", "macro_roc_auc"
        ]:

            comparison[f"{metric}_external_minus_internal"] = (
                comparison[f"{metric}_external"] -
                comparison[f"{metric}_internal"]
            )

        comparison.to_csv(
            RESULT_DIR /
            "internal_external_generalization_comparison.csv",
            index=False
        )

        print("\nINTERNAL-EXTERNAL MACRO-F1 COMPARISON")

        print(
            comparison[
                [
                    "algorithm", "seed",
                    "macro_f1_internal",
                    "macro_f1_external",
                    "macro_f1_external_minus_internal"
                ]
            ].round(6).to_string(index=False)
        )

        internal_comparison_completed = True

    else:

        print(
            "\nInternal comparison table not automatically "
            "identified. External results remain saved."
        )

        internal_comparison_completed = False

    # ============================================================
    # 10. FROZEN CALIBRATION AND UNCERTAINTY POLICY
    # ============================================================

    selected = np.load(
        RESULT_DIR / "fedavg_seed123" /
        "external_inference_outputs.npz"
    )

    assert np.array_equal(
        selected["y_true"], y_true
    )

    assert np.array_equal(
        selected["sample_ids"],
        primary_ids.astype(str)
    )

    raw_logits = selected["logits"].astype(np.float64)

    raw_probs = softmax(raw_logits, axis=1)

    calibrated_probs = softmax(
        raw_logits / TEMPERATURE, axis=1
    )

    predictions = calibrated_probs.argmax(axis=1)

    assert np.array_equal(
        predictions, raw_probs.argmax(axis=1)
    )

    confidence = calibrated_probs.max(axis=1)

    accepted = confidence >= CONFIDENCE_THRESHOLD

    correct = predictions == y_true

    def calibration_metrics(y, probs):

        conf = probs.max(axis=1)

        pred = probs.argmax(axis=1)

        correct_local = pred == y

        ece = 0.0

        edges = np.linspace(0, 1, 16)

        for i in range(15):

            mask = (
                (conf >= edges[i]) &
                (
                    (conf < edges[i+1])
                    if i < 14
                    else (conf <= edges[i+1])
                )
            )

            if mask.any():

                ece += (
                    mask.mean() *
                    abs(
                        correct_local[mask].mean() -
                        conf[mask].mean()
                    )
                )

        return {
            "ece": float(ece),

            "brier_score": float(
                np.mean(
                    np.sum(
                        (probs - np.eye(4)[y])**2,
                        axis=1
                    )
                )
            ),

            "nll": float(
                -np.log(
                    np.clip(
                        probs[np.arange(len(y)), y],
                        1e-15, 1.0
                    )
                ).mean()
            ),

            "mean_confidence": float(conf.mean())
        }

    calibration_records = []
    policy_records = []
    policy_class_records = []

    for threshold in THRESHOLDS:

        mask = subset_masks[threshold]

        for stage, probs in [
            ("uncalibrated", raw_probs),
            ("temperature_scaled", calibrated_probs)
        ]:

            calibration_records.append({
                "screening_threshold": threshold,
                "stage": stage,
                "samples": int(mask.sum()),
                **calibration_metrics(
                    y_true[mask], probs[mask]
                )
            })

        n = int(mask.sum())

        n_accepted = int((mask & accepted).sum())

        n_deferred = n - n_accepted

        accepted_errors = int(
            (mask & accepted & ~correct).sum()
        )

        deferred_errors = int(
            (mask & ~accepted & ~correct).sum()
        )

        total_errors = accepted_errors + deferred_errors

        accepted_correct = n_accepted - accepted_errors

        selective_accuracy = (
            accepted_correct / n_accepted
            if n_accepted else np.nan
        )

        policy_records.append({
            "screening_threshold": threshold,
            "samples": n,
            "temperature": TEMPERATURE,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "accepted_samples": n_accepted,
            "deferred_samples": n_deferred,
            "coverage": n_accepted / n,
            "selective_accuracy": selective_accuracy,
            "accepted_errors": accepted_errors,
            "deferred_errors": deferred_errors,
            "total_errors": total_errors,

            "error_capture_rate": (
                deferred_errors / total_errors
                if total_errors else np.nan
            ),

            "accepted_tumour_as_notumor": int(
                (
                    mask & accepted &
                    (y_true != 3) &
                    (predictions == 3)
                ).sum()
            ),

            "coverage_target_met": (
                n_accepted / n >= 0.80
            ),

            "selective_accuracy_target_met": (
                selective_accuracy >= 0.99
            )
        })

        for i, class_name in enumerate(CLASS_NAMES):

            class_mask = mask & (y_true == i)

            class_accepted = class_mask & accepted

            class_errors = class_accepted & ~correct

            policy_class_records.append({
                "screening_threshold": threshold,
                "class_name": class_name,
                "samples": int(class_mask.sum()),
                "accepted": int(class_accepted.sum()),
                "deferred": int(
                    (class_mask & ~accepted).sum()
                ),

                "coverage": (
                    class_accepted.sum() /
                    class_mask.sum()
                ),

                "accepted_errors": int(
                    class_errors.sum()
                ),

                "selective_accuracy": (
                    (class_accepted & correct).sum() /
                    class_accepted.sum()
                    if class_accepted.any()
                    else np.nan
                )
            })

    calibration_df = pd.DataFrame(calibration_records)

    policy_df = pd.DataFrame(policy_records)

    policy_class_df = pd.DataFrame(policy_class_records)

    calibration_df.to_csv(
        RESULT_DIR / "external_calibration_transfer.csv",
        index=False
    )

    policy_df.to_csv(
        RESULT_DIR / "external_frozen_policy_performance.csv",
        index=False
    )

    policy_class_df.to_csv(
        RESULT_DIR / "external_classwise_policy.csv",
        index=False
    )

    decisions = primary.copy()

    decisions["predicted_class_index"] = predictions

    decisions["calibrated_confidence"] = confidence

    decisions["correct"] = correct

    decisions["accepted"] = accepted

    for i, class_name in enumerate(CLASS_NAMES):

        decisions[f"calibrated_prob_{class_name}"] = (
            calibrated_probs[:, i]
        )

    decisions.to_csv(
        RESULT_DIR / "external_uncertainty_decisions.csv",
        index=False
    )

    print("\nEXTERNAL CALIBRATION TRANSFER")

    print(
        calibration_df.round(6).to_string(index=False)
    )

    print("\nFROZEN UNCERTAINTY POLICY PERFORMANCE")

    print(
        policy_df.round(6).to_string(index=False)
    )

    print("\nPRIMARY CLASS-WISE UNCERTAINTY POLICY")

    print(
        policy_class_df[
            policy_class_df["screening_threshold"] == 6
        ].round(6).to_string(index=False)
    )

    # ============================================================
    # 11. PUBLICATION FIGURES
    # ============================================================

    fig, ax = plt.subplots(figsize=(8, 5))

    for algorithm in ALGORITHMS:

        values = (
            overall[
                overall["algorithm"] == algorithm
            ]
            .groupby("screening_threshold")["macro_f1"]
            .agg(["mean", "std"])
            .reindex(THRESHOLDS)
        )

        ax.errorbar(
            THRESHOLDS,
            values["mean"],
            yerr=values["std"],
            marker="o",
            capsize=4,
            label=algorithm
        )

    ax.set_xticks(THRESHOLDS)

    ax.set_xlabel(
        "Minimum permitted pHash distance (strictly greater)"
    )

    ax.set_ylabel("Macro-F1")

    ax.set_title(
        "External performance under overlap screening"
    )

    ax.grid(alpha=0.2)

    ax.legend()

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIGURE_DIR /
            f"external_screening_sensitivity.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.show()
    plt.close(fig)

    # Selected model confusion matrix.

    cm = confusion_matrix(
        y_true, predictions, labels=np.arange(4)
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, cmap="Blues")

    fig.colorbar(im, ax=ax)

    for i in range(4):

        for j in range(4):

            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                )
            )

    ax.set_xticks(range(4))
    ax.set_yticks(range(4))

    ax.set_xticklabels(CLASS_NAMES, rotation=25)
    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")

    ax.set_title(
        "FedAvg seed 123: external primary cohort"
    )

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIGURE_DIR /
            f"external_selected_confusion_matrix.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.show()
    plt.close(fig)

    # ============================================================
    # 12. FINAL EXPERIMENTAL AUDIT
    # ============================================================

    for record in checkpoint_registry:

        assert sha256_file(
            record["checkpoint_path"]
        ) == record["checkpoint_sha256"]

    assert sha256_file(primary_path) == EXPECTED_PRIMARY_HASH

    audit = {
        "dataset": "BDNeuro-MRI Version 7",
        "evaluation_type":
            "Overlap-screened cross-dataset evaluation",

        "primary_cohort_samples": 3079,

        "sensitivity_cohort_samples": {
            "gt8": 2421,
            "gt10": 1422
        },

        "models_evaluated": 9,

        "primary_image_predictions": 3079 * 9,

        "model_cohort_comparisons": len(overall),

        "classwise_comparisons": len(classwise),

        "all_checkpoints_unchanged": True,

        "primary_manifest_sha256": EXPECTED_PRIMARY_HASH,

        "temperature": TEMPERATURE,

        "confidence_threshold": CONFIDENCE_THRESHOLD,

        "external_recalibration_performed": False,

        "external_threshold_optimization_performed": False,

        "external_model_selection_performed": False,

        "internal_external_comparison_completed":
            internal_comparison_completed,

        "patient_level_independence_established": False,

        "independent_clinical_validation_established": False,

        "clinical_safety_validated": False,

        "training_performed": False,

        "tensorflow_version": tf.__version__,

        "keras_version": tf.keras.__version__,

        "elapsed_seconds": time.perf_counter() - START
    }

    with open(
        RESULT_DIR / "external_evaluation_audit.json",
        "w"
    ) as f:

        json.dump(audit, f, indent=2)

    print("\n" + "=" * 75)
    print("FINAL EXTERNAL EVALUATION REPORT")
    print("=" * 75)

    print("Models evaluated: 9/9")

    print("Primary cohort: 3079 images")

    print("Sensitivity cohorts: 2421 and 1422 images")

    print("Model-cohort comparisons:", len(overall))

    print("All original checkpoints: UNCHANGED")

    print("Frozen external manifest: UNCHANGED")

    print("Results directory:", RESULT_DIR)

    print(
        "Elapsed time:",
        round(time.perf_counter() - START, 2),
        "seconds"
    )

    print("\n" + "=" * 75)
    print("STEP 53C PASSED")
    print("External model evaluation completed.")
    print("Screening sensitivity analysis completed.")
    print("Frozen calibration transfer evaluated.")
    print("Frozen uncertainty policy evaluated.")
    print("No external parameter optimization performed.")
    print("No retraining performed.")
    print("Manuscript preparation not commenced.")
    print("=" * 75)
