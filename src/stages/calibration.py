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
    # Original notebook cell 98

    # STEP 43G.1: Baseline calibration and uncertainty analysis

    import numpy as np
    import pandas as pd
    import json

    from pathlib import Path
    from scipy.special import logsumexp
    from sklearn.metrics import roc_auc_score

    # 1. Configuration

    DRIVE_ROOT = args.research_root

    FINAL_DIR = (
        DRIVE_ROOT /
        "federated_final/final_experiments"
    )

    TEST_EVAL_DIR = (
        FINAL_DIR / "final_test_evaluation"
    )

    CALIBRATION_DIR = (
        TEST_EVAL_DIR / "calibration_analysis"
    )

    CALIBRATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    EXPERIMENTS = [
        ("fedavg", 42),
        ("fedavg", 123),
        ("fedavg", 2026),
        ("fedprox", 42),
        ("fedprox", 123),
        ("fedprox", 2026)
    ]

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    N_BINS = 15

    CONFIDENCE_THRESHOLDS = [
        0.50,
        0.60,
        0.70,
        0.80,
        0.85,
        0.90,
        0.95,
        0.99
    ]

    # 2. Calibration measurement function

    def calibration_metrics(
        y_true,
        probabilities,
        n_bins=15
    ):

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        confidence = np.max(
            probabilities,
            axis=1
        )

        correctness = (
            predictions == y_true
        ).astype(float)

        bin_edges = np.linspace(
            0.0,
            1.0,
            n_bins + 1
        )

        ece = 0.0
        mce = 0.0

        bin_records = []

        for i in range(n_bins):

            lower = bin_edges[i]
            upper = bin_edges[i + 1]

            if i == n_bins - 1:

                mask = (
                    (confidence >= lower) &
                    (confidence <= upper)
                )

            else:

                mask = (
                    (confidence >= lower) &
                    (confidence < upper)
                )

            count = int(mask.sum())

            if count > 0:

                bin_accuracy = float(
                    correctness[mask].mean()
                )

                bin_confidence = float(
                    confidence[mask].mean()
                )

                gap = abs(
                    bin_accuracy - bin_confidence
                )

                ece += (
                    count / len(y_true)
                ) * gap

                mce = max(mce, gap)

            else:

                bin_accuracy = np.nan
                bin_confidence = np.nan
                gap = np.nan

            bin_records.append({
                "bin": i + 1,
                "lower_bound": lower,
                "upper_bound": upper,
                "samples": count,
                "mean_confidence": bin_confidence,
                "observed_accuracy": bin_accuracy,
                "absolute_calibration_gap": gap
            })

        assert sum(
            r["samples"] for r in bin_records
        ) == len(y_true)

        return ece, mce, bin_records


    # 3. Prepare result containers

    calibration_records = []
    reliability_records = []
    threshold_records = []
    risk_coverage_records = []
    error_records = []

    reference_labels = None

    print("=" * 70)
    print("BASELINE CALIBRATION AND UNCERTAINTY EVALUATION")
    print("=" * 70)

    # 4. Evaluate saved outputs for all six models

    for algorithm, seed in EXPERIMENTS:

        experiment_name = f"{algorithm}_seed{seed}"

        result_dir = (
            TEST_EVAL_DIR / experiment_name
        )

        with np.load(
            result_dir / "test_inference_outputs.npz"
        ) as data:

            y_true = data["y_true"].astype(int)
            y_pred = data["y_pred"].astype(int)

            logits = data["logits"].astype(
                np.float64
            )

            probabilities = data[
                "probabilities"
            ].astype(np.float64)

        prediction_df = pd.read_csv(
            result_dir / "test_predictions.csv"
        )

        assert len(y_true) == 1080
        assert logits.shape == (1080, 4)
        assert probabilities.shape == (1080, 4)

        assert np.isfinite(logits).all()
        assert np.isfinite(probabilities).all()

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(len(y_true)),
            atol=1e-6
        )

        np.testing.assert_array_equal(
            y_pred,
            np.argmax(probabilities, axis=1)
        )

        np.testing.assert_array_equal(
            y_true,
            prediction_df[
                "true_class_index"
            ].to_numpy()
        )

        if reference_labels is None:

            reference_labels = y_true.copy()

        else:

            np.testing.assert_array_equal(
                reference_labels,
                y_true
            )

        confidence = probabilities.max(axis=1)

        correct = y_pred == y_true
        incorrect = ~correct

        # 4A. Calibration errors

        ece, mce, bin_records = (
            calibration_metrics(
                y_true,
                probabilities,
                n_bins=N_BINS
            )
        )

        for record in bin_records:

            record["algorithm"] = algorithm
            record["seed"] = seed

            reliability_records.append(record)

        # 4B. Multiclass Brier score
        # Unscaled sum over the four classes.

        one_hot = np.eye(4)[y_true]

        brier_score = float(
            np.mean(
                np.sum(
                    (probabilities - one_hot) ** 2,
                    axis=1
                )
            )
        )

        # 4C. Numerically stable NLL from logits

        nll = float(
            np.mean(
                logsumexp(logits, axis=1) -
                logits[
                    np.arange(len(y_true)),
                    y_true
                ]
            )
        )

        # 4D. Predictive entropy

        safe_probabilities = np.clip(
            probabilities,
            1e-15,
            1.0
        )

        entropy = -np.sum(
            probabilities *
            np.log(safe_probabilities),
            axis=1
        )

        normalized_entropy = (
            entropy / np.log(4)
        )

        # 4E. Error-detection AUROC
        # Higher uncertainty should indicate errors.

        error_detection_auc = roc_auc_score(
            incorrect.astype(int),
            1.0 - confidence
        )

        entropy_detection_auc = roc_auc_score(
            incorrect.astype(int),
            normalized_entropy
        )

        # 4F. Risk-coverage curve
        # Identical confidence scores are grouped
        # to avoid arbitrary tie-breaking.

        order = np.argsort(
            -confidence,
            kind="stable"
        )

        sorted_confidence = confidence[order]

        sorted_errors = (
            incorrect[order].astype(int)
        )

        cumulative_errors = np.cumsum(
            sorted_errors
        )

        endpoints = np.r_[
            np.flatnonzero(
                sorted_confidence[:-1] !=
                sorted_confidence[1:]
            ),
            len(y_true) - 1
        ]

        accepted_counts = endpoints + 1

        coverage = (
            accepted_counts / len(y_true)
        )

        selective_risk = (
            cumulative_errors[endpoints] /
            accepted_counts
        )

        # Right-endpoint step integration

        coverage_increments = np.diff(
            np.r_[0.0, coverage]
        )

        aurc = float(
            np.sum(
                coverage_increments *
                selective_risk
            )
        )

        for j, endpoint in enumerate(endpoints):

            risk_coverage_records.append({
                "algorithm": algorithm,
                "seed": seed,
                "accepted_samples": int(
                    accepted_counts[j]
                ),
                "coverage": float(
                    coverage[j]
                ),
                "selective_risk": float(
                    selective_risk[j]
                ),
                "selective_accuracy": float(
                    1.0 - selective_risk[j]
                ),
                "confidence_threshold": float(
                    sorted_confidence[endpoint]
                )
            })

        # 4G. Fixed confidence threshold analysis

        for threshold in CONFIDENCE_THRESHOLDS:

            accepted = confidence >= threshold
            deferred = ~accepted

            accepted_count = int(
                accepted.sum()
            )

            deferred_count = int(
                deferred.sum()
            )

            accepted_errors = int(
                (accepted & incorrect).sum()
            )

            deferred_errors = int(
                (deferred & incorrect).sum()
            )

            accepted_accuracy = (
                float(correct[accepted].mean())
                if accepted_count > 0
                else np.nan
            )

            threshold_records.append({
                "algorithm": algorithm,
                "seed": seed,
                "confidence_threshold": threshold,
                "accepted_samples": accepted_count,
                "deferred_samples": deferred_count,
                "coverage": (
                    accepted_count / len(y_true)
                ),
                "selective_accuracy": accepted_accuracy,
                "selective_risk": (
                    accepted_errors / accepted_count
                    if accepted_count > 0
                    else np.nan
                ),
                "accepted_errors": accepted_errors,
                "deferred_errors": deferred_errors,
                "error_capture_rate": (
                    deferred_errors / incorrect.sum()
                )
            })

        # 4H. Record all misclassified images

        error_df = prediction_df.loc[
            incorrect,
            [
                "sample_id",
                "source",
                "image_path",
                "true_class_index",
                "predicted_class_index"
            ]
        ].copy()

        error_df["algorithm"] = algorithm
        error_df["seed"] = seed

        error_df["confidence"] = (
            confidence[incorrect]
        )

        error_df["normalized_entropy"] = (
            normalized_entropy[incorrect]
        )

        error_df["true_class"] = [
            CLASS_NAMES[i]
            for i in y_true[incorrect]
        ]

        error_df["predicted_class"] = [
            CLASS_NAMES[i]
            for i in y_pred[incorrect]
        ]

        error_records.append(error_df)

        # 4I. Overall calibration summary

        record = {
            "algorithm": algorithm,
            "seed": seed,
            "samples": len(y_true),
            "calibration_bins": N_BINS,
            "accuracy": float(correct.mean()),
            "mean_confidence": float(
                confidence.mean()
            ),
            "confidence_accuracy_gap": float(
                confidence.mean() -
                correct.mean()
            ),
            "ece": float(ece),
            "mce": float(mce),
            "brier_score": brier_score,
            "nll": nll,
            "mean_correct_confidence": float(
                confidence[correct].mean()
            ),
            "mean_incorrect_confidence": float(
                confidence[incorrect].mean()
            ),
            "mean_normalized_entropy": float(
                normalized_entropy.mean()
            ),
            "correct_mean_entropy": float(
                normalized_entropy[correct].mean()
            ),
            "incorrect_mean_entropy": float(
                normalized_entropy[incorrect].mean()
            ),
            "confidence_error_detection_auroc": float(
                error_detection_auc
            ),
            "entropy_error_detection_auroc": float(
                entropy_detection_auc
            ),
            "aurc": aurc,
            "errors_confidence_ge_090": int(
                (incorrect & (confidence >= 0.90)).sum()
            ),
            "errors_confidence_ge_095": int(
                (incorrect & (confidence >= 0.95)).sum()
            ),
            "errors_confidence_ge_099": int(
                (incorrect & (confidence >= 0.99)).sum()
            )
        }

        calibration_records.append(record)

        print(
            f"{algorithm.upper()} | Seed {seed} | "
            f"ECE: {ece:.6f} | "
            f"Brier: {brier_score:.6f} | "
            f"NLL: {nll:.6f} | "
            f"AURC: {aurc:.6f}"
        )

    # 5. Construct result tables

    calibration_df = pd.DataFrame(
        calibration_records
    )

    reliability_df = pd.DataFrame(
        reliability_records
    )

    threshold_df = pd.DataFrame(
        threshold_records
    )

    risk_coverage_df = pd.DataFrame(
        risk_coverage_records
    )

    errors_df = pd.concat(
        error_records,
        ignore_index=True
    )

    assert len(calibration_df) == 6
    assert len(reliability_df) == 90
    assert len(threshold_df) == 48

    # 6. Save permanent experimental results

    calibration_df.to_csv(
        CALIBRATION_DIR /
        "six_model_baseline_calibration.csv",
        index=False
    )

    reliability_df.to_csv(
        CALIBRATION_DIR /
        "baseline_reliability_bins.csv",
        index=False
    )

    threshold_df.to_csv(
        CALIBRATION_DIR /
        "baseline_confidence_threshold_analysis.csv",
        index=False
    )

    risk_coverage_df.to_csv(
        CALIBRATION_DIR /
        "baseline_risk_coverage_curves.csv",
        index=False
    )

    errors_df.to_csv(
        CALIBRATION_DIR /
        "baseline_misclassification_confidence.csv",
        index=False
    )

    # 7. Algorithm-level calibration comparison

    metrics = [
        "ece",
        "mce",
        "brier_score",
        "nll",
        "aurc",
        "confidence_error_detection_auroc",
        "entropy_error_detection_auroc"
    ]

    algorithm_calibration = (
        calibration_df
        .groupby("algorithm")[metrics]
        .agg(["mean", "std"])
    )

    algorithm_calibration.columns = [
        f"{metric}_{statistic}"
        for metric, statistic
        in algorithm_calibration.columns
    ]

    algorithm_calibration = (
        algorithm_calibration.reset_index()
    )

    algorithm_calibration.to_csv(
        CALIBRATION_DIR /
        "algorithm_baseline_calibration_summary.csv",
        index=False
    )

    # 8. Extract selected model results

    selected = calibration_df[
        (calibration_df["algorithm"] == "fedavg") &
        (calibration_df["seed"] == 123)
    ].iloc[0]

    selected_thresholds = threshold_df[
        (threshold_df["algorithm"] == "fedavg") &
        (threshold_df["seed"] == 123)
    ].copy()

    selected_errors = errors_df[
        (errors_df["algorithm"] == "fedavg") &
        (errors_df["seed"] == 123)
    ].copy()

    selected_errors = selected_errors.sort_values(
        "confidence",
        ascending=False
    )

    selected_errors.to_csv(
        CALIBRATION_DIR /
        "selected_model_ranked_errors.csv",
        index=False
    )

    # 9. Display overall calibration performance

    print("\n" + "=" * 70)
    print("SIX-MODEL BASELINE CALIBRATION RESULTS")
    print("=" * 70)

    print(
        calibration_df[
            [
                "algorithm",
                "seed",
                "accuracy",
                "mean_confidence",
                "ece",
                "mce",
                "brier_score",
                "nll",
                "aurc"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("ALGORITHM CALIBRATION: MEAN +/- SAMPLE SD")
    print("=" * 70)

    for metric in metrics:

        for algorithm in ["fedavg", "fedprox"]:

            values = calibration_df.loc[
                calibration_df["algorithm"] == algorithm,
                metric
            ]

            print(
                f"{algorithm.upper():7s} | "
                f"{metric:35s} | "
                f"{values.mean():.6f} +/- "
                f"{values.std(ddof=1):.6f}"
            )

    # 10. Display selected model uncertainty results

    print("\n" + "=" * 70)
    print("SELECTED MODEL: FEDAVG SEED 123")
    print("=" * 70)

    for metric in [
        "accuracy",
        "mean_confidence",
        "confidence_accuracy_gap",
        "ece",
        "mce",
        "brier_score",
        "nll",
        "mean_correct_confidence",
        "mean_incorrect_confidence",
        "correct_mean_entropy",
        "incorrect_mean_entropy",
        "confidence_error_detection_auroc",
        "entropy_error_detection_auroc",
        "aurc"
    ]:

        print(
            f"{metric:35s}: "
            f"{selected[metric]:.6f}"
        )

    print(
        "\nIncorrect predictions with confidence >= 90%:",
        int(selected["errors_confidence_ge_090"])
    )

    print(
        "Incorrect predictions with confidence >= 95%:",
        int(selected["errors_confidence_ge_095"])
    )

    print(
        "Incorrect predictions with confidence >= 99%:",
        int(selected["errors_confidence_ge_099"])
    )

    print("\n" + "=" * 70)
    print("SELECTED MODEL: CONFIDENCE THRESHOLD ANALYSIS")
    print("=" * 70)

    print(
        selected_thresholds[
            [
                "confidence_threshold",
                "accepted_samples",
                "deferred_samples",
                "coverage",
                "selective_accuracy",
                "accepted_errors",
                "deferred_errors",
                "error_capture_rate"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("TOP 10 HIGHEST-CONFIDENCE MISCLASSIFICATIONS")
    print("=" * 70)

    print(
        selected_errors[
            [
                "sample_id",
                "source",
                "true_class",
                "predicted_class",
                "confidence",
                "normalized_entropy"
            ]
        ].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # 11. Save methodological configuration

    configuration = {
        "evaluation_stage": "baseline_uncalibrated",
        "models_evaluated": 6,
        "test_samples_per_model": 1080,
        "calibration_bins": N_BINS,
        "binning_strategy": "equal_width",
        "brier_score_definition": (
            "Mean sum of squared multiclass probability errors"
        ),
        "aurc_definition": (
            "Right-endpoint integration of tie-grouped "
            "risk-coverage curve"
        ),
        "confidence_thresholds": CONFIDENCE_THRESHOLDS,
        "threshold_analysis_type": "descriptive_only",
        "deployment_threshold_selected": False,
        "temperature_scaling_performed": False,
        "test_based_parameter_fitting": False,
        "additional_inference_performed": False,
        "retraining_performed": False
    }

    with open(
        CALIBRATION_DIR /
        "baseline_calibration_configuration.json",
        "w"
    ) as f:

        json.dump(configuration, f, indent=2)

    print("\n" + "=" * 70)
    print("SAVED CALIBRATION FILES")
    print("=" * 70)

    for path in sorted(CALIBRATION_DIR.iterdir()):

        print(path.name)

    print("\nResults directory:", CALIBRATION_DIR)

    print("\n" + "=" * 70)
    print("STEP 43G.1 PASSED")
    print("All six models evaluated for calibration.")
    print("Confidence and uncertainty analysis completed.")
    print("Risk-coverage analysis completed.")
    print("High-confidence errors identified.")
    print("No deployment threshold selected from test data.")
    print("No additional inference performed.")
    print("No retraining performed.")
    print("=" * 70)


    # Original notebook cell 99

    # STEP 43G.2: Validation-based temperature scaling

    import tensorflow as tf
    import numpy as np
    import pandas as pd
    import json
    import hashlib

    from pathlib import Path
    from scipy.special import softmax, logsumexp
    from scipy.optimize import minimize_scalar
    from sklearn.metrics import accuracy_score, f1_score

    # 1. Configuration

    DRIVE_ROOT = args.research_root

    PROJECT_ROOT = args.project_root

    DATA_DIR = (
        PROJECT_ROOT /
        "experiments/leakage_aware_v2/phase5/v001/data"
    )

    FINAL_DIR = (
        DRIVE_ROOT /
        "federated_final/final_experiments"
    )

    TEST_EVAL_DIR = (
        FINAL_DIR / "final_test_evaluation"
    )

    CALIBRATION_DIR = (
        TEST_EVAL_DIR / "calibration_analysis"
    )

    TEMP_DIR = (
        CALIBRATION_DIR / "temperature_scaling"
    )

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_PATH = (
        FINAL_DIR / "fedavg_seed123/best_model.keras"
    )

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    assert MODEL_PATH.is_file()
    assert (DATA_DIR / "validation.csv").is_file()

    print("=" * 70)
    print("VALIDATION-BASED TEMPERATURE SCALING")
    print("=" * 70)

    # 2. Load frozen validation manifest

    val_df = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    assert len(val_df) == 1080
    assert val_df["sample_id"].is_unique

    validation_paths = [
        PROJECT_ROOT / p
        for p in val_df["image_path"]
    ]

    missing_images = [
        str(p)
        for p in validation_paths
        if not p.is_file()
    ]

    print("Validation samples:", len(val_df))
    print("Missing validation images:", len(missing_images))

    assert not missing_images, (
        "Validation images are missing."
    )

    # Verify original image integrity

    for path, expected_hash in zip(
        validation_paths,
        val_df["byte_sha256"]
    ):

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert actual_hash == expected_hash, (
            f"Validation image hash mismatch: {path}"
        )

    print("Validation image hashes: VERIFIED")

    # 3. Restore original preprocessing

    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 32

    def load_image(path, label):

        image = tf.io.read_file(path)
        image = tf.io.decode_png(image, channels=3)
        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.cast(image, tf.float32)

        return image, tf.cast(label, tf.int32)


    val_ds = tf.data.Dataset.from_tensor_slices(
        (
            [str(p) for p in validation_paths],
            val_df["class_index"].to_numpy(
                dtype=np.int32
            )
        )
    )

    val_ds = val_ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    val_ds = val_ds.batch(BATCH_SIZE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    # 4. Load original selected checkpoint

    assert tf.keras.__version__ == "3.14.1"

    calibration_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    assert calibration_model.count_params() == 1013492
    assert calibration_model.output_shape[-1] == 4

    assert (
        calibration_model.layers[-1]
        .activation.__name__ == "linear"
    )

    # 5. Obtain validation logits

    validation_logits_path = (
        TEMP_DIR / "validation_logits.npz"
    )

    validation_metadata_path = (
        TEMP_DIR / "validation_logits_metadata.json"
    )

    checkpoint_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    validation_manifest_hash = hashlib.sha256(
        (DATA_DIR / "validation.csv").read_bytes()
    ).hexdigest()

    if (
        validation_logits_path.is_file()
        and validation_metadata_path.is_file()
    ):

        with open(
            validation_metadata_path, "r"
        ) as f:

            metadata = json.load(f)

        assert metadata["checkpoint_sha256"] == checkpoint_hash

        assert (
            metadata["validation_manifest_sha256"]
            == validation_manifest_hash
        )

        with np.load(validation_logits_path) as data:

            val_logits = data["logits"].astype(
                np.float64
            )

            val_labels = data["y_true"].astype(int)

        print("Existing verified validation logits reused.")

    else:

        logits_batches = []
        label_batches = []

        print("\nGenerating validation logits...")

        for batch_index, (images, labels) in enumerate(
            val_ds, start=1
        ):

            logits = calibration_model(
                images,
                training=False
            )

            tf.debugging.assert_all_finite(
                logits,
                "Invalid validation logits."
            )

            logits_batches.append(
                logits.numpy()
            )

            label_batches.append(
                labels.numpy()
            )

            if batch_index % 10 == 0 or batch_index == 34:

                print(
                    f"Validation batch {batch_index}/34",
                    flush=True
                )

        val_logits = np.concatenate(
            logits_batches,
            axis=0
        ).astype(np.float64)

        val_labels = np.concatenate(
            label_batches,
            axis=0
        ).astype(int)

        np.savez_compressed(
            validation_logits_path,
            logits=val_logits,
            y_true=val_labels
        )

        with open(
            validation_metadata_path, "w"
        ) as f:

            json.dump({
                "checkpoint_sha256": checkpoint_hash,
                "validation_manifest_sha256": (
                    validation_manifest_hash
                ),
                "samples": 1080
            }, f, indent=2)

    assert val_logits.shape == (1080, 4)
    assert np.isfinite(val_logits).all()

    np.testing.assert_array_equal(
        val_labels,
        val_df["class_index"].to_numpy(dtype=int)
    )

    # 6. Define stable negative log-likelihood

    def negative_log_likelihood(
        logits,
        labels,
        temperature=1.0
    ):

        scaled_logits = logits / temperature

        return float(
            np.mean(
                logsumexp(
                    scaled_logits,
                    axis=1
                ) -
                scaled_logits[
                    np.arange(len(labels)),
                    labels
                ]
            )
        )


    # 7. Fit temperature using validation data ONLY

    def validation_objective(log_temperature):

        temperature = np.exp(log_temperature)

        return negative_log_likelihood(
            val_logits,
            val_labels,
            temperature
        )


    optimization = minimize_scalar(
        validation_objective,
        bounds=(
            np.log(0.05),
            np.log(20.0)
        ),
        method="bounded",
        options={"xatol": 1e-8}
    )

    assert optimization.success

    temperature = float(
        np.exp(optimization.x)
    )

    assert np.isfinite(temperature)
    assert temperature > 0

    val_nll_before = negative_log_likelihood(
        val_logits,
        val_labels,
        1.0
    )

    val_nll_after = negative_log_likelihood(
        val_logits,
        val_labels,
        temperature
    )

    assert val_nll_after <= val_nll_before + 1e-8

    print("\nTEMPERATURE OPTIMISATION")

    print(f"Optimal temperature: {temperature:.8f}")
    print(f"Validation NLL before: {val_nll_before:.6f}")
    print(f"Validation NLL after:  {val_nll_after:.6f}")
    print("Optimisation dataset: VALIDATION ONLY")

    # Freeze and save temperature BEFORE test evaluation

    temperature_config = {
        "algorithm": "fedavg",
        "seed": 123,
        "selected_round": 27,
        "temperature": temperature,
        "optimization_dataset": "validation",
        "optimization_metric": "negative_log_likelihood",
        "optimization_bounds": [0.05, 20.0],
        "validation_samples": 1080,
        "validation_nll_before": val_nll_before,
        "validation_nll_after": val_nll_after,
        "checkpoint_sha256": checkpoint_hash,
        "validation_manifest_sha256": validation_manifest_hash,
        "test_based_parameter_fitting": False,
        "model_weights_modified": False
    }

    with open(
        TEMP_DIR / "temperature_configuration.json",
        "w"
    ) as f:

        json.dump(
            temperature_config,
            f,
            indent=2
        )

    # 8. Load previously saved test logits

    selected_test_dir = (
        TEST_EVAL_DIR / "fedavg_seed123"
    )

    with open(
        selected_test_dir / "test_inference_summary.json",
        "r"
    ) as f:

        test_summary = json.load(f)

    assert test_summary["checkpoint_sha256"] == checkpoint_hash

    with np.load(
        selected_test_dir / "test_inference_outputs.npz"
    ) as data:

        test_logits = data["logits"].astype(
            np.float64
        )

        test_labels = data["y_true"].astype(int)

        original_predictions = data["y_pred"].astype(int)

    assert test_logits.shape == (1080, 4)

    # 9. Calculate calibration metrics

    def evaluate_probabilities(
        logits,
        labels,
        temperature,
        n_bins=15
    ):

        probabilities = softmax(
            logits / temperature,
            axis=1
        )

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        confidence = probabilities.max(axis=1)

        correct = predictions == labels

        edges = np.linspace(
            0, 1, n_bins + 1
        )

        ece = 0.0
        mce = 0.0
        bins = []

        for i in range(n_bins):

            mask = (
                (confidence >= edges[i]) &
                (
                    (confidence <= edges[i + 1])
                    if i == n_bins - 1
                    else (confidence < edges[i + 1])
                )
            )

            count = int(mask.sum())

            if count:

                bin_accuracy = float(
                    correct[mask].mean()
                )

                bin_confidence = float(
                    confidence[mask].mean()
                )

                gap = abs(
                    bin_accuracy - bin_confidence
                )

                ece += count / len(labels) * gap
                mce = max(mce, gap)

            else:

                bin_accuracy = np.nan
                bin_confidence = np.nan
                gap = np.nan

            bins.append({
                "bin": i + 1,
                "lower_bound": edges[i],
                "upper_bound": edges[i + 1],
                "samples": count,
                "observed_accuracy": bin_accuracy,
                "mean_confidence": bin_confidence,
                "absolute_calibration_gap": gap
            })

        assert sum(
            b["samples"] for b in bins
        ) == len(labels)

        brier = np.mean(
            np.sum(
                (
                    probabilities -
                    np.eye(4)[labels]
                ) ** 2,
                axis=1
            )
        )

        metrics = {
            "temperature": temperature,
            "accuracy": accuracy_score(
                labels, predictions
            ),
            "macro_f1": f1_score(
                labels,
                predictions,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0
            ),
            "mean_confidence": float(
                confidence.mean()
            ),
            "ece": float(ece),
            "mce": float(mce),
            "brier_score": float(brier),
            "nll": negative_log_likelihood(
                logits,
                labels,
                temperature
            ),
            "errors_confidence_ge_090": int(
                ((~correct) & (confidence >= 0.90)).sum()
            ),
            "errors_confidence_ge_095": int(
                ((~correct) & (confidence >= 0.95)).sum()
            ),
            "errors_confidence_ge_099": int(
                ((~correct) & (confidence >= 0.99)).sum()
            )
        }

        return metrics, probabilities, predictions, bins


    # 10. Compare baseline and calibrated probabilities

    comparison_records = []
    reliability_records = []

    for dataset_name, logits, labels in [
        ("validation", val_logits, val_labels),
        ("test", test_logits, test_labels)
    ]:

        for stage, temp in [
            ("uncalibrated", 1.0),
            ("temperature_scaled", temperature)
        ]:

            metrics, probabilities, predictions, bins = (
                evaluate_probabilities(
                    logits,
                    labels,
                    temp
                )
            )

            np.testing.assert_array_equal(
                predictions,
                np.argmax(logits, axis=1)
            )

            comparison_records.append({
                "dataset": dataset_name,
                "stage": stage,
                **metrics
            })

            for record in bins:

                reliability_records.append({
                    "dataset": dataset_name,
                    "stage": stage,
                    **record
                })

            if stage == "temperature_scaled":

                np.savez_compressed(
                    TEMP_DIR /
                    f"{dataset_name}_calibrated_outputs.npz",
                    logits=logits,
                    probabilities=probabilities,
                    y_true=labels,
                    y_pred=predictions,
                    temperature=temperature
                )

                if dataset_name == "test":

                    np.testing.assert_array_equal(
                        predictions,
                        original_predictions
                    )

    # 11. Save calibration comparison

    comparison_df = pd.DataFrame(
        comparison_records
    )

    reliability_df = pd.DataFrame(
        reliability_records
    )

    comparison_df.to_csv(
        TEMP_DIR / "temperature_scaling_comparison.csv",
        index=False
    )

    reliability_df.to_csv(
        TEMP_DIR / "temperature_scaling_reliability_bins.csv",
        index=False
    )

    # 12. Display results

    print("\n" + "=" * 70)
    print("VALIDATION AND TEST CALIBRATION COMPARISON")
    print("=" * 70)

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("SELECTED MODEL: TEST CALIBRATION CHANGES")
    print("=" * 70)

    test_before = comparison_df[
        (comparison_df["dataset"] == "test") &
        (comparison_df["stage"] == "uncalibrated")
    ].iloc[0]

    test_after = comparison_df[
        (comparison_df["dataset"] == "test") &
        (comparison_df["stage"] == "temperature_scaled")
    ].iloc[0]

    for metric in [
        "accuracy",
        "macro_f1",
        "mean_confidence",
        "ece",
        "mce",
        "brier_score",
        "nll"
    ]:

        before = test_before[metric]
        after = test_after[metric]

        print(
            f"{metric:20s} | "
            f"Before: {before:.6f} | "
            f"After: {after:.6f} | "
            f"Change: {after - before:+.6f}"
        )

    print("\nSaved files:")

    for path in sorted(TEMP_DIR.iterdir()):

        print(path.name)

    print("\nResults directory:", TEMP_DIR)

    print("\n" + "=" * 70)
    print("STEP 43G.2 PASSED")
    print("Temperature fitted exclusively on validation data.")
    print("Temperature parameter frozen and saved.")
    print("Calibrated test probabilities generated.")
    print("Original predicted classes preserved.")
    print("No additional test inference performed.")
    print("No model weights modified.")
    print("No retraining performed.")
    print("=" * 70)
