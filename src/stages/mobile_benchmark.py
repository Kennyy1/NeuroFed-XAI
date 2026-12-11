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
    # Original notebook cell 105

    # STEP 45B: Complete verified mobile deployment evaluation

    import os
    import json
    import time
    import hashlib
    import zipfile
    import platform

    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import matplotlib.pyplot as plt

    from pathlib import Path
    from scipy.special import softmax, logsumexp
    from sklearn.metrics import accuracy_score, f1_score

    START_TIME = time.perf_counter()

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    DRIVE_ROOT = args.research_root

    PROJECT_ROOT = args.project_root

    FINAL_DIR = (
        DRIVE_ROOT / "federated_final/final_experiments"
    )

    TEST_EVAL_DIR = FINAL_DIR / "final_test_evaluation"

    MOBILE_DIR = TEST_EVAL_DIR / "mobile_deployment"

    FIGURE_DIR = MOBILE_DIR / "figures"

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    MODEL_PATH = FINAL_DIR / "fedavg_seed123/best_model.keras"

    TEMP_DIR = (
        TEST_EVAL_DIR /
        "calibration_analysis/temperature_scaling"
    )

    POLICY_DIR = (
        TEST_EVAL_DIR /
        "calibration_analysis/uncertainty_policy"
    )

    CLASS_NAMES = [
        "glioma", "meningioma", "pituitary", "notumor"
    ]

    FORMATS = [
        "tflite_float32",
        "tflite_float16"
    ]

    NUM_THREADS = 1
    WARMUP_RUNS = 20
    BENCHMARK_RUNS = 200

    print("=" * 70)
    print("FINAL MOBILE DEPLOYMENT EVALUATION")
    print("=" * 70)

    # ============================================================
    # 2. VERIFY EXISTING CONVERTED MODELS
    # ============================================================

    with open(TEMP_DIR / "temperature_configuration.json") as f:
        temperature_config = json.load(f)

    with open(POLICY_DIR / "frozen_uncertainty_policy.json") as f:
        policy_config = json.load(f)

    with open(MOBILE_DIR / "corrected_conversion_audit.json") as f:
        conversion_audit = json.load(f)

    TEMPERATURE = float(temperature_config["temperature"])

    CONFIDENCE_THRESHOLD = float(
        policy_config["confidence_threshold"]
    )

    checkpoint_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    assert checkpoint_hash == conversion_audit["checkpoint_sha256"]
    assert checkpoint_hash == temperature_config["checkpoint_sha256"]
    assert checkpoint_hash == policy_config["checkpoint_sha256"]

    conversion_df = pd.read_csv(
        MOBILE_DIR / "model_conversion_manifest.csv"
    )

    for _, row in conversion_df.iterrows():

        path = MOBILE_DIR / row["file_name"]

        assert path.is_file()

        assert hashlib.sha256(
            path.read_bytes()
        ).hexdigest() == row["sha256"]

        print(
            row["file_name"],
            "| SHA256 VERIFIED |",
            round(path.stat().st_size / 1024**2, 4),
            "MiB"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    assert model.count_params() == 1013492

    print("Original checkpoint: VERIFIED")
    print("Frozen temperature:", TEMPERATURE)
    print("Frozen confidence threshold:", CONFIDENCE_THRESHOLD)

    # ============================================================
    # 3. LOAD REFERENCE TEST OUTPUTS
    # ============================================================

    test_df = pd.read_csv(
        TEST_EVAL_DIR /
        "fedavg_seed123/test_predictions.csv"
    )

    with np.load(
        TEMP_DIR / "test_calibrated_outputs.npz"
    ) as data:

        reference_logits = data["logits"].astype(np.float64)

        reference_probabilities = data[
            "probabilities"
        ].astype(np.float64)

        y_true = data["y_true"].astype(int)

        reference_predictions = data["y_pred"].astype(int)

    assert len(test_df) == 1080
    assert reference_logits.shape == (1080, 4)

    np.testing.assert_array_equal(
        y_true,
        test_df["true_class_index"].to_numpy()
    )

    np.testing.assert_array_equal(
        reference_predictions,
        test_df["predicted_class_index"].to_numpy()
    )

    reference_confidence = reference_probabilities.max(axis=1)

    reference_accepted = (
        reference_confidence >= CONFIDENCE_THRESHOLD
    )

    # ============================================================
    # 4. INITIALISE VERIFIED MOBILE INTERPRETERS
    # ============================================================

    interpreters = {}

    for name in FORMATS:

        interpreter = tf.lite.Interpreter(
            model_path=str(MOBILE_DIR / f"{name}.tflite"),
            num_threads=NUM_THREADS
        )

        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()[0]

        assert list(input_details["shape"]) == [1, 224, 224, 3]
        assert list(output_details["shape"]) == [1, 4]

        assert input_details["dtype"] == np.float32
        assert output_details["dtype"] == np.float32

        interpreters[name] = {
            "interpreter": interpreter,
            "input_index": input_details["index"],
            "output_index": output_details["index"]
        }


    def load_mri(path):

        image = tf.io.read_file(str(path))
        image = tf.io.decode_png(image, channels=3)

        image = tf.image.resize(
            image,
            (224, 224),
            method="bilinear"
        )

        return tf.cast(
            image, tf.float32
        ).numpy()[None, ...]


    def mobile_inference(name, image):

        entry = interpreters[name]

        interpreter = entry["interpreter"]

        interpreter.set_tensor(
            entry["input_index"],
            image
        )

        interpreter.invoke()

        return interpreter.get_tensor(
            entry["output_index"]
        )


    # ============================================================
    # 5. FULL TEST INFERENCE
    # ============================================================

    mobile_logits = {
        name: [] for name in FORMATS
    }

    print("\nEVALUATING ALL 1,080 TEST IMAGES")

    for index, row in test_df.iterrows():

        image = load_mri(
            PROJECT_ROOT / row["image_path"]
        )

        for name in FORMATS:

            logits = mobile_inference(name, image)

            assert np.isfinite(logits).all(), (
                f"Nonfinite logits: {name}, "
                f"{row['sample_id']}"
            )

            mobile_logits[name].append(
                logits[0].copy()
            )

        if (index + 1) % 180 == 0:

            print(
                f"Processed {index + 1}/1080",
                flush=True
            )

    for name in FORMATS:

        mobile_logits[name] = np.asarray(
            mobile_logits[name],
            dtype=np.float64
        )

        assert mobile_logits[name].shape == (1080, 4)

    # ============================================================
    # 6. CLASSIFICATION AND CALIBRATION METRICS
    # ============================================================

    def calculate_ece(labels, probabilities, bins=15):

        predictions = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)
        correct = predictions == labels

        edges = np.linspace(0, 1, bins + 1)

        ece = 0.0

        for i in range(bins):

            mask = (
                (confidence >= edges[i]) &
                (
                    (confidence <= edges[i + 1])
                    if i == bins - 1
                    else (confidence < edges[i + 1])
                )
            )

            if mask.any():

                ece += mask.mean() * abs(
                    correct[mask].mean() -
                    confidence[mask].mean()
                )

        return float(ece)


    def evaluate_model(name, logits, probabilities, path):

        predictions = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)

        accepted = confidence >= CONFIDENCE_THRESHOLD

        correct = predictions == y_true
        errors = ~correct

        scaled_logits = logits / TEMPERATURE

        nll = np.mean(
            logsumexp(scaled_logits, axis=1) -
            scaled_logits[np.arange(len(y_true)), y_true]
        )

        brier = np.mean(
            np.sum(
                (probabilities - np.eye(4)[y_true])**2,
                axis=1
            )
        )

        return {
            "model_format": name,
            "parameters": model.count_params(),
            "size_bytes": path.stat().st_size,
            "size_mib": path.stat().st_size / 1024**2,
            "test_samples": len(y_true),
            "accuracy": accuracy_score(y_true, predictions),
            "macro_f1": f1_score(
                y_true, predictions,
                labels=[0, 1, 2, 3],
                average="macro",
                zero_division=0
            ),
            "prediction_agreement": float(
                (predictions == reference_predictions).mean()
            ),
            "prediction_disagreements": int(
                (predictions != reference_predictions).sum()
            ),
            "policy_agreement": float(
                (accepted == reference_accepted).mean()
            ),
            "policy_disagreements": int(
                (accepted != reference_accepted).sum()
            ),
            "maximum_absolute_logit_difference": float(
                np.abs(logits - reference_logits).max()
            ),
            "mean_absolute_probability_difference": float(
                np.abs(
                    probabilities - reference_probabilities
                ).mean()
            ),
            "maximum_absolute_probability_difference": float(
                np.abs(
                    probabilities - reference_probabilities
                ).max()
            ),
            "calibrated_ece": calculate_ece(
                y_true, probabilities
            ),
            "calibrated_nll": float(nll),
            "calibrated_brier": float(brier),
            "coverage": float(accepted.mean()),
            "accepted_samples": int(accepted.sum()),
            "deferred_samples": int((~accepted).sum()),
            "selective_accuracy": (
                float(correct[accepted].mean())
                if accepted.any() else np.nan
            ),
            "accepted_errors": int(
                (accepted & errors).sum()
            ),
            "deferred_errors": int(
                (~accepted & errors).sum()
            ),
            "error_capture_rate": (
                float((~accepted & errors).sum() / errors.sum())
                if errors.any() else np.nan
            ),
            "accepted_tumour_as_notumor": int(
                (
                    accepted &
                    (y_true != 3) &
                    (predictions == 3)
                ).sum()
            )
        }


    performance_records = [
        evaluate_model(
            "keras_reference",
            reference_logits,
            reference_probabilities,
            MODEL_PATH
        )
    ]

    disagreement_records = []

    for name in FORMATS:

        logits = mobile_logits[name]

        probabilities = softmax(
            logits / TEMPERATURE,
            axis=1
        )

        predictions = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)

        accepted = confidence >= CONFIDENCE_THRESHOLD

        performance_records.append(
            evaluate_model(
                name,
                logits,
                probabilities,
                MOBILE_DIR / f"{name}.tflite"
            )
        )

        np.savez_compressed(
            MOBILE_DIR / f"{name}_test_outputs.npz",
            logits=logits,
            probabilities=probabilities,
            y_true=y_true,
            y_pred=predictions,
            confidence=confidence,
            accepted=accepted
        )

        differences = (
            (predictions != reference_predictions) |
            (accepted != reference_accepted)
        )

        for i in np.flatnonzero(differences):

            disagreement_records.append({
                "model_format": name,
                "sample_id": test_df.iloc[i]["sample_id"],
                "true_class": CLASS_NAMES[y_true[i]],
                "reference_prediction": CLASS_NAMES[
                    reference_predictions[i]
                ],
                "mobile_prediction": CLASS_NAMES[
                    predictions[i]
                ],
                "reference_confidence": float(
                    reference_confidence[i]
                ),
                "mobile_confidence": float(confidence[i]),
                "reference_accepted": bool(
                    reference_accepted[i]
                ),
                "mobile_accepted": bool(accepted[i])
            })

    performance_df = pd.DataFrame(performance_records)

    reference_size = performance_df.iloc[0]["size_bytes"]
    float32_size = performance_df.iloc[1]["size_bytes"]

    performance_df["size_reduction_vs_keras_pct"] = (
        100 * (1 - performance_df["size_bytes"] / reference_size)
    )

    performance_df["size_reduction_vs_float32_pct"] = (
        100 * (1 - performance_df["size_bytes"] / float32_size)
    )

    performance_df.to_csv(
        MOBILE_DIR / "mobile_model_performance.csv",
        index=False
    )

    pd.DataFrame(
        disagreement_records,
        columns=[
            "model_format",
            "sample_id",
            "true_class",
            "reference_prediction",
            "mobile_prediction",
            "reference_confidence",
            "mobile_confidence",
            "reference_accepted",
            "mobile_accepted"
        ]
    ).to_csv(
        MOBILE_DIR / "mobile_prediction_disagreements.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("FULL MOBILE TEST PERFORMANCE")
    print("=" * 70)

    print(
        performance_df[[
            "model_format",
            "size_mib",
            "accuracy",
            "macro_f1",
            "prediction_agreement",
            "policy_agreement",
            "calibrated_ece",
            "coverage",
            "selective_accuracy",
            "accepted_errors",
            "accepted_tumour_as_notumor"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # ============================================================
    # 7. CPU INFERENCE LATENCY
    # ============================================================

    benchmark_indices = np.linspace(
        0, len(test_df) - 1, 50, dtype=int
    )

    benchmark_images = [
        load_mri(
            PROJECT_ROOT /
            test_df.iloc[i]["image_path"]
        )
        for i in benchmark_indices
    ]

    @tf.function(
        input_signature=[
            tf.TensorSpec(
                [1, 224, 224, 3],
                tf.float32
            )
        ]
    )
    def keras_inference(image):

        return model(image, training=False)


    def run_inference(name, image):

        if name == "keras_reference":

            with tf.device("/CPU:0"):

                return keras_inference(
                    tf.convert_to_tensor(image)
                ).numpy()

        return mobile_inference(name, image)


    benchmark_names = ["keras_reference"] + FORMATS

    latency_records = []

    print("\nCPU LATENCY BENCHMARK")

    for name in benchmark_names:

        for i in range(WARMUP_RUNS):

            run_inference(
                name,
                benchmark_images[i % len(benchmark_images)]
            )

        for i in range(BENCHMARK_RUNS):

            image = benchmark_images[
                i % len(benchmark_images)
            ]

            start = time.perf_counter_ns()

            output = run_inference(name, image)

            elapsed_ms = (
                time.perf_counter_ns() - start
            ) / 1e6

            latency_records.append({
                "model_format": name,
                "iteration": i + 1,
                "latency_ms": elapsed_ms
            })

        print(name, ": completed")

    latency_df = pd.DataFrame(latency_records)

    latency_df.to_csv(
        MOBILE_DIR / "raw_inference_latency.csv",
        index=False
    )

    latency_summary = []

    for name, subset in latency_df.groupby(
        "model_format", sort=False
    ):

        values = subset["latency_ms"].to_numpy()

        latency_summary.append({
            "model_format": name,
            "warmup_runs": WARMUP_RUNS,
            "benchmark_runs": len(values),
            "mean_latency_ms": float(values.mean()),
            "std_latency_ms": float(values.std(ddof=1)),
            "median_latency_ms": float(np.median(values)),
            "p95_latency_ms": float(np.percentile(values, 95)),
            "minimum_latency_ms": float(values.min()),
            "maximum_latency_ms": float(values.max()),
            "estimated_sequential_images_per_second": float(
                1000 / values.mean()
            )
        })

    latency_summary_df = pd.DataFrame(latency_summary)

    latency_summary_df.to_csv(
        MOBILE_DIR / "inference_latency_summary.csv",
        index=False
    )

    print("\nINFERENCE LATENCY RESULTS")

    print(
        latency_summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # ============================================================
    # 8. FEDERATED COMMUNICATION COST
    # ============================================================

    # Theoretical full-model float32 transmission.
    # Five clients, upload and download each round.

    parameter_count = model.count_params()

    payload_bytes = parameter_count * 4

    round_bytes = 2 * 5 * payload_bytes

    communication_records = []

    for algorithm in ["fedavg", "fedprox"]:

        for seed in [42, 123, 2026]:

            with open(
                FINAL_DIR /
                f"{algorithm}_seed{seed}/summary.json"
            ) as f:

                summary = json.load(f)

            rounds = int(summary["rounds_completed"])

            communication_records.append({
                "algorithm": algorithm,
                "seed": seed,
                "rounds_completed": rounds,
                "clients_per_round": 5,
                "parameters_per_model": parameter_count,
                "estimated_single_model_payload_mib": (
                    payload_bytes / 1024**2
                ),
                "estimated_round_communication_mib": (
                    round_bytes / 1024**2
                ),
                "estimated_total_communication_mib": (
                    rounds * round_bytes / 1024**2
                )
            })

    communication_df = pd.DataFrame(
        communication_records
    )

    communication_df.to_csv(
        MOBILE_DIR /
        "estimated_federated_communication_cost.csv",
        index=False
    )

    print("\nESTIMATED FEDERATED COMMUNICATION COST")

    print(
        communication_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ============================================================
    # 9. GENERATE PUBLICATION-QUALITY FIGURES
    # ============================================================

    plot_labels = [
        "Keras",
        "TFLite FP32",
        "TFLite FP16"
    ]

    figure_settings = [
        (
            performance_df["size_mib"],
            "Model file size (MiB)",
            "mobile_model_size_comparison"
        ),
        (
            latency_summary_df["median_latency_ms"],
            "Median CPU inference latency (ms)",
            "mobile_inference_latency"
        )
    ]

    for values, ylabel, filename in figure_settings:

        fig, ax = plt.subplots(figsize=(7, 4.5))

        bars = ax.bar(plot_labels, values)

        ax.bar_label(bars, fmt="%.3f", padding=3)

        ax.set_ylabel(ylabel)

        ax.set_ylim(0, max(values) * 1.20)

        ax.grid(axis="y", alpha=0.25)

        ax.set_axisbelow(True)

        fig.tight_layout()

        for extension in ["png", "pdf"]:

            fig.savefig(
                FIGURE_DIR / f"{filename}.{extension}",
                dpi=600,
                bbox_inches="tight"
            )

        plt.show()
        plt.close(fig)

    # ============================================================
    # 10. VERIFY DEPLOYMENT EQUIVALENCE
    # ============================================================

    fp32 = performance_df[
        performance_df["model_format"] == "tflite_float32"
    ].iloc[0]

    fp16 = performance_df[
        performance_df["model_format"] == "tflite_float16"
    ].iloc[0]

    fp32_equivalent = bool(
        fp32["prediction_disagreements"] == 0 and
        fp32["policy_disagreements"] == 0
    )

    fp16_equivalent = bool(
        fp16["prediction_disagreements"] == 0 and
        fp16["policy_disagreements"] == 0
    )

    # Preserve the predetermined default model.
    # Do not select a model based on improved test accuracy.

    default_model = (
        "tflite_float32.tflite"
        if fp32_equivalent else None
    )

    optional_model = (
        "tflite_float16.tflite"
        if fp16_equivalent else None
    )

    # ============================================================
    # 11. SAVE DEPLOYMENT CONFIGURATION
    # ============================================================

    deployment_config = {
        "framework": (
            "Explainable Federated Brain Tumour MRI Classification"
        ),
        "algorithm": "fedavg",
        "seed": 123,
        "selected_round": 27,
        "architecture": "MobileNetV3Small",
        "checkpoint_sha256": checkpoint_hash,
        "model_parameters": parameter_count,
        "conversion_method": "explicit_frozen_constant_graph",
        "default_mobile_model": default_model,
        "optional_compact_model": optional_model,
        "input_shape": [1, 224, 224, 3],
        "input_dtype": "float32",
        "input_pixel_range": [0, 255],
        "colour_mode": "RGB",
        "resize_method": "bilinear",
        "external_normalisation": False,
        "output_type": "raw_logits",
        "output_shape": [1, 4],
        "class_names": CLASS_NAMES,
        "temperature": TEMPERATURE,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "probability_transformation": (
            "softmax(logits / temperature)"
        ),
        "decision_rule": (
            "Display research prediction when maximum "
            "calibrated probability is at least the "
            "frozen threshold; otherwise defer."
        ),
        "float32_exact_decision_equivalence": fp32_equivalent,
        "float16_exact_decision_equivalence": fp16_equivalent,
        "full_test_equivalence_completed": True,
        "clinician_review_required": True,
        "clinical_safety_validated": False,
        "research_prototype_only": True,
        "gradcam_execution": (
            "Separate explanation component required."
        ),
        "gradcam_localisation_limitation": (
            "Weak quantitative spatial alignment, "
            "particularly for pituitary tumours."
        )
    }

    with open(
        MOBILE_DIR / "mobile_deployment_configuration.json",
        "w"
    ) as f:

        json.dump(deployment_config, f, indent=2)

    (MOBILE_DIR / "labels.txt").write_text(
        "\n".join(CLASS_NAMES) + "\n"
    )

    # ============================================================
    # 12. RECORD BENCHMARK ENVIRONMENT
    # ============================================================

    cpu_model = "Unknown"

    try:

        for line in Path("/proc/cpuinfo").read_text().splitlines():

            if line.startswith("model name"):

                cpu_model = line.split(":", 1)[1].strip()
                break

    except Exception:
        pass

    environment = {
        "platform": platform.platform(),
        "processor": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
        "benchmark_device": "Colab host CPU",
        "tflite_num_threads": NUM_THREADS,
        "keras_thread_configuration": "Runtime default",
        "batch_size": 1,
        "warmup_runs": WARMUP_RUNS,
        "benchmark_runs_per_format": BENCHMARK_RUNS,
        "benchmark_input_images": len(benchmark_images),
        "image_preprocessing_included": False,
        "calibration_postprocessing_included": False,
        "gradcam_included": False,
        "physical_mobile_device_benchmark": False,
        "communication_cost_measured": False,
        "communication_cost_assumption": (
            "Full float32 model uploaded and downloaded "
            "by five clients per round; no protocol overhead."
        ),
        "model_weights_modified": False,
        "retraining_performed": False
    }

    with open(
        MOBILE_DIR / "benchmark_environment.json",
        "w"
    ) as f:

        json.dump(environment, f, indent=2)

    # ============================================================
    # 13. PACKAGE VERIFIED MOBILE ASSETS
    # ============================================================

    package_path = (
        MOBILE_DIR / "brain_tumour_mobile_assets.zip"
    )

    package_files = [
        "labels.txt",
        "mobile_deployment_configuration.json",
        "model_conversion_manifest.csv"
    ]

    if default_model is not None:
        package_files.append(default_model)

    if optional_model is not None:
        package_files.append(optional_model)

    # Package only models satisfying exact decision equivalence.

    with zipfile.ZipFile(
        package_path,
        "w",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        for filename in package_files:

            archive.write(
                MOBILE_DIR / filename,
                arcname=filename
            )

    with zipfile.ZipFile(package_path, "r") as archive:

        assert archive.testzip() is None

        assert set(archive.namelist()) == set(package_files)

    # ============================================================
    # 14. FINAL REPORT
    # ============================================================

    print("\n" + "=" * 70)
    print("FINAL DEPLOYMENT EQUIVALENCE REPORT")
    print("=" * 70)

    print(
        performance_df[[
            "model_format",
            "prediction_disagreements",
            "policy_disagreements",
            "maximum_absolute_logit_difference",
            "maximum_absolute_probability_difference",
            "size_reduction_vs_keras_pct",
            "size_reduction_vs_float32_pct"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}"
        )
    )

    print("\nFloat32 exact decision equivalence:", fp32_equivalent)

    print("Float16 exact decision equivalence:", fp16_equivalent)

    print("Default deployment model:", default_model)

    print("Optional compact model:", optional_model)

    print("\nBENCHMARK ENVIRONMENT")

    print(json.dumps(environment, indent=2))

    print("\nPackaged mobile assets:")

    for filename in package_files:

        print(filename)

    print("\nSaved experimental files:")

    for path in sorted(MOBILE_DIR.iterdir()):

        print(path.name)

    print(
        "\nElapsed time:",
        round(time.perf_counter() - START_TIME, 2),
        "seconds"
    )

    print("Results directory:", MOBILE_DIR)

    print("\n" + "=" * 70)

    if fp32_equivalent:

        print("STEP 45B PASSED")
        print("Default mobile model fully verified.")

    else:

        print("STEP 45B PARTIALLY COMPLETED")
        print("Float32 decision equivalence requires inspection.")

    print("Both mobile models evaluated on 1080 images.")
    print("Classification and uncertainty equivalence assessed.")
    print("Calibration preservation evaluated.")
    print("CPU latency benchmark completed.")
    print("Federated communication cost estimated.")
    print("Verified deployment assets packaged.")
    print("No model reconversion performed.")
    print("No retraining performed.")
    print("=" * 70)
