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
    # Original notebook cell 122

    # STEP 51B: Centralized held-out test evaluation
    # Nine-model comparative analysis

    import json
    import time
    import hashlib
    import gc
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import keras
    import matplotlib.pyplot as plt

    from pathlib import Path
    from scipy.special import softmax, logsumexp

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        roc_auc_score,
        average_precision_score,
        matthews_corrcoef,
        cohen_kappa_score,
        balanced_accuracy_score
    )

    from sklearn.preprocessing import label_binarize

    START = time.perf_counter()

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    DRIVE_ROOT = args.research_root

    PROJECT_ROOT = args.project_root

    FINAL_DIR = (
        DRIVE_ROOT / "federated_final/final_experiments"
    )

    CENTRAL_DIR = FINAL_DIR / "centralized_baseline"

    TEST_EVAL_DIR = FINAL_DIR / "final_test_evaluation"

    ANALYSIS_DIR = TEST_EVAL_DIR / "comprehensive_analysis"

    DATA_DIR = (
        PROJECT_ROOT /
        "experiments/leakage_aware_v2/phase5/v001/data"
    )

    COMPARE_DIR = (
        TEST_EVAL_DIR / "nine_model_comparison"
    )

    FIGURE_DIR = COMPARE_DIR / "figures"

    COMPARE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    SEEDS = [42, 123, 2026]

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    LABELS = [0, 1, 2, 3]

    BATCH_SIZE = 32

    print("=" * 75)
    print("NINE-MODEL HELD-OUT TEST EVALUATION")
    print("=" * 75)

    def sha256_file(path):

        return hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()

    # ============================================================
    # 2. VERIFY FROZEN TEST MANIFEST
    # ============================================================

    with open(
        CENTRAL_DIR /
        "centralized_experimental_protocol.json"
    ) as f:

        protocol = json.load(f)

    test_path = DATA_DIR / "test.csv"

    assert sha256_file(test_path) == (
        protocol["manifest_sha256"]["test"]
    )

    test_df = pd.read_csv(test_path)

    assert len(test_df) == 1080

    assert test_df["sample_id"].is_unique

    assert test_df["class_index"].value_counts().to_dict() == {
        0: 270, 1: 270, 2: 270, 3: 270
    }

    for row in test_df.itertuples(index=False):

        path = PROJECT_ROOT / row.image_path

        assert path.is_file()

        assert sha256_file(path) == row.byte_sha256

    print("Frozen test images: 1080/1080 VERIFIED")

    y_expected = test_df["class_index"].to_numpy(
        dtype=np.int32
    )

    # ============================================================
    # 3. ORIGINAL PREPROCESSING PIPELINE
    # ============================================================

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


    paths = [
        str(PROJECT_ROOT / p)
        for p in test_df["image_path"]
    ]

    test_ds = tf.data.Dataset.from_tensor_slices(
        (paths, y_expected)
    )

    test_ds = test_ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True
    )

    test_ds = test_ds.batch(
        BATCH_SIZE
    ).prefetch(tf.data.AUTOTUNE)

    # ============================================================
    # 4. CONSISTENT METRIC CALCULATION
    # ============================================================

    def calculate_metrics(y_true, logits):

        logits = np.asarray(logits, dtype=np.float64)

        probs = softmax(logits, axis=1)

        y_pred = np.argmax(probs, axis=1)

        cm = confusion_matrix(
            y_true, y_pred, labels=LABELS
        )

        tp = np.diag(cm).astype(float)

        fn = cm.sum(axis=1) - tp

        fp = cm.sum(axis=0) - tp

        tn = cm.sum() - tp - fn - fp

        specificity = tn / (tn + fp)

        npv = tn / (tn + fn)

        y_binary = label_binarize(
            y_true, classes=LABELS
        )

        nll = np.mean(
            logsumexp(logits, axis=1)
            - logits[np.arange(len(y_true)), y_true]
        )

        metrics = {
            "test_samples": len(y_true),
            "accuracy": accuracy_score(
                y_true, y_pred
            ),
            "macro_precision": precision_score(
                y_true, y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            ),
            "macro_recall": recall_score(
                y_true, y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            ),
            "macro_f1": f1_score(
                y_true, y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            ),
            "balanced_accuracy":
                balanced_accuracy_score(y_true, y_pred),
            "macro_specificity": np.mean(specificity),
            "macro_npv": np.mean(npv),
            "macro_roc_auc": roc_auc_score(
                y_binary, probs,
                average="macro"
            ),
            "macro_average_precision":
                average_precision_score(
                    y_binary, probs,
                    average="macro"
                ),
            "mcc": matthews_corrcoef(
                y_true, y_pred
            ),
            "cohen_kappa": cohen_kappa_score(
                y_true, y_pred
            ),
            "test_loss": nll,
            "correct_predictions": int(
                np.sum(y_true == y_pred)
            ),
            "incorrect_predictions": int(
                np.sum(y_true != y_pred)
            )
        }

        class_records = []

        for c, name in enumerate(CLASS_NAMES):

            class_records.append({
                "class_name": name,
                "support": int(cm[c].sum()),
                "precision": float(
                    tp[c] / (tp[c] + fp[c])
                ) if tp[c] + fp[c] else 0.0,
                "sensitivity": float(
                    tp[c] / (tp[c] + fn[c])
                ),
                "specificity": float(specificity[c]),
                "npv": float(npv[c]),
                "f1_score": float(
                    2 * tp[c] /
                    (2 * tp[c] + fp[c] + fn[c])
                ),
                "roc_auc": roc_auc_score(
                    y_binary[:, c], probs[:, c]
                ),
                "average_precision":
                    average_precision_score(
                        y_binary[:, c], probs[:, c]
                    )
            })

        return metrics, class_records, cm, probs, y_pred

    # ============================================================
    # 5. VERIFY CENTRALIZED CHECKPOINT SELECTION
    # ============================================================

    for seed in SEEDS:

        run_dir = (
            CENTRAL_DIR / f"centralized_seed{seed}"
        )

        with open(run_dir / "summary.json") as f:

            summary = json.load(f)

        history = pd.read_csv(
            run_dir / "history.csv"
        )

        best_row = history.loc[
            history["val_loss"].idxmin()
        ]

        assert int(best_row["epoch"]) == (
            summary["best_epoch"]
        )

        assert np.isclose(
            best_row["val_loss"],
            summary["best_val_loss"]
        )

        assert summary["test_set_used"] is False

        assert sha256_file(
            run_dir / "best_model.keras"
        ) == summary["checkpoint_sha256"]

        print(
            f"Centralized seed {seed}: "
            "checkpoint selection VERIFIED"
        )

    # ============================================================
    # 6. EVALUATE THREE CENTRALIZED MODELS
    # ============================================================

    for seed in SEEDS:

        name = f"centralized_seed{seed}"

        run_dir = CENTRAL_DIR / name

        output_dir = TEST_EVAL_DIR / name

        output_dir.mkdir(
            parents=True, exist_ok=True
        )

        checkpoint = run_dir / "best_model.keras"

        with open(run_dir / "summary.json") as f:

            summary = json.load(f)

        keras.backend.clear_session()

        gc.collect()

        model = keras.models.load_model(
            checkpoint,
            compile=False
        )

        assert model.count_params() == 1013492

        inference_start = time.perf_counter()

        logits_list = []
        labels_list = []

        for images, labels in test_ds:

            logits_list.append(
                model(images, training=False).numpy()
            )

            labels_list.append(labels.numpy())

        elapsed = time.perf_counter() - inference_start

        logits = np.concatenate(logits_list)

        y_true = np.concatenate(labels_list)

        assert logits.shape == (1080, 4)

        assert np.isfinite(logits).all()

        assert np.array_equal(
            y_true, y_expected
        )

        metrics, _, _, probs, y_pred = (
            calculate_metrics(y_true, logits)
        )

        confidence = probs.max(axis=1)

        np.savez_compressed(
            output_dir / "test_inference_outputs.npz",
            logits=logits,
            probabilities=probs,
            y_true=y_true,
            y_pred=y_pred,
            confidence=confidence
        )

        predictions = test_df.copy()

        predictions["true_class_index"] = y_true

        predictions["predicted_class_index"] = y_pred

        predictions["true_class"] = [
            CLASS_NAMES[i] for i in y_true
        ]

        predictions["predicted_class"] = [
            CLASS_NAMES[i] for i in y_pred
        ]

        predictions["confidence"] = confidence

        predictions["correct"] = y_true == y_pred

        for i, name_class in enumerate(CLASS_NAMES):

            predictions[f"logit_{name_class}"] = (
                logits[:, i]
            )

            predictions[f"prob_{name_class}"] = (
                probs[:, i]
            )

        predictions.to_csv(
            output_dir / "test_predictions.csv",
            index=False
        )

        inference_summary = {
            "algorithm": "centralized",
            "seed": seed,
            "selected_epoch": summary["best_epoch"],
            "selection_stage": "validation_only",
            "checkpoint_sha256":
                sha256_file(checkpoint),
            "test_manifest_sha256":
                sha256_file(test_path),
            "evaluation_elapsed_seconds": elapsed,
            "retraining_performed": False,
            "test_based_model_selection": False,
            **{
                k: float(v)
                for k, v in metrics.items()
            }
        }

        with open(
            output_dir / "test_inference_summary.json",
            "w"
        ) as f:

            json.dump(
                inference_summary,
                f,
                indent=2,
                allow_nan=False
            )

        print(
            f"\nCentralized seed {seed} | "
            f"Accuracy: {metrics['accuracy']:.6f} | "
            f"Macro-F1: {metrics['macro_f1']:.6f} | "
            f"ROC-AUC: {metrics['macro_roc_auc']:.6f}"
        )

        del model

        gc.collect()

    # ============================================================
    # 7. CONSOLIDATE ALL NINE SAVED INFERENCE OUTPUTS
    # ============================================================

    algorithms = [
        "centralized", "fedavg", "fedprox"
    ]

    all_metrics = []

    all_class_metrics = []

    all_robustness = []

    all_source_metrics = []

    all_source_class = []

    # Duplicate representatives chosen independently
    # of model predictions.

    ordered = test_df.sort_values("sample_id")

    subsets = {
        "full_frozen_test": np.arange(len(test_df)),
        "unique_byte_test": ordered.drop_duplicates(
            "byte_sha256"
        ).index.to_numpy(),
        "unique_pixel_test": ordered.drop_duplicates(
            "pixel_sha256"
        ).index.to_numpy()
    }

    assert len(subsets["unique_byte_test"]) == 1058

    assert len(subsets["unique_pixel_test"]) == 1047

    for algorithm in algorithms:

        for seed in SEEDS:

            experiment = f"{algorithm}_seed{seed}"

            output_dir = TEST_EVAL_DIR / experiment

            with np.load(
                output_dir / "test_inference_outputs.npz",
                allow_pickle=False
            ) as data:

                logits = data["logits"]

                y_true = data["y_true"]

                saved_pred = data["y_pred"]

            assert np.array_equal(
                y_true, y_expected
            )

            prediction_df = pd.read_csv(
                output_dir / "test_predictions.csv"
            )

            assert prediction_df["sample_id"].tolist() == (
                test_df["sample_id"].tolist()
            )

            with open(
                output_dir / "test_inference_summary.json"
            ) as f:

                inference_meta = json.load(f)

            assert inference_meta[
                "test_manifest_sha256"
            ] == sha256_file(test_path)

            metrics, class_records, cm, probs, y_pred = (
                calculate_metrics(y_true, logits)
            )

            assert np.array_equal(
                y_pred, saved_pred
            )

            all_metrics.append({
                "algorithm": algorithm,
                "seed": seed,
                **metrics
            })

            for record in class_records:

                all_class_metrics.append({
                    "algorithm": algorithm,
                    "seed": seed,
                    **record
                })

            pd.DataFrame(
                cm,
                index=CLASS_NAMES,
                columns=CLASS_NAMES
            ).to_csv(
                COMPARE_DIR /
                f"{experiment}_confusion_matrix.csv"
            )

            # Duplicate sensitivity analysis

            for subset_name, indices in subsets.items():

                subset_metrics, _, _, _, _ = (
                    calculate_metrics(
                        y_true[indices],
                        logits[indices]
                    )
                )

                all_robustness.append({
                    "algorithm": algorithm,
                    "seed": seed,
                    "subset": subset_name,
                    **subset_metrics
                })

            # Source-stratified accuracy

            for source in sorted(
                test_df["source"].unique()
            ):

                mask = (
                    test_df["source"].to_numpy() == source
                )

                all_source_metrics.append({
                    "algorithm": algorithm,
                    "seed": seed,
                    "source": source,
                    "samples": int(mask.sum()),
                    "classes_present": int(
                        len(np.unique(y_true[mask]))
                    ),
                    "accuracy": accuracy_score(
                        y_true[mask], y_pred[mask]
                    ),
                    "correct": int(
                        np.sum(
                            y_true[mask] == y_pred[mask]
                        )
                    )
                })

                for c, class_name in enumerate(CLASS_NAMES):

                    class_mask = mask & (y_true == c)

                    if not class_mask.any():

                        continue

                    all_source_class.append({
                        "algorithm": algorithm,
                        "seed": seed,
                        "source": source,
                        "class_name": class_name,
                        "samples": int(class_mask.sum()),
                        "recall": float(
                            np.mean(
                                y_pred[class_mask] == c
                            )
                        )
                    })

            print(experiment, "| ANALYSIS VERIFIED")

    # ============================================================
    # 8. SAVE NINE-MODEL COMPREHENSIVE METRICS
    # ============================================================

    results = pd.DataFrame(all_metrics)

    class_results = pd.DataFrame(all_class_metrics)

    robustness = pd.DataFrame(all_robustness)

    source_results = pd.DataFrame(all_source_metrics)

    source_class_results = pd.DataFrame(
        all_source_class
    )

    assert len(results) == 9

    assert len(class_results) == 36

    results.to_csv(
        COMPARE_DIR /
        "nine_model_comprehensive_metrics.csv",
        index=False
    )

    class_results.to_csv(
        COMPARE_DIR /
        "nine_model_classwise_metrics.csv",
        index=False
    )

    robustness.to_csv(
        COMPARE_DIR /
        "nine_model_duplicate_sensitivity.csv",
        index=False
    )

    source_results.to_csv(
        COMPARE_DIR /
        "nine_model_source_performance.csv",
        index=False
    )

    source_class_results.to_csv(
        COMPARE_DIR /
        "nine_model_source_class_recall.csv",
        index=False
    )

    # ============================================================
    # 9. ALGORITHM MEAN AND STANDARD DEVIATION
    # ============================================================

    metric_names = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "balanced_accuracy",
        "macro_specificity",
        "macro_npv",
        "macro_roc_auc",
        "macro_average_precision",
        "mcc",
        "cohen_kappa",
        "test_loss"
    ]

    summary_records = []

    for algorithm in algorithms:

        group = results[
            results["algorithm"] == algorithm
        ]

        assert len(group) == 3

        for metric in metric_names:

            summary_records.append({
                "algorithm": algorithm,
                "metric": metric,
                "number_of_seeds": 3,
                "mean": group[metric].mean(),
                "std": group[metric].std(ddof=1),
                "minimum": group[metric].min(),
                "maximum": group[metric].max()
            })

    algorithm_summary = pd.DataFrame(
        summary_records
    )

    algorithm_summary.to_csv(
        COMPARE_DIR /
        "three_algorithm_mean_std_metrics.csv",
        index=False
    )

    # ============================================================
    # 10. PAIRED PERFORMANCE DIFFERENCES
    # ============================================================

    paired_records = []

    comparisons = [
        ("centralized", "fedavg"),
        ("centralized", "fedprox"),
        ("fedprox", "fedavg")
    ]

    for first, second in comparisons:

        for seed in SEEDS:

            a = results[
                (results["algorithm"] == first) &
                (results["seed"] == seed)
            ].iloc[0]

            b = results[
                (results["algorithm"] == second) &
                (results["seed"] == seed)
            ].iloc[0]

            paired_records.append({
                "comparison": f"{first}_minus_{second}",
                "seed": seed,
                **{
                    f"{metric}_difference":
                        a[metric] - b[metric]
                    for metric in metric_names
                }
            })

    paired_df = pd.DataFrame(paired_records)

    paired_df.to_csv(
        COMPARE_DIR /
        "paired_three_algorithm_differences.csv",
        index=False
    )

    paired_summary = paired_df.groupby(
        "comparison"
    )[
        [f"{m}_difference" for m in metric_names]
    ].agg(["mean", "std"])

    paired_summary.to_csv(
        COMPARE_DIR /
        "paired_difference_summary.csv"
    )

    robustness_summary = robustness.groupby(
        ["algorithm", "subset"]
    )[
        ["accuracy", "macro_f1", "macro_roc_auc"]
    ].agg(["mean", "std"])

    robustness_summary.to_csv(
        COMPARE_DIR /
        "algorithm_duplicate_sensitivity_summary.csv"
    )

    # ============================================================
    # 11. VERIFY PREVIOUS FEDERATED METRICS
    # ============================================================

    original = pd.read_csv(
        ANALYSIS_DIR /
        "six_model_comprehensive_metrics.csv"
    )

    for _, row in original.iterrows():

        current = results[
            (results["algorithm"] ==
             str(row["algorithm"]).lower()) &
            (results["seed"] == row["seed"])
        ].iloc[0]

        for metric in metric_names:

            if metric in original.columns:

                assert np.isclose(
                    current[metric],
                    row[metric],
                    atol=2e-6,
                    rtol=0
                ), (
                    row["algorithm"],
                    row["seed"],
                    metric,
                    current[metric],
                    row[metric]
                )

    print("\nOriginal federated metrics: VERIFIED")

    # ============================================================
    # 12. PUBLICATION-QUALITY COMPARISON FIGURES
    # ============================================================

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "pdf.fonttype": 42
    })

    display_names = {
        "centralized": "Centralized",
        "fedavg": "FedAvg",
        "fedprox": "FedProx"
    }

    # Figure 1: Mean performance and individual seeds

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    x = np.arange(3)

    for i, algorithm in enumerate(algorithms):

        values = results.loc[
            results["algorithm"] == algorithm,
            "macro_f1"
        ].to_numpy() * 100

        ax.bar(
            i,
            values.mean(),
            yerr=values.std(ddof=1),
            capsize=5,
            alpha=0.65,
            edgecolor="black",
            linewidth=0.8
        )

        ax.scatter(
            i + np.array([-0.08, 0, 0.08]),
            values,
            color="black",
            s=22,
            zorder=3
        )

        ax.text(
            i,
            values.mean() + values.std(ddof=1) + 0.3,
            f"{values.mean():.2f}%",
            ha="center",
            fontsize=9
        )

    ax.set_xticks(
        x,
        [display_names[a] for a in algorithms]
    )

    ax.set_ylabel("Held-out test macro-F1 (%)")

    ax.set_ylim(0, 105)

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIGURE_DIR /
            f"three_algorithm_test_macro_f1.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.show()
    plt.close(fig)

    # Figure 2: Paired seed comparison

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    for algorithm in algorithms:

        group = results[
            results["algorithm"] == algorithm
        ].sort_values("seed")

        ax.plot(
            np.arange(3),
            group["macro_f1"] * 100,
            marker="o",
            linewidth=1.7,
            label=display_names[algorithm]
        )

    ax.set_xticks(
        np.arange(3),
        [str(s) for s in SEEDS]
    )

    ax.set_xlabel("Paired random seed")

    ax.set_ylabel("Held-out test macro-F1 (%)")

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FIGURE_DIR /
            f"paired_seed_test_macro_f1.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.show()
    plt.close(fig)

    # ============================================================
    # 13. SAVE COMPLETION RECORD
    # ============================================================

    completion = {
        "centralized_models_evaluated": 3,
        "federated_models_reused": 6,
        "total_models_compared": 9,
        "seeds": SEEDS,
        "test_samples": 1080,
        "unique_byte_samples": 1058,
        "unique_pixel_samples": 1047,
        "test_manifest_sha256":
            sha256_file(test_path),
        "checkpoint_selection":
            "minimum validation loss",
        "additional_training_performed": False,
        "federated_inference_repeated": False,
        "original_federated_metrics_verified": True,
        "test_based_checkpoint_selection": False,
        "deployed_federated_model_changed": False,
        "centralized_comparison_added_retrospectively": True,
        "statistical_analysis":
            "Descriptive paired comparison across three seeds",
        "independent_external_validation": False,
        "elapsed_seconds":
            time.perf_counter() - START
    }

    with open(
        COMPARE_DIR /
        "nine_model_comparison_completion.json",
        "w"
    ) as f:

        json.dump(completion, f, indent=2)

    # ============================================================
    # 14. FINAL COMPARATIVE REPORT
    # ============================================================

    print("\n" + "=" * 75)
    print("NINE-MODEL HELD-OUT TEST RESULTS")
    print("=" * 75)

    print(
        results[
            [
                "algorithm",
                "seed",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "macro_roc_auc",
                "macro_average_precision",
                "mcc",
                "test_loss"
            ]
        ].round(6).to_string(index=False)
    )

    print("\nALGORITHM MEAN +/- SAMPLE STANDARD DEVIATION")

    for metric in metric_names:

        parts = []

        for algorithm in algorithms:

            row = algorithm_summary[
                (algorithm_summary["algorithm"] == algorithm) &
                (algorithm_summary["metric"] == metric)
            ].iloc[0]

            parts.append(
                f"{display_names[algorithm]}: "
                f"{row['mean']:.6f} +/- "
                f"{row['std']:.6f}"
            )

        print(f"{metric:25s} | " + " | ".join(parts))

    print("\nPAIRED MACRO-F1 DIFFERENCES")

    print(
        paired_df[
            [
                "comparison",
                "seed",
                "macro_f1_difference"
            ]
        ].round(6).to_string(index=False)
    )

    print("\nDUPLICATE SENSITIVITY SUMMARY")

    print(
        robustness_summary.round(6).to_string()
    )

    print("\nResults directory:", COMPARE_DIR)

    print(
        "Elapsed time:",
        round(time.perf_counter() - START, 2),
        "seconds"
    )

    print("\n" + "=" * 75)
    print("STEP 51B PASSED")
    print("All nine models compared.")
    print("Centralized held-out evaluation completed.")
    print("Original federated results verified.")
    print("Deployed federated model unchanged.")
    print("No additional training performed.")
    print("Manuscript preparation not commenced.")
    print("=" * 75)
