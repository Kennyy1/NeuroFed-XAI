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
    # Original notebook cell 96

    # STEP 43E: Comprehensive quantitative performance evaluation

    import numpy as np
    import pandas as pd
    import json

    from pathlib import Path

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        balanced_accuracy_score,
        confusion_matrix,
        roc_auc_score,
        average_precision_score,
        matthews_corrcoef,
        cohen_kappa_score
    )

    # 1. Configuration

    DRIVE_ROOT = args.research_root

    FINAL_DIR = (
        DRIVE_ROOT /
        "federated_final/final_experiments"
    )

    TEST_EVAL_DIR = (
        FINAL_DIR / "final_test_evaluation"
    )

    ANALYSIS_DIR = (
        TEST_EVAL_DIR / "comprehensive_analysis"
    )

    ANALYSIS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    LABELS = [0, 1, 2, 3]

    EXPERIMENTS = [
        ("fedavg", 42),
        ("fedavg", 123),
        ("fedavg", 2026),
        ("fedprox", 42),
        ("fedprox", 123),
        ("fedprox", 2026)
    ]

    SELECTED_EXPERIMENT = "fedavg_seed123"

    overall_results = []
    classwise_results = []

    reference_labels = None
    reference_ids = None
    reference_manifest_hash = None

    print("=" * 70)
    print("COMPREHENSIVE QUANTITATIVE PERFORMANCE EVALUATION")
    print("=" * 70)

    # 2. Analyse saved predictions for each experiment

    for algorithm, seed in EXPERIMENTS:

        experiment_name = f"{algorithm}_seed{seed}"

        result_dir = TEST_EVAL_DIR / experiment_name

        outputs_path = (
            result_dir / "test_inference_outputs.npz"
        )

        predictions_path = (
            result_dir / "test_predictions.csv"
        )

        summary_path = (
            result_dir / "test_inference_summary.json"
        )

        assert outputs_path.is_file()
        assert predictions_path.is_file()
        assert summary_path.is_file()

        with np.load(outputs_path) as data:

            y_true = data["y_true"].copy()
            y_pred = data["y_pred"].copy()
            probabilities = data["probabilities"].copy()

        prediction_df = pd.read_csv(predictions_path)

        with open(summary_path, "r") as f:
            summary = json.load(f)

        # Verify saved data integrity

        assert len(y_true) == 1080
        assert len(y_pred) == 1080
        assert len(prediction_df) == 1080
        assert probabilities.shape == (1080, 4)
        assert np.isfinite(probabilities).all()
        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(1080),
            atol=1e-6
        )

        np.testing.assert_array_equal(
            y_pred,
            np.argmax(probabilities, axis=1)
        )

        np.testing.assert_array_equal(
            y_true,
            prediction_df["true_class_index"].to_numpy()
        )

        np.testing.assert_array_equal(
            y_pred,
            prediction_df["predicted_class_index"].to_numpy()
        )

        sample_ids = (
            prediction_df["sample_id"]
            .astype(str)
            .to_numpy()
        )

        manifest_hash = summary["test_manifest_sha256"]

        if reference_labels is None:

            reference_labels = y_true.copy()
            reference_ids = sample_ids.copy()
            reference_manifest_hash = manifest_hash

        else:

            np.testing.assert_array_equal(
                reference_labels, y_true
            )

            np.testing.assert_array_equal(
                reference_ids, sample_ids
            )

            assert manifest_hash == reference_manifest_hash

        # One-hot encoding for multiclass AUC and AP

        y_true_binary = np.eye(4)[y_true]

        # 3. Calculate confusion matrix

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS
        )

        assert cm.sum() == 1080

        cm_df = pd.DataFrame(
            cm,
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        )

        cm_df.index.name = "actual_class"
        cm_df.columns.name = "predicted_class"

        cm_df.to_csv(
            ANALYSIS_DIR /
            f"{experiment_name}_confusion_matrix.csv"
        )

        # 4. Calculate class-wise performance

        experiment_classwise = []

        for i, class_name in enumerate(CLASS_NAMES):

            tp = int(cm[i, i])
            fn = int(cm[i, :].sum() - tp)
            fp = int(cm[:, i].sum() - tp)
            tn = int(cm.sum() - tp - fn - fp)

            sensitivity = (
                tp / (tp + fn)
                if (tp + fn) else 0.0
            )

            specificity = (
                tn / (tn + fp)
                if (tn + fp) else 0.0
            )

            precision = (
                tp / (tp + fp)
                if (tp + fp) else 0.0
            )

            npv = (
                tn / (tn + fn)
                if (tn + fn) else 0.0
            )

            class_f1 = (
                2 * precision * sensitivity /
                (precision + sensitivity)
                if (precision + sensitivity) else 0.0
            )

            class_auc = roc_auc_score(
                y_true_binary[:, i],
                probabilities[:, i]
            )

            class_ap = average_precision_score(
                y_true_binary[:, i],
                probabilities[:, i]
            )

            class_record = {
                "algorithm": algorithm,
                "seed": seed,
                "class_name": class_name,
                "support": int(tp + fn),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "sensitivity": sensitivity,
                "specificity": specificity,
                "npv": npv,
                "f1_score": class_f1,
                "roc_auc": float(class_auc),
                "average_precision": float(class_ap)
            }

            classwise_results.append(class_record)
            experiment_classwise.append(class_record)

        # 5. Calculate overall performance

        overall_record = {
            "algorithm": algorithm,
            "seed": seed,
            "selected_model": (
                experiment_name == SELECTED_EXPERIMENT
            ),
            "test_samples": len(y_true),

            "accuracy": accuracy_score(
                y_true, y_pred
            ),

            "macro_precision": precision_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            ),

            "macro_recall": recall_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            ),

            "macro_f1": f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            ),

            "balanced_accuracy": balanced_accuracy_score(
                y_true, y_pred
            ),

            "macro_specificity": np.mean([
                r["specificity"]
                for r in experiment_classwise
            ]),

            "macro_npv": np.mean([
                r["npv"]
                for r in experiment_classwise
            ]),

            "macro_roc_auc": roc_auc_score(
                y_true,
                probabilities,
                labels=LABELS,
                multi_class="ovr",
                average="macro"
            ),

            "macro_average_precision": average_precision_score(
                y_true_binary,
                probabilities,
                average="macro"
            ),

            "mcc": matthews_corrcoef(
                y_true, y_pred
            ),

            "cohen_kappa": cohen_kappa_score(
                y_true, y_pred,
                labels=LABELS
            ),

            "test_loss": float(
                summary["test_loss"]
            ),

            "correct_predictions": int(
                np.sum(y_true == y_pred)
            ),

            "incorrect_predictions": int(
                np.sum(y_true != y_pred)
            )
        }

        # Verify agreement with previously saved results

        np.testing.assert_allclose(
            overall_record["accuracy"],
            summary["test_accuracy"],
            atol=1e-8
        )

        np.testing.assert_allclose(
            overall_record["macro_f1"],
            summary["test_macro_f1"],
            atol=1e-8
        )

        overall_results.append(overall_record)

        print(
            f"{algorithm.upper()} | Seed {seed} | "
            f"Accuracy: {overall_record['accuracy']:.6f} | "
            f"F1: {overall_record['macro_f1']:.6f} | "
            f"AUC: {overall_record['macro_roc_auc']:.6f}"
        )

    # 6. Save comprehensive performance tables

    overall_df = pd.DataFrame(overall_results)

    classwise_df = pd.DataFrame(classwise_results)

    assert len(overall_df) == 6
    assert len(classwise_df) == 24

    overall_df.to_csv(
        ANALYSIS_DIR / "six_model_comprehensive_metrics.csv",
        index=False
    )

    classwise_df.to_csv(
        ANALYSIS_DIR / "six_model_classwise_metrics.csv",
        index=False
    )

    # 7. Calculate algorithm-level mean and sample SD

    METRICS = [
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

    algorithm_summary = []

    for algorithm in ["fedavg", "fedprox"]:

        subset = overall_df[
            overall_df["algorithm"] == algorithm
        ]

        assert len(subset) == 3

        for metric in METRICS:

            algorithm_summary.append({
                "algorithm": algorithm,
                "metric": metric,
                "number_of_seeds": 3,
                "mean": subset[metric].mean(),
                "std": subset[metric].std(ddof=1),
                "minimum": subset[metric].min(),
                "maximum": subset[metric].max()
            })

    algorithm_summary_df = pd.DataFrame(
        algorithm_summary
    )

    algorithm_summary_df.to_csv(
        ANALYSIS_DIR / "algorithm_mean_std_metrics.csv",
        index=False
    )

    # 8. Paired differences between algorithms

    paired_records = []

    for seed in [42, 123, 2026]:

        fedavg_row = overall_df[
            (overall_df["algorithm"] == "fedavg") &
            (overall_df["seed"] == seed)
        ].iloc[0]

        fedprox_row = overall_df[
            (overall_df["algorithm"] == "fedprox") &
            (overall_df["seed"] == seed)
        ].iloc[0]

        record = {"seed": seed}

        for metric in METRICS:

            record[f"{metric}_difference"] = (
                fedprox_row[metric] -
                fedavg_row[metric]
            )

        paired_records.append(record)

    paired_df = pd.DataFrame(paired_records)

    paired_df.to_csv(
        ANALYSIS_DIR / "paired_algorithm_differences.csv",
        index=False
    )

    # 9. Extract validation-selected model results

    selected_overall = overall_df[
        (overall_df["algorithm"] == "fedavg") &
        (overall_df["seed"] == 123)
    ].copy()

    selected_classwise = classwise_df[
        (classwise_df["algorithm"] == "fedavg") &
        (classwise_df["seed"] == 123)
    ].copy()

    assert len(selected_overall) == 1
    assert len(selected_classwise) == 4

    selected_overall.to_csv(
        ANALYSIS_DIR / "selected_model_overall_metrics.csv",
        index=False
    )

    selected_classwise.to_csv(
        ANALYSIS_DIR / "selected_model_classwise_metrics.csv",
        index=False
    )

    # 10. Display comprehensive results

    print("\n" + "=" * 70)
    print("SIX-MODEL OVERALL PERFORMANCE")
    print("=" * 70)

    display_columns = [
        "algorithm",
        "seed",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "macro_specificity",
        "macro_roc_auc",
        "macro_average_precision",
        "mcc"
    ]

    print(
        overall_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("ALGORITHM COMPARISON: MEAN +/- SAMPLE SD")
    print("=" * 70)

    for metric in METRICS:

        avg = algorithm_summary_df[
            (algorithm_summary_df["algorithm"] == "fedavg") &
            (algorithm_summary_df["metric"] == metric)
        ].iloc[0]

        prox = algorithm_summary_df[
            (algorithm_summary_df["algorithm"] == "fedprox") &
            (algorithm_summary_df["metric"] == metric)
        ].iloc[0]

        print(
            f"{metric:25s} | "
            f"FedAvg: {avg['mean']:.6f} +/- {avg['std']:.6f} | "
            f"FedProx: {prox['mean']:.6f} +/- {prox['std']:.6f}"
        )

    print("\n" + "=" * 70)
    print("PAIRED DIFFERENCES: FEDPROX MINUS FEDAVG")
    print("=" * 70)

    print(
        paired_df[
            [
                "seed",
                "accuracy_difference",
                "macro_f1_difference",
                "macro_roc_auc_difference",
                "test_loss_difference"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("SELECTED MODEL: FEDAVG SEED 123")
    print("=" * 70)

    for metric in METRICS:

        print(
            f"{metric:25s}: "
            f"{selected_overall.iloc[0][metric]:.6f}"
        )

    print("\nCLASS-WISE PERFORMANCE")

    print(
        selected_classwise[
            [
                "class_name",
                "support",
                "precision",
                "sensitivity",
                "specificity",
                "npv",
                "f1_score",
                "roc_auc",
                "average_precision"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSELECTED MODEL CONFUSION MATRIX")

    selected_cm = pd.read_csv(
        ANALYSIS_DIR /
        "fedavg_seed123_confusion_matrix.csv",
        index_col=0
    )

    print(selected_cm.to_string())

    print("\n" + "=" * 70)
    print("SAVED ANALYSIS FILES")
    print("=" * 70)

    for path in sorted(ANALYSIS_DIR.iterdir()):
        print(path.name)

    print("\nAnalysis directory:", ANALYSIS_DIR)

    print("\n" + "=" * 70)
    print("STEP 43E PASSED")
    print("All six model predictions analysed.")
    print("All 24 class-wise evaluations completed.")
    print("Algorithm mean and sample SD calculated.")
    print("Paired algorithm differences calculated.")
    print("Validation-selected model preserved.")
    print("No additional inference performed.")
    print("No retraining performed.")
    print("=" * 70)


    # Original notebook cell 97

    # STEP 43F: Duplicate sensitivity and source-stratified evaluation

    import numpy as np
    import pandas as pd
    import json

    from pathlib import Path

    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
        average_precision_score
    )

    # 1. Configuration

    DRIVE_ROOT = args.research_root

    FINAL_DIR = (
        DRIVE_ROOT /
        "federated_final/final_experiments"
    )

    TEST_EVAL_DIR = (
        FINAL_DIR / "final_test_evaluation"
    )

    ROBUSTNESS_DIR = (
        TEST_EVAL_DIR / "robustness_analysis"
    )

    ROBUSTNESS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    LABELS = [0, 1, 2, 3]

    EXPERIMENTS = [
        ("fedavg", 42),
        ("fedavg", 123),
        ("fedavg", 2026),
        ("fedprox", 42),
        ("fedprox", 123),
        ("fedprox", 2026)
    ]

    SELECTED_EXPERIMENT = "fedavg_seed123"

    print("=" * 70)
    print("DUPLICATE SENSITIVITY AND SOURCE-STRATIFIED EVALUATION")
    print("=" * 70)

    # 2. Load reference prediction records

    reference_df = pd.read_csv(
        TEST_EVAL_DIR /
        SELECTED_EXPERIMENT /
        "test_predictions.csv"
    )

    required_columns = [
        "sample_id",
        "source",
        "byte_sha256",
        "pixel_sha256",
        "true_class_index",
        "predicted_class_index"
    ]

    for column in required_columns:

        assert column in reference_df.columns, (
            f"Missing column: {column}"
        )

    assert len(reference_df) == 1080
    assert reference_df["sample_id"].is_unique

    for column in ["byte_sha256", "pixel_sha256"]:

        assert reference_df[column].notna().all()

        assert (
            reference_df[column]
            .astype(str)
            .str.fullmatch(r"[a-fA-F0-9]{64}")
            .all()
        )

    # 3. Examine internal duplicate records

    byte_duplicate_count = int(
        reference_df["byte_sha256"].duplicated().sum()
    )

    pixel_duplicate_count = int(
        reference_df["pixel_sha256"].duplicated().sum()
    )

    unique_byte_count = int(
        reference_df["byte_sha256"].nunique()
    )

    unique_pixel_count = int(
        reference_df["pixel_sha256"].nunique()
    )

    duplicate_pixel_records = reference_df[
        reference_df["pixel_sha256"].duplicated(
            keep=False
        )
    ].copy()

    pixel_label_counts = (
        reference_df
        .groupby("pixel_sha256")["true_class_index"]
        .nunique()
    )

    conflicting_pixel_hashes = pixel_label_counts[
        pixel_label_counts > 1
    ].index

    conflicting_records = reference_df[
        reference_df["pixel_sha256"].isin(
            conflicting_pixel_hashes
        )
    ].copy()

    print("\nINTERNAL DUPLICATE AUDIT")

    print("Original test records:", len(reference_df))
    print("Additional byte duplicates:", byte_duplicate_count)
    print("Additional pixel duplicates:", pixel_duplicate_count)
    print("Unique byte hashes:", unique_byte_count)
    print("Unique pixel hashes:", unique_pixel_count)

    print(
        "Pixel groups with conflicting labels:",
        len(conflicting_pixel_hashes)
    )

    duplicate_pixel_records.to_csv(
        ROBUSTNESS_DIR / "internal_pixel_duplicate_records.csv",
        index=False
    )

    conflicting_records.to_csv(
        ROBUSTNESS_DIR / "conflicting_duplicate_labels.csv",
        index=False
    )

    assert len(conflicting_pixel_hashes) == 0, (
        "Conflicting labels detected among identical pixels. "
        "Stop and inspect before deduplicated evaluation."
    )

    # 4. Define deterministic sensitivity subsets

    # Selection is independent of prediction correctness
    # and model confidence.

    sorted_reference = reference_df.sort_values(
        "sample_id",
        kind="stable"
    )

    unique_byte_ids = set(
        sorted_reference.drop_duplicates(
            subset="byte_sha256",
            keep="first"
        )["sample_id"].astype(str)
    )

    unique_pixel_ids = set(
        sorted_reference.drop_duplicates(
            subset="pixel_sha256",
            keep="first"
        )["sample_id"].astype(str)
    )

    full_ids = set(
        reference_df["sample_id"].astype(str)
    )

    SUBSETS = {
        "full_frozen_test": full_ids,
        "unique_byte_test": unique_byte_ids,
        "unique_pixel_test": unique_pixel_ids
    }

    print("\nSENSITIVITY SUBSETS")

    for subset_name, sample_ids in SUBSETS.items():

        print(f"{subset_name}: {len(sample_ids)} records")

        subset_manifest = reference_df[
            reference_df["sample_id"]
            .astype(str)
            .isin(sample_ids)
        ].copy()

        subset_manifest[
            [
                "sample_id",
                "source",
                "true_class_index",
                "byte_sha256",
                "pixel_sha256"
            ]
        ].to_csv(
            ROBUSTNESS_DIR / f"{subset_name}_manifest.csv",
            index=False
        )

    # 5. Examine source-class distribution

    source_class_table = pd.crosstab(
        reference_df["source"],
        reference_df["true_class_index"]
    ).reindex(
        columns=LABELS,
        fill_value=0
    )

    source_class_table.columns = CLASS_NAMES

    source_class_table["total"] = (
        source_class_table.sum(axis=1)
    )

    source_class_table.to_csv(
        ROBUSTNESS_DIR / "source_class_distribution.csv"
    )

    print("\nSOURCE-CLASS DISTRIBUTION")

    print(source_class_table.to_string())

    # 6. Evaluate all six models

    sensitivity_records = []
    source_records = []
    source_class_records = []

    probability_columns = [
        f"prob_{name}"
        for name in CLASS_NAMES
    ]

    for algorithm, seed in EXPERIMENTS:

        experiment_name = f"{algorithm}_seed{seed}"

        df = pd.read_csv(
            TEST_EVAL_DIR /
            experiment_name /
            "test_predictions.csv"
        )

        assert len(df) == 1080

        # Verify all models use identical sample ordering
        # and source metadata.

        for column in [
            "sample_id",
            "source",
            "byte_sha256",
            "pixel_sha256",
            "true_class_index"
        ]:

            np.testing.assert_array_equal(
                df[column].to_numpy(),
                reference_df[column].to_numpy()
            )

        # 6A. Duplicate sensitivity evaluation

        for subset_name, sample_ids in SUBSETS.items():

            subset = df[
                df["sample_id"]
                .astype(str)
                .isin(sample_ids)
            ]

            y_true = subset[
                "true_class_index"
            ].to_numpy(dtype=int)

            y_pred = subset[
                "predicted_class_index"
            ].to_numpy(dtype=int)

            probabilities = subset[
                probability_columns
            ].to_numpy(dtype=float)

            assert len(np.unique(y_true)) == 4

            y_binary = np.eye(4)[y_true]

            sensitivity_records.append({
                "algorithm": algorithm,
                "seed": seed,
                "subset": subset_name,
                "samples": len(subset),

                "accuracy": accuracy_score(
                    y_true, y_pred
                ),

                "macro_precision": precision_score(
                    y_true,
                    y_pred,
                    labels=LABELS,
                    average="macro",
                    zero_division=0
                ),

                "macro_recall": recall_score(
                    y_true,
                    y_pred,
                    labels=LABELS,
                    average="macro",
                    zero_division=0
                ),

                "macro_f1": f1_score(
                    y_true,
                    y_pred,
                    labels=LABELS,
                    average="macro",
                    zero_division=0
                ),

                "macro_roc_auc": roc_auc_score(
                    y_true,
                    probabilities,
                    labels=LABELS,
                    multi_class="ovr",
                    average="macro"
                ),

                "macro_average_precision": (
                    average_precision_score(
                        y_binary,
                        probabilities,
                        average="macro"
                    )
                )
            })

        # 6B. Source-stratified evaluation

        for source, subset in df.groupby(
            "source",
            sort=True
        ):

            y_true = subset[
                "true_class_index"
            ].to_numpy(dtype=int)

            y_pred = subset[
                "predicted_class_index"
            ].to_numpy(dtype=int)

            supported_labels = sorted(
                np.unique(y_true).tolist()
            )

            source_records.append({
                "algorithm": algorithm,
                "seed": seed,
                "source": source,
                "samples": len(subset),
                "supported_classes": len(supported_labels),

                "class_names": "|".join([
                    CLASS_NAMES[i]
                    for i in supported_labels
                ]),

                "accuracy": accuracy_score(
                    y_true, y_pred
                ),

                "correct_predictions": int(
                    np.sum(y_true == y_pred)
                ),

                "incorrect_predictions": int(
                    np.sum(y_true != y_pred)
                )
            })

            # Recall for each class actually represented
            # in this source.

            for class_index in supported_labels:

                class_mask = (
                    y_true == class_index
                )

                class_predictions = y_pred[
                    class_mask
                ]

                correct = int(
                    np.sum(
                        class_predictions == class_index
                    )
                )

                support = int(class_mask.sum())

                source_class_records.append({
                    "algorithm": algorithm,
                    "seed": seed,
                    "source": source,
                    "class_name": CLASS_NAMES[class_index],
                    "support": support,
                    "correct_predictions": correct,
                    "incorrect_predictions": support - correct,
                    "class_recall": correct / support
                })

        print(f"\n{experiment_name}: analysis completed.")

    # 7. Construct and save result tables

    sensitivity_df = pd.DataFrame(
        sensitivity_records
    )

    source_df = pd.DataFrame(
        source_records
    )

    source_class_df = pd.DataFrame(
        source_class_records
    )

    assert len(sensitivity_df) == 18

    sensitivity_df.to_csv(
        ROBUSTNESS_DIR /
        "six_model_duplicate_sensitivity.csv",
        index=False
    )

    source_df.to_csv(
        ROBUSTNESS_DIR /
        "six_model_source_performance.csv",
        index=False
    )

    source_class_df.to_csv(
        ROBUSTNESS_DIR /
        "six_model_source_class_recall.csv",
        index=False
    )

    # 8. Calculate changes after removing duplicates

    difference_records = []

    for algorithm, seed in EXPERIMENTS:

        subset = sensitivity_df[
            (sensitivity_df["algorithm"] == algorithm) &
            (sensitivity_df["seed"] == seed)
        ]

        full = subset[
            subset["subset"] == "full_frozen_test"
        ].iloc[0]

        unique = subset[
            subset["subset"] == "unique_pixel_test"
        ].iloc[0]

        difference_records.append({
            "algorithm": algorithm,
            "seed": seed,
            "full_samples": int(full["samples"]),
            "unique_pixel_samples": int(unique["samples"]),

            "accuracy_difference_pp": (
                unique["accuracy"] - full["accuracy"]
            ) * 100,

            "macro_f1_difference_pp": (
                unique["macro_f1"] - full["macro_f1"]
            ) * 100,

            "macro_roc_auc_difference": (
                unique["macro_roc_auc"] -
                full["macro_roc_auc"]
            )
        })

    difference_df = pd.DataFrame(
        difference_records
    )

    difference_df.to_csv(
        ROBUSTNESS_DIR /
        "unique_pixel_performance_differences.csv",
        index=False
    )

    # 9. Algorithm-level sensitivity summary

    algorithm_sensitivity = (
        sensitivity_df
        .groupby(["algorithm", "subset"])[
            ["accuracy", "macro_f1", "macro_roc_auc"]
        ]
        .agg(["mean", "std"])
    )

    algorithm_sensitivity.columns = [
        f"{metric}_{statistic}"
        for metric, statistic
        in algorithm_sensitivity.columns
    ]

    algorithm_sensitivity = (
        algorithm_sensitivity.reset_index()
    )

    algorithm_sensitivity.to_csv(
        ROBUSTNESS_DIR /
        "algorithm_duplicate_sensitivity_summary.csv",
        index=False
    )

    # 10. Display selected model results

    selected_sensitivity = sensitivity_df[
        (sensitivity_df["algorithm"] == "fedavg") &
        (sensitivity_df["seed"] == 123)
    ]

    selected_source = source_df[
        (source_df["algorithm"] == "fedavg") &
        (source_df["seed"] == 123)
    ]

    selected_source_class = source_class_df[
        (source_class_df["algorithm"] == "fedavg") &
        (source_class_df["seed"] == 123)
    ]

    print("\n" + "=" * 70)
    print("SELECTED MODEL: DUPLICATE SENSITIVITY")
    print("=" * 70)

    print(
        selected_sensitivity[
            [
                "subset",
                "samples",
                "accuracy",
                "macro_f1",
                "macro_roc_auc",
                "macro_average_precision"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("ALL SIX MODELS: UNIQUE-PIXEL PERFORMANCE CHANGES")
    print("=" * 70)

    print(
        difference_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("ALGORITHM-LEVEL DUPLICATE SENSITIVITY")
    print("=" * 70)

    print(
        algorithm_sensitivity.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("SELECTED MODEL: SOURCE-STRATIFIED PERFORMANCE")
    print("=" * 70)

    print(
        selected_source[
            [
                "source",
                "samples",
                "supported_classes",
                "accuracy",
                "correct_predictions",
                "incorrect_predictions"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("SELECTED MODEL: SOURCE-CLASS RECALL")
    print("=" * 70)

    print(
        selected_source_class[
            [
                "source",
                "class_name",
                "support",
                "correct_predictions",
                "incorrect_predictions",
                "class_recall"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # 11. Save methodological audit information

    audit_summary = {
        "original_test_samples": len(reference_df),
        "additional_byte_duplicates": byte_duplicate_count,
        "additional_pixel_duplicates": pixel_duplicate_count,
        "unique_byte_samples": unique_byte_count,
        "unique_pixel_samples": unique_pixel_count,
        "conflicting_pixel_label_groups": int(
            len(conflicting_pixel_hashes)
        ),
        "duplicate_selection_rule": (
            "Lexicographically first sample_id per hash"
        ),
        "primary_test_partition_changed": False,
        "source_evaluation_type": (
            "Within-test source-stratified evaluation"
        ),
        "independent_external_validation": False,
        "test_based_model_selection": False,
        "additional_inference_performed": False,
        "retraining_performed": False
    }

    with open(
        ROBUSTNESS_DIR / "robustness_audit_summary.json",
        "w"
    ) as f:
        json.dump(audit_summary, f, indent=2)

    print("\n" + "=" * 70)
    print("SAVED ROBUSTNESS ANALYSIS FILES")
    print("=" * 70)

    for path in sorted(ROBUSTNESS_DIR.iterdir()):

        print(path.name)

    print("\nResults directory:", ROBUSTNESS_DIR)

    print("\n" + "=" * 70)
    print("STEP 43F PASSED")
    print("Duplicate sensitivity evaluation completed.")
    print("Source-stratified evaluation completed.")
    print("All six models analysed.")
    print("Original frozen test partition preserved.")
    print("Original model selection preserved.")
    print("No additional inference performed.")
    print("No retraining performed.")
    print("=" * 70)
