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
    # Original notebook cell 100

    # STEP 43G.3: Validation-based uncertainty threshold selection

    import numpy as np
    import pandas as pd
    import json

    from pathlib import Path
    from scipy.stats import norm

    # 1. Configuration

    DRIVE_ROOT = args.research_root

    FINAL_DIR = (
        DRIVE_ROOT /
        "federated_final/final_experiments"
    )

    TEST_EVAL_DIR = (
        FINAL_DIR / "final_test_evaluation"
    )

    TEMP_DIR = (
        TEST_EVAL_DIR /
        "calibration_analysis/temperature_scaling"
    )

    UNCERTAINTY_DIR = (
        TEST_EVAL_DIR /
        "calibration_analysis/uncertainty_policy"
    )

    UNCERTAINTY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    TARGET_ACCURACY = 0.99
    MINIMUM_COVERAGE = 0.80

    # Fixed threshold grid, independent of test results

    THRESHOLDS = np.arange(
        500, 1000
    ) / 1000.0

    print("=" * 70)
    print("VALIDATION-BASED UNCERTAINTY POLICY")
    print("=" * 70)

    # 2. Load frozen temperature configuration

    with open(
        TEMP_DIR / "temperature_configuration.json",
        "r"
    ) as f:

        temperature_config = json.load(f)

    temperature = float(
        temperature_config["temperature"]
    )

    assert temperature > 0

    assert (
        temperature_config["optimization_dataset"]
        == "validation"
    )

    assert (
        temperature_config["test_based_parameter_fitting"]
        is False
    )

    print(f"Frozen temperature: {temperature:.8f}")

    # 3. Load calibrated validation outputs ONLY

    with np.load(
        TEMP_DIR / "validation_calibrated_outputs.npz"
    ) as data:

        val_probabilities = data[
            "probabilities"
        ].astype(np.float64)

        val_labels = data["y_true"].astype(int)

        val_predictions = data["y_pred"].astype(int)

        saved_temperature = float(
            data["temperature"]
        )

    assert len(val_labels) == 1080

    assert val_probabilities.shape == (1080, 4)

    assert np.isfinite(val_probabilities).all()

    np.testing.assert_allclose(
        saved_temperature,
        temperature,
        atol=1e-10
    )

    np.testing.assert_allclose(
        val_probabilities.sum(axis=1),
        np.ones(1080),
        atol=1e-6
    )

    np.testing.assert_array_equal(
        val_predictions,
        np.argmax(val_probabilities, axis=1)
    )

    # 4. Wilson confidence interval
    # Descriptive image-level interval only.
    # Does not account for patient/group dependence.

    def wilson_interval(correct, total):

        if total == 0:
            return np.nan, np.nan

        z = norm.ppf(0.975)

        p = correct / total

        denominator = 1 + z**2 / total

        centre = (
            p + z**2 / (2 * total)
        ) / denominator

        margin = (
            z * np.sqrt(
                p * (1 - p) / total +
                z**2 / (4 * total**2)
            )
        ) / denominator

        return (
            max(0.0, centre - margin),
            min(1.0, centre + margin)
        )


    # 5. Threshold evaluation function

    def evaluate_threshold(
        probabilities,
        labels,
        predictions,
        threshold
    ):

        confidence = probabilities.max(axis=1)

        correct = predictions == labels
        incorrect = ~correct

        accepted = confidence >= threshold
        deferred = ~accepted

        n = len(labels)

        accepted_count = int(accepted.sum())
        deferred_count = int(deferred.sum())

        accepted_correct = int(
            (accepted & correct).sum()
        )

        accepted_errors = int(
            (accepted & incorrect).sum()
        )

        deferred_errors = int(
            (deferred & incorrect).sum()
        )

        total_errors = int(incorrect.sum())

        coverage = accepted_count / n

        selective_accuracy = (
            accepted_correct / accepted_count
            if accepted_count else np.nan
        )

        lower_ci, upper_ci = wilson_interval(
            accepted_correct,
            accepted_count
        )

        return {
            "confidence_threshold": float(threshold),
            "total_samples": n,
            "accepted_samples": accepted_count,
            "deferred_samples": deferred_count,
            "coverage": coverage,
            "deferral_rate": deferred_count / n,
            "accepted_correct": accepted_correct,
            "accepted_errors": accepted_errors,
            "deferred_errors": deferred_errors,
            "total_errors": total_errors,
            "selective_accuracy": selective_accuracy,
            "selective_risk": (
                accepted_errors / accepted_count
                if accepted_count else np.nan
            ),
            "error_capture_rate": (
                deferred_errors / total_errors
                if total_errors else np.nan
            ),
            "wilson_95_lower": lower_ci,
            "wilson_95_upper": upper_ci
        }


    # 6. Search thresholds using validation data ONLY

    validation_records = []

    for threshold in THRESHOLDS:

        record = evaluate_threshold(
            val_probabilities,
            val_labels,
            val_predictions,
            threshold
        )

        record["meets_accuracy_target"] = bool(
            record["selective_accuracy"]
            >= TARGET_ACCURACY
        )

        record["meets_coverage_target"] = bool(
            record["coverage"]
            >= MINIMUM_COVERAGE
        )

        validation_records.append(record)

    validation_search_df = pd.DataFrame(
        validation_records
    )

    validation_search_df.to_csv(
        UNCERTAINTY_DIR /
        "validation_threshold_search.csv",
        index=False
    )

    eligible = validation_search_df[
        validation_search_df["meets_accuracy_target"] &
        validation_search_df["meets_coverage_target"]
    ].copy()

    print("\nVALIDATION THRESHOLD SEARCH")

    print("Thresholds evaluated:", len(THRESHOLDS))

    print(
        "Minimum selective accuracy:",
        TARGET_ACCURACY
    )

    print(
        "Minimum coverage:",
        MINIMUM_COVERAGE
    )

    print("Eligible thresholds:", len(eligible))

    # 7. Select and freeze the validation-based policy

    policy = {
        "algorithm": "fedavg",
        "seed": 123,
        "selected_round": 27,
        "temperature": temperature,
        "minimum_selective_accuracy": TARGET_ACCURACY,
        "minimum_coverage": MINIMUM_COVERAGE,
        "threshold_search_minimum": 0.500,
        "threshold_search_maximum": 0.999,
        "threshold_search_increment": 0.001,
        "selection_dataset": "validation",
        "selection_rule": (
            "Maximum coverage among eligible thresholds; "
            "then highest selective accuracy; "
            "then lowest threshold"
        ),
        "test_based_threshold_selection": False,
        "clinical_safety_validated": False,
        "checkpoint_sha256": (
            temperature_config["checkpoint_sha256"]
        ),
        "validation_manifest_sha256": (
            temperature_config["validation_manifest_sha256"]
        )
    }

    if eligible.empty:

        policy["status"] = "no_feasible_threshold"

        policy["confidence_threshold"] = None

        with open(
            UNCERTAINTY_DIR /
            "frozen_uncertainty_policy.json",
            "w"
        ) as f:

            json.dump(policy, f, indent=2)

        print("\nNO FEASIBLE THRESHOLD FOUND")

        print(
            "No threshold satisfied both "
            "validation operating criteria."
        )

        print(
            "Test evaluation has not been performed."
        )

        print(
            "No automatic relaxation of targets."
        )

    else:

        eligible = eligible.sort_values(
            [
                "coverage",
                "selective_accuracy",
                "confidence_threshold"
            ],
            ascending=[False, False, True]
        )

        selected_threshold = float(
            eligible.iloc[0]["confidence_threshold"]
        )

        validation_result = evaluate_threshold(
            val_probabilities,
            val_labels,
            val_predictions,
            selected_threshold
        )

        policy["status"] = "threshold_selected"

        policy["confidence_threshold"] = (
            selected_threshold
        )

        policy["validation_coverage"] = (
            validation_result["coverage"]
        )

        policy["validation_selective_accuracy"] = (
            validation_result["selective_accuracy"]
        )

        # Save policy BEFORE accessing test probabilities

        with open(
            UNCERTAINTY_DIR /
            "frozen_uncertainty_policy.json",
            "w"
        ) as f:

            json.dump(policy, f, indent=2)

        print("\nFROZEN VALIDATION-SELECTED POLICY")

        print(
            f"Confidence threshold: "
            f"{selected_threshold:.3f}"
        )

        print(
            f"Validation coverage: "
            f"{validation_result['coverage']:.6f}"
        )

        print(
            f"Validation selective accuracy: "
            f"{validation_result['selective_accuracy']:.6f}"
        )

        # 8. Apply frozen policy to saved test outputs

        with np.load(
            TEMP_DIR / "test_calibrated_outputs.npz"
        ) as data:

            test_probabilities = data[
                "probabilities"
            ].astype(np.float64)

            test_labels = data["y_true"].astype(int)

            test_predictions = data["y_pred"].astype(int)

            test_temperature = float(
                data["temperature"]
            )

        assert len(test_labels) == 1080

        assert test_probabilities.shape == (1080, 4)

        assert np.isfinite(test_probabilities).all()

        np.testing.assert_allclose(
            test_temperature,
            temperature,
            atol=1e-10
        )

        np.testing.assert_allclose(
            test_probabilities.sum(axis=1),
            np.ones(1080),
            atol=1e-6
        )

        np.testing.assert_array_equal(
            test_predictions,
            np.argmax(test_probabilities, axis=1)
        )

        test_result = evaluate_threshold(
            test_probabilities,
            test_labels,
            test_predictions,
            selected_threshold
        )

        # 9. Save validation and test policy results

        policy_results_df = pd.DataFrame([
            {
                "dataset": "validation",
                **validation_result
            },
            {
                "dataset": "test",
                **test_result
            }
        ])

        policy_results_df.to_csv(
            UNCERTAINTY_DIR /
            "frozen_policy_performance.csv",
            index=False
        )

        # 10. Evaluate class-specific deferral behaviour

        classwise_records = []

        for dataset_name, probabilities, labels, predictions in [
            (
                "validation",
                val_probabilities,
                val_labels,
                val_predictions
            ),
            (
                "test",
                test_probabilities,
                test_labels,
                test_predictions
            )
        ]:

            for class_index, class_name in enumerate(
                CLASS_NAMES
            ):

                mask = labels == class_index

                result = evaluate_threshold(
                    probabilities[mask],
                    labels[mask],
                    predictions[mask],
                    selected_threshold
                )

                classwise_records.append({
                    "dataset": dataset_name,
                    "class_name": class_name,
                    **result
                })

        classwise_df = pd.DataFrame(
            classwise_records
        )

        classwise_df.to_csv(
            UNCERTAINTY_DIR /
            "classwise_uncertainty_policy.csv",
            index=False
        )

        # 11. Save image-level test decisions

        test_df = pd.read_csv(
            TEST_EVAL_DIR /
            "fedavg_seed123/test_predictions.csv"
        )

        assert len(test_df) == 1080

        np.testing.assert_array_equal(
            test_df["true_class_index"].to_numpy(),
            test_labels
        )

        np.testing.assert_array_equal(
            test_df["predicted_class_index"].to_numpy(),
            test_predictions
        )

        calibrated_confidence = (
            test_probabilities.max(axis=1)
        )

        accepted = (
            calibrated_confidence >= selected_threshold
        )

        test_df["calibrated_confidence"] = (
            calibrated_confidence
        )

        test_df["confidence_threshold"] = (
            selected_threshold
        )

        test_df["decision_status"] = np.where(
            accepted,
            "prediction_displayed",
            "uncertain_deferred"
        )

        for i, class_name in enumerate(CLASS_NAMES):

            test_df[f"calibrated_prob_{class_name}"] = (
                test_probabilities[:, i]
            )

        test_df.to_csv(
            UNCERTAINTY_DIR /
            "test_uncertainty_decisions.csv",
            index=False
        )

        # 12. Identify remaining accepted errors

        accepted_errors = test_df[
            accepted &
            (test_predictions != test_labels)
        ].copy()

        accepted_errors = accepted_errors.sort_values(
            "calibrated_confidence",
            ascending=False
        )

        accepted_errors.to_csv(
            UNCERTAINTY_DIR /
            "remaining_accepted_errors.csv",
            index=False
        )

        # 13. Source-stratified policy evaluation

        source_records = []

        for source in sorted(
            test_df["source"].unique()
        ):

            mask = (
                test_df["source"].to_numpy() == source
            )

            result = evaluate_threshold(
                test_probabilities[mask],
                test_labels[mask],
                test_predictions[mask],
                selected_threshold
            )

            source_records.append({
                "source": source,
                **result
            })

        source_df = pd.DataFrame(
            source_records
        )

        source_df.to_csv(
            UNCERTAINTY_DIR /
            "source_uncertainty_policy.csv",
            index=False
        )

        # 14. Display experimental results

        print("\n" + "=" * 70)
        print("FROZEN POLICY: VALIDATION AND TEST PERFORMANCE")
        print("=" * 70)

        columns = [
            "dataset",
            "confidence_threshold",
            "accepted_samples",
            "deferred_samples",
            "coverage",
            "selective_accuracy",
            "accepted_errors",
            "deferred_errors",
            "error_capture_rate"
        ]

        print(
            policy_results_df[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

        print("\nDESCRIPTIVE IMAGE-LEVEL WILSON INTERVALS")

        print(
            policy_results_df[
                [
                    "dataset",
                    "selective_accuracy",
                    "wilson_95_lower",
                    "wilson_95_upper"
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

        print("\nCLASS-WISE TEST POLICY PERFORMANCE")

        print(
            classwise_df[
                classwise_df["dataset"] == "test"
            ][
                [
                    "class_name",
                    "total_samples",
                    "accepted_samples",
                    "deferred_samples",
                    "coverage",
                    "selective_accuracy",
                    "accepted_errors"
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

        print("\nSOURCE-STRATIFIED TEST POLICY PERFORMANCE")

        print(
            source_df[
                [
                    "source",
                    "total_samples",
                    "coverage",
                    "selective_accuracy",
                    "accepted_errors",
                    "deferred_errors"
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

        print("\nREMAINING ACCEPTED MISCLASSIFICATIONS")

        print(
            accepted_errors[
                [
                    "sample_id",
                    "source",
                    "true_class",
                    "predicted_class",
                    "calibrated_confidence"
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

        print("\nTEST OPERATING TARGETS")

        print(
            "Accuracy target achieved:",
            test_result["selective_accuracy"]
            >= TARGET_ACCURACY
        )

        print(
            "Coverage target achieved:",
            test_result["coverage"]
            >= MINIMUM_COVERAGE
        )

        print("\n" + "=" * 70)
        print("STEP 43G.3 PASSED")
        print("Threshold selected exclusively on validation data.")
        print("Frozen policy evaluated on saved test probabilities.")
        print("No test-based threshold optimisation.")
        print("No additional model inference.")
        print("No retraining performed.")
        print("=" * 70)

    print("\nSAVED UNCERTAINTY POLICY FILES")

    for path in sorted(UNCERTAINTY_DIR.iterdir()):

        print(path.name)

    print("\nResults directory:", UNCERTAINTY_DIR)
