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
    # Original notebook cell 101

    # STEP 43H: Final checkpoint reproducibility audit

    import numpy as np
    import pandas as pd
    import json
    import hashlib
    import zipfile

    from pathlib import Path
    from scipy.special import logsumexp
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

    EXPERIMENT_DIR = (
        FINAL_DIR / "fedavg_seed123"
    )

    TEST_EVAL_DIR = (
        FINAL_DIR / "final_test_evaluation"
    )

    TEMP_DIR = (
        TEST_EVAL_DIR /
        "calibration_analysis/temperature_scaling"
    )

    AUDIT_DIR = (
        TEST_EVAL_DIR / "reproducibility_audit"
    )

    AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_PATH = (
        EXPERIMENT_DIR / "best_model.keras"
    )

    print("=" * 70)
    print("FINAL CHECKPOINT REPRODUCIBILITY AUDIT")
    print("=" * 70)

    # 2. Inspect original training records

    with open(
        EXPERIMENT_DIR / "best_checkpoint.json",
        "r"
    ) as f:

        checkpoint_metadata = json.load(f)

    with open(
        EXPERIMENT_DIR / "summary.json",
        "r"
    ) as f:

        training_summary = json.load(f)

    with open(
        FINAL_DIR /
        "final_comparison/model_selection.json",
        "r"
    ) as f:

        model_selection = json.load(f)

    history_df = pd.read_csv(
        EXPERIMENT_DIR / "history.csv"
    )

    print("\nORIGINAL CHECKPOINT METADATA")

    print(
        json.dumps(
            checkpoint_metadata,
            indent=2
        )
    )

    print("\nORIGINAL TRAINING SUMMARY")

    print(
        json.dumps(
            training_summary,
            indent=2
        )
    )

    print("\nTRAINING HISTORY COLUMNS")

    print(history_df.columns.tolist())

    # Locate the selected round without assuming
    # a particular training history column name.

    round_columns = [
        column
        for column in history_df.columns
        if column.lower() in [
            "round",
            "round_number",
            "round_idx",
            "round_index",
            "global_round",
            "communication_round"
        ]
    ]

    selected_history = pd.DataFrame()

    if round_columns:

        round_column = round_columns[0]

        selected_history = history_df[
            pd.to_numeric(
                history_df[round_column],
                errors="coerce"
            ) == 27
        ]

        print("\nORIGINAL ROUND 27 HISTORY")

        print(
            selected_history.to_string(
                index=False
            )
        )

    else:

        print(
            "\nRound column not automatically identified."
        )

        print(history_df.tail().to_string(index=False))

    # 3. Verify checkpoint identity

    checkpoint_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    with open(
        TEMP_DIR / "validation_logits_metadata.json",
        "r"
    ) as f:

        validation_metadata = json.load(f)

    with open(
        TEST_EVAL_DIR /
        "fedavg_seed123/test_inference_summary.json",
        "r"
    ) as f:

        test_metadata = json.load(f)

    with open(
        TEMP_DIR / "temperature_configuration.json",
        "r"
    ) as f:

        temperature_metadata = json.load(f)

    assert (
        checkpoint_hash ==
        validation_metadata["checkpoint_sha256"]
    )

    assert (
        checkpoint_hash ==
        test_metadata["checkpoint_sha256"]
    )

    assert (
        checkpoint_hash ==
        temperature_metadata["checkpoint_sha256"]
    )

    assert model_selection["preferred_algorithm"] == "fedavg"
    assert int(model_selection["selected_seed"]) == 123
    assert int(model_selection["selected_round"]) == 27

    print("\nCHECKPOINT IDENTITY VERIFICATION")

    print("Checkpoint SHA256:", checkpoint_hash)
    print("Validation checkpoint: MATCH")
    print("Test checkpoint: MATCH")
    print("Calibration checkpoint: MATCH")
    print("Original model selection: VERIFIED")

    # 4. Inspect saved Keras archive

    with zipfile.ZipFile(
        MODEL_PATH, "r"
    ) as archive:

        assert archive.testzip() is None

        keras_metadata = json.loads(
            archive.read("metadata.json")
        )

        keras_config = json.loads(
            archive.read("config.json")
        )

    print("\nSAVED KERAS MODEL METADATA")

    print(
        json.dumps(
            keras_metadata,
            indent=2
        )
    )

    print(
        "Saved model class:",
        keras_config.get("class_name")
    )

    print(
        "Saved model name:",
        keras_config.get("config", {}).get("name")
    )

    # 5. Verify validation manifest identity

    validation_manifest_hash = hashlib.sha256(
        (DATA_DIR / "validation.csv").read_bytes()
    ).hexdigest()

    assert (
        validation_manifest_hash ==
        validation_metadata["validation_manifest_sha256"]
    )

    val_df = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    assert len(val_df) == 1080

    # 6. Recalculate restored validation metrics
    # using saved logits, without model inference.

    with np.load(
        TEMP_DIR / "validation_logits.npz"
    ) as data:

        logits = data["logits"].astype(
            np.float64
        )

        labels = data["y_true"].astype(int)

    assert logits.shape == (1080, 4)
    assert np.isfinite(logits).all()

    np.testing.assert_array_equal(
        labels,
        val_df["class_index"].to_numpy(dtype=int)
    )

    predictions = np.argmax(
        logits,
        axis=1
    )

    restored_accuracy = accuracy_score(
        labels,
        predictions
    )

    restored_f1 = f1_score(
        labels,
        predictions,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0
    )

    restored_loss = float(
        np.mean(
            logsumexp(logits, axis=1) -
            logits[
                np.arange(len(labels)),
                labels
            ]
        )
    )

    # Original reported training-time metrics

    original_accuracy = 0.959259
    original_f1 = float(
        model_selection[
            "selected_validation_macro_f1"
        ]
    )

    original_loss = float(
        model_selection[
            "selected_validation_loss"
        ]
    )

    comparison_df = pd.DataFrame([
        {
            "metric": "validation_accuracy",
            "original_training_record": original_accuracy,
            "restored_checkpoint_evaluation": restored_accuracy,
            "difference": (
                restored_accuracy - original_accuracy
            )
        },
        {
            "metric": "validation_macro_f1",
            "original_training_record": original_f1,
            "restored_checkpoint_evaluation": restored_f1,
            "difference": (
                restored_f1 - original_f1
            )
        },
        {
            "metric": "validation_loss",
            "original_training_record": original_loss,
            "restored_checkpoint_evaluation": restored_loss,
            "difference": (
                restored_loss - original_loss
            )
        }
    ])

    comparison_df.to_csv(
        AUDIT_DIR /
        "validation_reproducibility_comparison.csv",
        index=False
    )

    print("\nVALIDATION REPRODUCIBILITY COMPARISON")

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.9f}"
        )
    )

    print(
        "\nRestored correct predictions:",
        int((predictions == labels).sum())
    )

    print(
        "Restored incorrect predictions:",
        int((predictions != labels).sum())
    )

    # 7. Inspect prediction margins

    sorted_logits = np.sort(
        logits,
        axis=1
    )

    logit_margins = (
        sorted_logits[:, -1] -
        sorted_logits[:, -2]
    )

    margin_df = pd.DataFrame({
        "sample_id": val_df["sample_id"],
        "true_class_index": labels,
        "predicted_class_index": predictions,
        "correct": predictions == labels,
        "top_two_logit_margin": logit_margins
    })

    margin_df = margin_df.sort_values(
        "top_two_logit_margin"
    )

    margin_df.to_csv(
        AUDIT_DIR /
        "validation_prediction_margins.csv",
        index=False
    )

    print("\nTEN SMALLEST VALIDATION LOGIT MARGINS")

    print(
        margin_df.head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.9f}"
        )
    )

    # 8. Preserve original and restored evidence

    audit_summary = {
        "algorithm": "fedavg",
        "seed": 123,
        "selected_round": 27,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_identity_verified": True,
        "validation_manifest_sha256": validation_manifest_hash,
        "validation_manifest_verified": True,
        "validation_samples": len(labels),
        "original_training_metrics_preserved": True,
        "restored_validation_metrics": {
            "accuracy": float(restored_accuracy),
            "macro_f1": float(restored_f1),
            "loss": restored_loss
        },
        "validation_discrepancy_present": bool(
            abs(restored_accuracy - original_accuracy)
            > 1e-6
        ),
        "discrepancy_cause": (
            "Not established by the available audit evidence"
        ),
        "model_selection_changed": False,
        "model_weights_modified": False,
        "additional_inference_performed": False,
        "retraining_performed": False
    }

    with open(
        AUDIT_DIR /
        "checkpoint_reproducibility_audit.json",
        "w"
    ) as f:

        json.dump(
            audit_summary,
            f,
            indent=2
        )

    if not selected_history.empty:

        selected_history.to_csv(
            AUDIT_DIR /
            "original_selected_round_history.csv",
            index=False
        )

    print("\n" + "=" * 70)
    print("AUDIT CONCLUSION")
    print("=" * 70)

    print("Checkpoint identity: VERIFIED")
    print("Validation manifest identity: VERIFIED")
    print("Saved validation labels: VERIFIED")
    print("Original training records: PRESERVED")

    print(
        "Validation discrepancy:",
        audit_summary["validation_discrepancy_present"]
    )

    print(
        "Exact discrepancy cause:",
        audit_summary["discrepancy_cause"]
    )

    print("\nSaved audit files:")

    for path in sorted(AUDIT_DIR.iterdir()):

        print(path.name)

    print("\nAudit directory:", AUDIT_DIR)

    print("\n" + "=" * 70)
    print("STEP 43H PASSED")
    print("Checkpoint reproducibility audit completed.")
    print("Original validation-based model selection preserved.")
    print("No additional model inference performed.")
    print("No retraining performed.")
    print("=" * 70)
