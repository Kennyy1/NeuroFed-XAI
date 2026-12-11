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
    # Original notebook cell 93

    # STEP 43B.3: Restore exact original preprocessing pipeline

    import tensorflow as tf
    import numpy as np
    import pandas as pd
    from pathlib import Path

    # 1. Define project paths and configuration

    DRIVE_ROOT = args.research_root

    PROJECT_ROOT = args.project_root

    DATA_DIR = (
        PROJECT_ROOT /
        "experiments/leakage_aware_v2/phase5/v001/data"
    )

    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 32
    NUM_CLASSES = 4

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    assert (DATA_DIR / "test.csv").is_file(), "Test manifest missing."

    # 2. Restore original image-loading function

    def load_image(path, label):

        image = tf.io.read_file(path)
        image = tf.io.decode_png(image, channels=3)
        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.cast(image, tf.float32)

        return image, tf.cast(label, tf.int32)


    # 3. Restore original dataset preparation function

    def make_dataset(df, training=False, seed=42):

        paths = [
            str(PROJECT_ROOT / p)
            for p in df["image_path"]
        ]

        labels = df["class_index"].astype("int32").to_numpy()

        ds = tf.data.Dataset.from_tensor_slices(
            (paths, labels)
        )

        if training:
            ds = ds.shuffle(
                buffer_size=len(df),
                seed=seed,
                reshuffle_each_iteration=True
            )

        ds = ds.map(
            load_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )

        ds = ds.batch(BATCH_SIZE)
        ds = ds.prefetch(tf.data.AUTOTUNE)

        return ds


    # 4. Construct frozen test dataset

    test_df = pd.read_csv(DATA_DIR / "test.csv")

    assert len(test_df) == 1080

    test_ds = make_dataset(test_df, training=False)

    # 5. Verify all batches without model inference

    print("=" * 60)
    print("ORIGINAL PREPROCESSING CONSISTENCY VERIFICATION")
    print("=" * 60)

    total_images = 0
    total_batches = 0

    pixel_min = float("inf")
    pixel_max = float("-inf")

    observed_labels = []

    for images, labels in test_ds:

        assert tuple(images.shape[1:]) == (224, 224, 3)
        assert images.dtype == tf.float32
        assert labels.dtype == tf.int32

        tf.debugging.assert_all_finite(
            images,
            "Invalid image values detected."
        )

        pixel_min = min(
            pixel_min,
            float(tf.reduce_min(images))
        )

        pixel_max = max(
            pixel_max,
            float(tf.reduce_max(images))
        )

        total_images += int(images.shape[0])
        total_batches += 1

        observed_labels.extend(labels.numpy().tolist())

        if total_batches % 10 == 0:
            print(
                f"Verified {total_batches} batches "
                f"({total_images} images)"
            )

    # 6. Verify label order and pixel range

    np.testing.assert_array_equal(
        np.asarray(observed_labels, dtype=np.int32),
        test_df["class_index"].to_numpy(dtype=np.int32)
    )

    assert total_images == 1080
    assert total_batches == 34
    assert pixel_min >= 0.0
    assert pixel_max <= 255.0

    # 7. Display final verification results

    print("\nFINAL PREPROCESSING SUMMARY")
    print("-" * 60)

    print("Image decoder: tf.io.decode_png")
    print("Resize method: Bilinear (TensorFlow default)")
    print("Image dimensions:", IMAGE_SIZE)
    print("Image channels: 3")
    print("Image dtype: float32")
    print("Minimum pixel intensity:", pixel_min)
    print("Maximum pixel intensity:", pixel_max)
    print("Total verified images:", total_images)
    print("Total verified batches:", total_batches)
    print("Label order: VERIFIED")
    print("External normalisation: DISABLED")
    print("Shuffling: DISABLED")
    print("Original preprocessing: RESTORED")
    print("Selected model in memory:",
          "selected_model" in globals())

    print("\n" + "=" * 60)
    print("STEP 43B.3 PASSED")
    print("Original preprocessing pipeline verified.")
    print("All test images successfully decoded.")
    print("No training performed.")
    print("No model inference performed.")
    print("=" * 60)


    selected_model = tf.keras.models.load_model(DRIVE_ROOT / "federated_final/final_experiments/fedavg_seed123/best_model.keras", compile=False)


    # Original notebook cell 94

    # STEP 43C: Final held-out test inference

    import tensorflow as tf
    import numpy as np
    import pandas as pd
    import json
    import time
    import hashlib

    from pathlib import Path
    from sklearn.metrics import accuracy_score, f1_score

    # 1. Define permanent paths

    DRIVE_ROOT = args.research_root

    FINAL_DIR = (
        DRIVE_ROOT /
        "federated_final/final_experiments"
    )

    MODEL_PATH = (
        FINAL_DIR / "fedavg_seed123/best_model.keras"
    )

    TEST_RESULTS_DIR = (
        FINAL_DIR / "final_test_evaluation" /
        "fedavg_seed123"
    )

    TEST_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    PREDICTIONS_PATH = (
        TEST_RESULTS_DIR / "test_predictions.csv"
    )

    assert not PREDICTIONS_PATH.exists(), (
        "Saved test predictions already exist. "
        "Do not repeat inference."
    )

    # 2. Verify experimental configuration

    assert "selected_model" in globals()
    assert "test_ds" in globals()
    assert "test_df" in globals()

    assert len(test_df) == 1080
    assert selected_model.count_params() == 1013492
    assert selected_model.layers[-1].activation.__name__ == "linear"

    with open(
        FINAL_DIR / "final_comparison/model_selection.json",
        "r"
    ) as f:
        selection = json.load(f)

    assert selection["preferred_algorithm"].lower() == "fedavg"
    assert int(selection["selected_seed"]) == 123
    assert int(selection["selected_round"]) == 27
    assert selection["test_set_used"] is False

    print("=" * 60)
    print("FINAL HELD-OUT TEST INFERENCE")
    print("=" * 60)

    print("Algorithm: FedAvg")
    print("Seed: 123")
    print("Selected round: 27")
    print("Test images:", len(test_df))
    print("Batch size: 32")
    print("TensorFlow version:", tf.__version__)
    print("Keras version:", tf.keras.__version__)

    # 3. Perform inference without training

    all_logits = []
    all_labels = []

    start_time = time.perf_counter()

    print("\nStarting final test inference...")

    for batch_index, (images, labels) in enumerate(
        test_ds, start=1
    ):

        logits = selected_model(
            images,
            training=False
        )

        tf.debugging.assert_all_finite(
            logits,
            "Invalid model outputs detected."
        )

        all_logits.append(logits.numpy())
        all_labels.append(labels.numpy())

        if batch_index % 5 == 0 or batch_index == 34:

            processed = sum(
                len(batch) for batch in all_labels
            )

            print(
                f"Batch {batch_index}/34 | "
                f"Processed {processed}/1080 images",
                flush=True
            )

    elapsed_time = time.perf_counter() - start_time

    # 4. Combine inference outputs

    test_logits = np.concatenate(
        all_logits, axis=0
    )

    y_true = np.concatenate(
        all_labels, axis=0
    )

    test_probabilities = tf.nn.softmax(
        test_logits, axis=1
    ).numpy()

    y_pred = np.argmax(
        test_probabilities, axis=1
    )

    confidence = np.max(
        test_probabilities, axis=1
    )

    # 5. Verify prediction integrity

    assert test_logits.shape == (1080, 4)
    assert test_probabilities.shape == (1080, 4)
    assert y_true.shape == (1080,)
    assert y_pred.shape == (1080,)

    assert np.isfinite(test_logits).all()
    assert np.isfinite(test_probabilities).all()

    np.testing.assert_array_equal(
        y_true,
        test_df["class_index"].to_numpy(
            dtype=np.int32
        )
    )

    np.testing.assert_allclose(
        test_probabilities.sum(axis=1),
        np.ones(1080),
        atol=1e-6
    )

    # 6. Calculate initial performance metrics

    test_accuracy = accuracy_score(
        y_true, y_pred
    )

    test_macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0
    )

    test_loss = float(
        tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(
                y_true,
                test_logits,
                from_logits=True
            )
        ).numpy()
    )

    correct_predictions = int(
        np.sum(y_true == y_pred)
    )

    incorrect_predictions = int(
        np.sum(y_true != y_pred)
    )

    # 7. Construct permanent prediction records

    predictions_df = test_df.copy()

    predictions_df["true_class_index"] = y_true
    predictions_df["predicted_class_index"] = y_pred

    predictions_df["true_class"] = [
        CLASS_NAMES[i] for i in y_true
    ]

    predictions_df["predicted_class"] = [
        CLASS_NAMES[i] for i in y_pred
    ]

    predictions_df["confidence"] = confidence

    predictions_df["correct"] = (
        y_true == y_pred
    )

    for index, class_name in enumerate(CLASS_NAMES):

        predictions_df[f"logit_{class_name}"] = (
            test_logits[:, index]
        )

        predictions_df[f"prob_{class_name}"] = (
            test_probabilities[:, index]
        )

    # 8. Save experimental outputs

    np.savez_compressed(
        TEST_RESULTS_DIR / "test_inference_outputs.npz",
        logits=test_logits,
        probabilities=test_probabilities,
        y_true=y_true,
        y_pred=y_pred,
        confidence=confidence
    )

    summary = {
        "algorithm": "fedavg",
        "seed": 123,
        "selected_round": 27,
        "selection_stage": "validation_only",
        "test_samples": 1080,
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(test_macro_f1),
        "test_loss": test_loss,
        "correct_predictions": correct_predictions,
        "incorrect_predictions": incorrect_predictions,
        "evaluation_elapsed_seconds": elapsed_time,
        "batch_size": 32,
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
        "checkpoint_sha256": hashlib.sha256(
            MODEL_PATH.read_bytes()
        ).hexdigest(),
        "test_manifest_sha256": hashlib.sha256(
            (DATA_DIR / "test.csv").read_bytes()
        ).hexdigest(),
        "checkpoint_path": str(MODEL_PATH),
        "retraining_performed": False,
        "test_based_model_selection": False
    }

    with open(
        TEST_RESULTS_DIR / "test_inference_summary.json",
        "w"
    ) as f:
        json.dump(summary, f, indent=2)

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    # 9. Verify saved results

    saved_predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    assert len(saved_predictions) == 1080

    np.testing.assert_array_equal(
        saved_predictions["predicted_class_index"],
        y_pred
    )

    # 10. Display final results

    print("\n" + "=" * 60)
    print("INITIAL HELD-OUT TEST RESULTS")
    print("=" * 60)

    print(f"Test accuracy: {test_accuracy:.6f}")
    print(f"Test accuracy (%): {test_accuracy * 100:.4f}")
    print(f"Test macro-F1: {test_macro_f1:.6f}")
    print(f"Test loss: {test_loss:.6f}")

    print("Correct predictions:", correct_predictions)
    print("Incorrect predictions:", incorrect_predictions)

    print(
        f"Evaluation elapsed time: "
        f"{elapsed_time:.2f} seconds"
    )

    print("\nSAVED EXPERIMENTAL OUTPUTS")

    for path in sorted(TEST_RESULTS_DIR.iterdir()):
        print(path.name)

    print("\nResults directory:", TEST_RESULTS_DIR)

    print("\n" + "=" * 60)
    print("STEP 43C PASSED")
    print("All 1,080 test images evaluated.")
    print("Predictions and probabilities saved.")
    print("Original model selection preserved.")
    print("No retraining performed.")
    print("=" * 60)


    # Original notebook cell 95

    # STEP 43D: Held-out evaluation of remaining five models

    import tensorflow as tf
    import numpy as np
    import pandas as pd
    import json
    import time
    import hashlib

    from pathlib import Path
    from sklearn.metrics import accuracy_score, f1_score

    # 1. Configuration

    DRIVE_ROOT = args.research_root

    FINAL_DIR = (
        DRIVE_ROOT /
        "federated_final/final_experiments"
    )

    TEST_EVAL_DIR = (
        FINAL_DIR / "final_test_evaluation"
    )

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    EXPERIMENTS = [
        ("fedavg", 42),
        ("fedavg", 123),
        ("fedavg", 2026),
        ("fedprox", 42),
        ("fedprox", 123),
        ("fedprox", 2026)
    ]

    assert "test_ds" in globals()
    assert "test_df" in globals()
    assert len(test_df) == 1080

    expected_labels = test_df["class_index"].to_numpy(
        dtype=np.int32
    )

    manifest_hash = hashlib.sha256(
        (DATA_DIR / "test.csv").read_bytes()
    ).hexdigest()

    all_results = []

    print("=" * 65)
    print("SIX-MODEL HELD-OUT TEST EVALUATION")
    print("=" * 65)

    # 2. Evaluate each saved checkpoint

    for algorithm, seed in EXPERIMENTS:

        experiment_name = f"{algorithm}_seed{seed}"

        model_path = (
            FINAL_DIR / experiment_name / "best_model.keras"
        )

        result_dir = TEST_EVAL_DIR / experiment_name

        result_dir.mkdir(parents=True, exist_ok=True)

        summary_path = (
            result_dir / "test_inference_summary.json"
        )

        predictions_path = (
            result_dir / "test_predictions.csv"
        )

        outputs_path = (
            result_dir / "test_inference_outputs.npz"
        )

        assert model_path.is_file(), (
            f"Missing checkpoint: {model_path}"
        )

        checkpoint_hash = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()

        print("\n" + "-" * 65)
        print(f"EXPERIMENT: {algorithm.upper()} | SEED: {seed}")
        print("-" * 65)

        # Reuse verified completed inference

        if (
            summary_path.is_file()
            and predictions_path.is_file()
            and outputs_path.is_file()
        ):

            with open(summary_path, "r") as f:
                summary = json.load(f)

            assert summary["checkpoint_sha256"] == checkpoint_hash
            assert summary["test_manifest_sha256"] == manifest_hash

            saved_df = pd.read_csv(predictions_path)

            assert len(saved_df) == 1080

            np.testing.assert_array_equal(
                saved_df["sample_id"].astype(str).to_numpy(),
                test_df["sample_id"].astype(str).to_numpy()
            )

            with np.load(outputs_path) as saved:

                np.testing.assert_array_equal(
                    saved["y_true"], expected_labels
                )

                assert saved["logits"].shape == (1080, 4)
                assert saved["probabilities"].shape == (1080, 4)

                np.testing.assert_array_equal(
                    saved["y_pred"],
                    saved_df["predicted_class_index"].to_numpy()
                )

            print("Existing verified results found.")
            print("Skipping repeated inference.")

            all_results.append(summary)

            continue

        # Load original trained model

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        assert model.count_params() == 1013492
        assert tuple(model.input_shape[1:]) == (224, 224, 3)
        assert model.output_shape[-1] == 4
        assert model.layers[-1].activation.__name__ == "linear"

        # Read best checkpoint information

        with open(
            FINAL_DIR / experiment_name / "best_checkpoint.json",
            "r"
        ) as f:
            checkpoint_info = json.load(f)

        # Perform inference

        all_logits = []
        all_labels = []

        start_time = time.perf_counter()

        for batch_index, (images, labels) in enumerate(
            test_ds, start=1
        ):

            logits = model(images, training=False)

            tf.debugging.assert_all_finite(
                logits,
                "Invalid model output."
            )

            all_logits.append(logits.numpy())
            all_labels.append(labels.numpy())

            if batch_index % 10 == 0 or batch_index == 34:

                processed = sum(
                    len(batch) for batch in all_labels
                )

                print(
                    f"Batch {batch_index}/34 | "
                    f"Processed {processed}/1080",
                    flush=True
                )

        elapsed_time = time.perf_counter() - start_time

        # 3. Combine and verify outputs

        test_logits = np.concatenate(all_logits, axis=0)

        y_true = np.concatenate(all_labels, axis=0)

        probabilities = tf.nn.softmax(
            test_logits, axis=1
        ).numpy()

        y_pred = np.argmax(probabilities, axis=1)

        confidence = np.max(probabilities, axis=1)

        assert test_logits.shape == (1080, 4)
        assert probabilities.shape == (1080, 4)

        assert np.isfinite(test_logits).all()
        assert np.isfinite(probabilities).all()

        np.testing.assert_array_equal(
            y_true, expected_labels
        )

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(1080),
            atol=1e-6
        )

        # 4. Calculate performance metrics

        accuracy = accuracy_score(y_true, y_pred)

        macro_f1 = f1_score(
            y_true,
            y_pred,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0
        )

        test_loss = float(
            tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(
                    y_true,
                    test_logits,
                    from_logits=True
                )
            ).numpy()
        )

        correct = int(np.sum(y_true == y_pred))
        incorrect = int(np.sum(y_true != y_pred))

        # 5. Construct prediction records

        predictions_df = test_df.copy()

        predictions_df["true_class_index"] = y_true
        predictions_df["predicted_class_index"] = y_pred

        predictions_df["true_class"] = [
            CLASS_NAMES[i] for i in y_true
        ]

        predictions_df["predicted_class"] = [
            CLASS_NAMES[i] for i in y_pred
        ]

        predictions_df["confidence"] = confidence

        predictions_df["correct"] = (
            y_true == y_pred
        )

        for index, class_name in enumerate(CLASS_NAMES):

            predictions_df[f"logit_{class_name}"] = (
                test_logits[:, index]
            )

            predictions_df[f"prob_{class_name}"] = (
                probabilities[:, index]
            )

        # 6. Save results permanently

        np.savez_compressed(
            outputs_path,
            logits=test_logits,
            probabilities=probabilities,
            y_true=y_true,
            y_pred=y_pred,
            confidence=confidence
        )

        predictions_df.to_csv(
            predictions_path,
            index=False
        )

        summary = {
            "algorithm": algorithm,
            "seed": seed,
            "selection_stage": "validation_only",
            "test_samples": 1080,
            "test_accuracy": float(accuracy),
            "test_macro_f1": float(macro_f1),
            "test_loss": test_loss,
            "correct_predictions": correct,
            "incorrect_predictions": incorrect,
            "evaluation_elapsed_seconds": elapsed_time,
            "batch_size": 32,
            "tensorflow_version": tf.__version__,
            "keras_version": tf.keras.__version__,
            "checkpoint_sha256": checkpoint_hash,
            "test_manifest_sha256": manifest_hash,
            "checkpoint_path": str(model_path),
            "checkpoint_metadata": checkpoint_info,
            "retraining_performed": False,
            "test_based_model_selection": False
        }

        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        saved_df = pd.read_csv(predictions_path)

        assert len(saved_df) == 1080

        np.testing.assert_array_equal(
            saved_df["predicted_class_index"].to_numpy(),
            y_pred
        )

        all_results.append(summary)

        print(f"\nTest accuracy: {accuracy:.6f}")
        print(f"Test macro-F1: {macro_f1:.6f}")
        print(f"Test loss: {test_loss:.6f}")
        print(f"Correct predictions: {correct}")
        print(f"Incorrect predictions: {incorrect}")
        print(f"Elapsed time: {elapsed_time:.2f} seconds")
        print("Results saved successfully.")

        del model

    # 7. Construct six-model comparison table

    assert len(all_results) == 6

    results_df = pd.DataFrame(all_results)

    comparison_columns = [
        "algorithm",
        "seed",
        "test_samples",
        "test_accuracy",
        "test_macro_f1",
        "test_loss",
        "correct_predictions",
        "incorrect_predictions"
    ]

    comparison_df = results_df[
        comparison_columns
    ].copy()

    comparison_df = comparison_df.sort_values(
        ["algorithm", "seed"]
    ).reset_index(drop=True)

    comparison_df.to_csv(
        TEST_EVAL_DIR / "six_model_test_results.csv",
        index=False
    )

    # 8. Display final comparison

    print("\n" + "=" * 65)
    print("FINAL SIX-MODEL HELD-OUT TEST RESULTS")
    print("=" * 65)

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nComparison saved to:")
    print(TEST_EVAL_DIR / "six_model_test_results.csv")

    print("\n" + "=" * 65)
    print("STEP 43D PASSED")
    print("All six model evaluations available.")
    print("Same frozen test partition used for all models.")
    print("Previously completed inference reused.")
    print("Original validation-based model selection preserved.")
    print("No retraining performed.")
    print("=" * 65)
