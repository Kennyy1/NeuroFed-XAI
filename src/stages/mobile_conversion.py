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
    # Original notebook cell 104

    # STEP 45A: Corrected TFLite conversion and verification

    import tensorflow as tf
    import numpy as np
    import pandas as pd
    import hashlib
    import json
    import time

    from pathlib import Path
    from scipy.special import softmax
    from tensorflow.python.framework.convert_to_constants import (
        convert_variables_to_constants_v2
    )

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

    MOBILE_DIR = TEST_EVAL_DIR / "mobile_deployment"

    MOBILE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_PATH = (
        FINAL_DIR / "fedavg_seed123/best_model.keras"
    )

    TEMP_DIR = (
        TEST_EVAL_DIR /
        "calibration_analysis/temperature_scaling"
    )

    POLICY_DIR = (
        TEST_EVAL_DIR /
        "calibration_analysis/uncertainty_policy"
    )

    print("=" * 70)
    print("CORRECTED MOBILE MODEL CONVERSION")
    print("=" * 70)

    # ============================================================
    # 2. VERIFY AND LOAD ORIGINAL MODEL
    # ============================================================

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

    print("Original checkpoint: VERIFIED")
    print("TensorFlow:", tf.__version__)
    print("Keras:", tf.keras.__version__)
    print("Parameters:", model.count_params())

    weight_bytes = sum(
        weight.numpy().nbytes
        for weight in model.weights
    )

    print(
        "Original parameter storage:",
        round(weight_bytes / 1024**2, 4),
        "MiB"
    )

    # ============================================================
    # 3. PREPARE REPRESENTATIVE VERIFICATION INPUTS
    # ============================================================

    test_df = pd.read_csv(
        TEST_EVAL_DIR /
        "fedavg_seed123/test_predictions.csv"
    )

    assert len(test_df) == 1080

    with np.load(
        TEMP_DIR / "test_calibrated_outputs.npz"
    ) as data:

        saved_logits = data["logits"].astype(
            np.float64
        )

        saved_predictions = data["y_pred"].astype(int)

        saved_probabilities = data["probabilities"]

    def load_mri(path):

        image = tf.io.read_file(str(path))
        image = tf.io.decode_png(image, channels=3)

        image = tf.image.resize(
            image,
            (224, 224),
            method="bilinear"
        )

        image = tf.cast(image, tf.float32)

        return image.numpy()[None, ...]

    # Four deterministically selected images per class.

    verification_indices = []

    for class_index in range(4):

        indices = test_df.index[
            test_df["true_class_index"] == class_index
        ].to_numpy()

        positions = np.linspace(
            0,
            len(indices) - 1,
            4,
            dtype=int
        )

        verification_indices.extend(
            indices[positions].tolist()
        )

    verification_images = [
        load_mri(
            PROJECT_ROOT /
            test_df.iloc[i]["image_path"]
        )
        for i in verification_indices
    ]

    keras_logits = np.concatenate([
        model(
            image,
            training=False
        ).numpy()
        for image in verification_images
    ], axis=0)

    assert np.isfinite(keras_logits).all()

    np.testing.assert_allclose(
        keras_logits,
        saved_logits[verification_indices],
        atol=1e-3,
        rtol=1e-4
    )

    print("\nOriginal Keras inference: VERIFIED")
    print("Verification images:", len(verification_images))

    # ============================================================
    # 4. FREEZE ALL TRAINED MODEL VARIABLES
    # ============================================================

    @tf.function(
        input_signature=[
            tf.TensorSpec(
                [1, 224, 224, 3],
                tf.float32,
                name="mri_image"
            )
        ]
    )
    def inference_function(images):

        return model(images, training=False)

    concrete_function = (
        inference_function.get_concrete_function()
    )

    frozen_function = (
        convert_variables_to_constants_v2(
            concrete_function,
            lower_control_flow=False
        )
    )

    graph_def = frozen_function.graph.as_graph_def()

    constant_nodes = [
        node
        for node in graph_def.node
        if node.op == "Const"
    ]

    resource_nodes = [
        node.name
        for node in graph_def.node
        if node.op in [
            "VarHandleOp",
            "ReadVariableOp",
            "AssignVariableOp"
        ]
    ]

    print("\nFROZEN GRAPH AUDIT")

    print("Graph nodes:", len(graph_def.node))
    print("Constant nodes:", len(constant_nodes))
    print("Resource variable nodes:", len(resource_nodes))

    assert not resource_nodes, (
        "Unfrozen resource variables remain."
    )

    print(
        "Frozen graph size:",
        round(
            graph_def.ByteSize() / 1024**2,
            4
        ),
        "MiB"
    )

    # Verify frozen graph before conversion.

    frozen_logits = []

    for image in verification_images:

        output = frozen_function(
            tf.convert_to_tensor(image)
        )

        if isinstance(output, (list, tuple)):
            output = output[0]

        frozen_logits.append(
            output.numpy()
        )

    frozen_logits = np.concatenate(
        frozen_logits,
        axis=0
    )

    assert np.isfinite(frozen_logits).all()

    np.testing.assert_allclose(
        frozen_logits,
        keras_logits,
        atol=1e-3,
        rtol=1e-4
    )

    print("Frozen graph prediction equivalence: VERIFIED")

    # ============================================================
    # 5. CONVERT BOTH MOBILE FORMATS
    # ============================================================

    conversion_settings = [
        ("tflite_float32", False),
        ("tflite_float16", True)
    ]

    conversion_records = []
    verification_records = []
    interpreters = {}

    for model_name, use_float16 in conversion_settings:

        print("\n" + "=" * 70)
        print("CONVERTING:", model_name)
        print("=" * 70)

        converter = (
            tf.lite.TFLiteConverter
            .from_concrete_functions(
                [frozen_function]
            )
        )

        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]

        if use_float16:

            converter.optimizations = [
                tf.lite.Optimize.DEFAULT
            ]

            converter.target_spec.supported_types = [
                tf.float16
            ]

        converted_model = converter.convert()

        # Save temporary candidate before replacing old file.

        candidate_path = (
            MOBILE_DIR /
            f"{model_name}_candidate.tflite"
        )

        candidate_path.write_bytes(
            converted_model
        )

        size_bytes = candidate_path.stat().st_size

        print(
            "Converted model size:",
            round(size_bytes / 1024**2, 4),
            "MiB"
        )

        interpreter = tf.lite.Interpreter(
            model_path=str(candidate_path),
            num_threads=1
        )

        interpreter.allocate_tensors()

        input_details = (
            interpreter.get_input_details()[0]
        )

        output_details = (
            interpreter.get_output_details()[0]
        )

        assert list(input_details["shape"]) == [
            1, 224, 224, 3
        ]

        assert list(output_details["shape"]) == [
            1, 4
        ]

        assert input_details["dtype"] == np.float32
        assert output_details["dtype"] == np.float32

        candidate_logits = []

        for index, image in enumerate(
            verification_images
        ):

            interpreter.set_tensor(
                input_details["index"],
                image
            )

            interpreter.invoke()

            logits = interpreter.get_tensor(
                output_details["index"]
            )

            assert np.isfinite(logits).all(), (
                f"{model_name}: nonfinite output "
                f"at verification image {index}"
            )

            candidate_logits.append(
                logits[0].copy()
            )

        candidate_logits = np.asarray(
            candidate_logits,
            dtype=np.float64
        )

        candidate_predictions = np.argmax(
            candidate_logits,
            axis=1
        )

        reference_predictions = np.argmax(
            keras_logits,
            axis=1
        )

        candidate_probabilities = softmax(
            candidate_logits / TEMPERATURE,
            axis=1
        )

        reference_probabilities = softmax(
            keras_logits.astype(np.float64) /
            TEMPERATURE,
            axis=1
        )

        prediction_agreement = float(
            (
                candidate_predictions ==
                reference_predictions
            ).mean()
        )

        policy_agreement = float(
            (
                (
                    candidate_probabilities.max(axis=1)
                    >= CONFIDENCE_THRESHOLD
                ) ==
                (
                    reference_probabilities.max(axis=1)
                    >= CONFIDENCE_THRESHOLD
                )
            ).mean()
        )

        max_logit_difference = float(
            np.max(
                np.abs(
                    candidate_logits - keras_logits
                )
            )
        )

        max_probability_difference = float(
            np.max(
                np.abs(
                    candidate_probabilities -
                    reference_probabilities
                )
            )
        )

        print("Finite outputs: VERIFIED")
        print("Prediction agreement:", prediction_agreement)
        print("Policy agreement:", policy_agreement)

        print(
            "Maximum logit difference:",
            max_logit_difference
        )

        print(
            "Maximum probability difference:",
            max_probability_difference
        )

        # Float32 must closely reproduce original logits.
        # Float16 can introduce numerical approximation.

        if not use_float16:

            np.testing.assert_allclose(
                candidate_logits,
                keras_logits,
                atol=1e-3,
                rtol=1e-4
            )

            assert prediction_agreement == 1.0

        # Only replace old converted model after
        # passing the applicable verification checks.

        output_path = (
            MOBILE_DIR / f"{model_name}.tflite"
        )

        candidate_path.replace(output_path)

        conversion_records.append({
            "model_format": model_name,
            "file_name": output_path.name,
            "size_bytes": size_bytes,
            "size_mib": size_bytes / 1024**2,
            "sha256": hashlib.sha256(
                output_path.read_bytes()
            ).hexdigest(),
            "conversion_method": (
                "explicit_frozen_constant_graph"
            )
        })

        verification_records.append({
            "model_format": model_name,
            "verification_samples": len(
                verification_images
            ),
            "finite_outputs": True,
            "prediction_agreement": prediction_agreement,
            "policy_agreement": policy_agreement,
            "maximum_absolute_logit_difference": (
                max_logit_difference
            ),
            "maximum_absolute_probability_difference": (
                max_probability_difference
            ),
            "size_mib": size_bytes / 1024**2
        })

        interpreters[model_name] = {
            "interpreter": interpreter,
            "input_index": input_details["index"],
            "output_index": output_details["index"]
        }

    # ============================================================
    # 6. SAVE VERIFIED CONVERSION RESULTS
    # ============================================================

    conversion_df = pd.DataFrame(
        conversion_records
    )

    verification_df = pd.DataFrame(
        verification_records
    )

    conversion_df.to_csv(
        MOBILE_DIR / "model_conversion_manifest.csv",
        index=False
    )

    verification_df.to_csv(
        MOBILE_DIR / "conversion_verification.csv",
        index=False
    )

    configuration = {
        "checkpoint_sha256": checkpoint_hash,
        "original_model_parameters": model.count_params(),
        "original_parameter_bytes": weight_bytes,
        "conversion_method": (
            "explicit_frozen_constant_graph"
        ),
        "verification_samples": len(
            verification_images
        ),
        "verification_sample_ids": (
            test_df.iloc[verification_indices]
            ["sample_id"].tolist()
        ),
        "frozen_resource_variables_remaining": (
            len(resource_nodes)
        ),
        "temperature": TEMPERATURE,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "full_test_equivalence_completed": False,
        "original_model_weights_modified": False,
        "retraining_performed": False
    }

    with open(
        MOBILE_DIR / "corrected_conversion_audit.json",
        "w"
    ) as f:

        json.dump(configuration, f, indent=2)

    # ============================================================
    # 7. FINAL VERIFICATION REPORT
    # ============================================================

    print("\n" + "=" * 70)
    print("CORRECTED CONVERSION RESULTS")
    print("=" * 70)

    print(
        verification_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}"
        )
    )

    print("\nSaved model files:")

    for record in conversion_records:

        print(
            record["file_name"],
            "|",
            round(record["size_mib"], 4),
            "MiB"
        )

    print(
        "\nElapsed time:",
        round(time.perf_counter() - START_TIME, 2),
        "seconds"
    )

    print("Results directory:", MOBILE_DIR)

    print("\n" + "=" * 70)
    print("STEP 45A PASSED")
    print("Original checkpoint verified.")
    print("Model variables explicitly frozen.")
    print("Frozen graph equivalence verified.")
    print("Both mobile models produce finite outputs.")
    print("Preliminary deployment verification completed.")
    print("No retraining performed.")
    print("=" * 70)
