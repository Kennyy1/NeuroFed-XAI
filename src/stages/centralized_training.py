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
    # Original notebook cell 121

    # STEP 51A: Formal centralized baseline experiments
    # Three paired seeds with persistent epoch-level recovery

    import os
    import gc
    import json
    import time
    import math
    import hashlib
    import shutil
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import keras

    from pathlib import Path
    from sklearn.metrics import f1_score

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    DRIVE_ROOT = args.research_root

    PROJECT_ROOT = args.project_root

    FINAL_DIR = (
        DRIVE_ROOT / "federated_final/final_experiments"
    )

    CENTRAL_DIR = FINAL_DIR / "centralized_baseline"

    DATA_DIR = (
        PROJECT_ROOT /
        "experiments/leakage_aware_v2/phase5/v001/data"
    )

    REFERENCE_MODEL_PATH = (
        FINAL_DIR / "fedavg_seed123/best_model.keras"
    )

    SEEDS = [42, 123, 2026]

    MAX_EPOCHS = 30
    HEAD_EPOCHS = 5
    PATIENCE = 7
    BATCH_SIZE = 32

    HEAD_LR = 1e-3
    FINE_LR = 1e-4

    CLASS_NAMES = [
        "glioma",
        "meningioma",
        "pituitary",
        "notumor"
    ]

    CENTRAL_DIR.mkdir(parents=True, exist_ok=True)

    OVERALL_START = time.perf_counter()

    print("=" * 75)
    print("FORMAL CENTRALIZED BASELINE EXPERIMENTS")
    print("=" * 75)

    print("TensorFlow:", tf.__version__)
    print("Keras:", keras.__version__)
    print("GPU available:",
          bool(tf.config.list_physical_devices("GPU")))

    # ============================================================
    # 2. UTILITY FUNCTIONS
    # ============================================================

    def sha256_file(path):

        digest = hashlib.sha256()

        with open(path, "rb") as f:

            for block in iter(
                lambda: f.read(1024 * 1024), b""
            ):
                digest.update(block)

        return digest.hexdigest()


    def atomic_json(path, content):

        path = Path(path)

        temporary = path.with_suffix(".tmp.json")

        with temporary.open("w", encoding="utf-8") as f:

            json.dump(
                content,
                f,
                indent=2,
                allow_nan=False
            )

        os.replace(temporary, path)


    def atomic_csv(path, dataframe):

        path = Path(path)

        temporary = path.with_suffix(".tmp.csv")

        dataframe.to_csv(
            temporary,
            index=False
        )

        os.replace(temporary, path)


    def atomic_model_save(model, path):

        path = Path(path)

        temporary = path.with_name(
            path.stem + "_temporary.keras"
        )

        model.save(temporary)

        os.replace(temporary, path)


    # ============================================================
    # 3. VERIFY EXPERIMENTAL PROTOCOL
    # ============================================================

    protocol_path = (
        CENTRAL_DIR /
        "centralized_experimental_protocol.json"
    )

    with protocol_path.open() as f:

        protocol = json.load(f)

    assert protocol["seeds"] == SEEDS
    assert protocol["maximum_epochs"] == MAX_EPOCHS
    assert protocol["head_only_epochs"] == HEAD_EPOCHS
    assert protocol["batch_size"] == BATCH_SIZE
    assert protocol["early_stopping_patience"] == PATIENCE

    assert protocol["trained_federated_weights_used"] is False

    for partition in ["train", "validation", "test"]:

        path = DATA_DIR / f"{partition}.csv"

        assert path.is_file()

        assert sha256_file(path) == (
            protocol["manifest_sha256"][partition]
        )

        print(partition, "manifest | VERIFIED")

    # Load only training and validation data.

    train_df = pd.read_csv(DATA_DIR / "train.csv")

    val_df = pd.read_csv(DATA_DIR / "validation.csv")

    assert len(train_df) == 5040
    assert len(val_df) == 1080

    assert train_df["class_index"].between(0, 3).all()
    assert val_df["class_index"].between(0, 3).all()

    initialization_df = pd.read_csv(
        CENTRAL_DIR / "initialization_verification.csv"
    )

    reference_checkpoint_hash = sha256_file(
        REFERENCE_MODEL_PATH
    )

    # ============================================================
    # 4. ORIGINAL IMAGE PREPROCESSING
    # ============================================================

    def load_image(path, label):

        image = tf.io.read_file(path)

        image = tf.io.decode_png(
            image,
            channels=3
        )

        image = tf.image.resize(
            image,
            (224, 224)
        )

        image = tf.cast(image, tf.float32)

        return image, tf.cast(label, tf.int32)


    def make_dataset(df, training=False, seed=42):

        paths = [
            str(PROJECT_ROOT / p)
            for p in df["image_path"]
        ]

        labels = df["class_index"].astype(
            "int32"
        ).to_numpy()

        ds = tf.data.Dataset.from_tensor_slices(
            (paths, labels)
        )

        if training:

            ds = ds.shuffle(
                buffer_size=len(df),
                seed=seed,
                reshuffle_each_iteration=False
            )

        ds = ds.map(
            load_image,
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True
        )

        ds = ds.batch(BATCH_SIZE)

        return ds.prefetch(tf.data.AUTOTUNE)


    # ============================================================
    # 5. INITIALIZE MODEL USING ORIGINAL PAIRED WEIGHTS
    # ============================================================

    def initialize_model(seed):

        keras.utils.set_random_seed(seed)

        reference = keras.models.load_model(
            REFERENCE_MODEL_PATH,
            compile=False
        )

        model = keras.models.clone_model(reference)

        del reference

        weights_path = (
            FINAL_DIR /
            f"initial_weights_seed{seed}.npz"
        )

        expected_hash = initialization_df.loc[
            initialization_df["seed"] == seed,
            "sha256"
        ].iloc[0]

        assert sha256_file(weights_path) == expected_hash

        with np.load(
            weights_path,
            allow_pickle=False
        ) as archive:

            weights = [
                archive[f"arr_{i}"]
                for i in range(210)
            ]

        model.set_weights(weights)

        assert model.count_params() == 1013492

        assert all(
            np.array_equal(a, b)
            for a, b in zip(
                weights,
                model.get_weights()
            )
        )

        print(
            f"Seed {seed}: original initialization restored."
        )

        return model


    # ============================================================
    # 6. CONFIGURE TRAINING STAGES
    # ============================================================

    def configure_stage(model, stage):

        backbone = model.get_layer(
            "MobileNetV3Small"
        )

        if stage == "head_only":

            backbone.trainable = False

            lr = HEAD_LR

            expected_params = 74372

        elif stage == "fine_tuning":

            backbone.trainable = True

            for layer in backbone.layers:

                if isinstance(
                    layer,
                    keras.layers.BatchNormalization
                ):

                    layer.trainable = False

            lr = FINE_LR

            expected_params = 989268

        else:

            raise ValueError(stage)

        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=lr
            ),
            loss=keras.losses.SparseCategoricalCrossentropy(
                from_logits=True
            ),
            metrics=[
                keras.metrics.SparseCategoricalAccuracy(
                    name="accuracy"
                )
            ],
            jit_compile=False
        )

        trainable_params = int(sum(
            np.prod(w.shape)
            for w in model.trainable_weights
        ))

        assert trainable_params == expected_params

        print(
            "Stage:", stage,
            "| Learning rate:", lr,
            "| Trainable parameters:", trainable_params
        )


    # ============================================================
    # 7. VALIDATION EVALUATION
    # ============================================================

    def evaluate_validation(model, dataset):

        all_logits = []
        all_labels = []

        for images, labels in dataset:

            logits = model(
                images,
                training=False
            ).numpy()

            all_logits.append(logits)

            all_labels.append(labels.numpy())

        logits = np.concatenate(all_logits, axis=0)

        y_true = np.concatenate(all_labels, axis=0)

        assert len(y_true) == 1080

        assert np.isfinite(logits).all()

        y_pred = np.argmax(logits, axis=1)

        losses = (
            tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=y_true,
                logits=logits
            ).numpy()
        )

        return {
            "val_loss": float(np.mean(losses)),
            "val_accuracy": float(
                np.mean(y_true == y_pred)
            ),
            "val_macro_f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=[0, 1, 2, 3],
                    average="macro",
                    zero_division=0
                )
            )
        }


    # ============================================================
    # 8. PERSISTENT EPOCH CHECKPOINT MANAGEMENT
    # ============================================================

    # Each completed epoch is committed using a state file
    # referencing an immutable epoch checkpoint.
    #
    # If interrupted before state is committed, that epoch
    # is repeated from the last committed checkpoint.

    def verify_checkpoint(path, expected_hash):

        assert path.is_file(), (
            f"Missing checkpoint: {path}"
        )

        assert sha256_file(path) == expected_hash, (
            f"Checkpoint hash mismatch: {path}"
        )


    def remove_unreferenced_checkpoints(run_dir, state):

        keep = {
            state.get("latest_checkpoint"),
            state.get("best_checkpoint")
        }

        for path in run_dir.glob("epoch_*.keras"):

            if path.name not in keep:

                path.unlink()


    # ============================================================
    # 9. SINGLE-SEED TRAINING FUNCTION
    # ============================================================

    def train_centralized_seed(seed):

        run_dir = CENTRAL_DIR / f"centralized_seed{seed}"

        run_dir.mkdir(parents=True, exist_ok=True)

        state_path = run_dir / "training_state.json"

        history_path = run_dir / "history.csv"

        summary_path = run_dir / "summary.json"

        print("\n" + "=" * 75)
        print("CENTRALIZED EXPERIMENT — SEED", seed)
        print("=" * 75)

        keras.backend.clear_session()

        gc.collect()

        keras.utils.set_random_seed(seed)

        # --------------------------------------------------------
        # Restore committed state or initialize a new experiment
        # --------------------------------------------------------

        if state_path.exists():

            with state_path.open() as f:

                state = json.load(f)

            assert state["seed"] == seed

            assert state["protocol_sha256"] == (
                sha256_file(protocol_path)
            )

            verify_checkpoint(
                run_dir / state["latest_checkpoint"],
                state["latest_checkpoint_sha256"]
            )

            verify_checkpoint(
                run_dir / state["best_checkpoint"],
                state["best_checkpoint_sha256"]
            )

            if state["status"] == "completed":

                # Rebuild derived files if necessary.

                atomic_csv(
                    history_path,
                    pd.DataFrame(state["history"])
                )

                best_path = run_dir / "best_model.keras"

                if (
                    not best_path.exists()
                    or sha256_file(best_path) !=
                    state["best_checkpoint_sha256"]
                ):

                    shutil.copy2(
                        run_dir / state["best_checkpoint"],
                        best_path
                    )

                assert sha256_file(best_path) == (
                    state["best_checkpoint_sha256"]
                )

                atomic_json(
                    summary_path,
                    state["summary"]
                )

                print("Experiment already completed. SKIPPED.")

                return state["summary"]

            model = keras.models.load_model(
                run_dir / state["latest_checkpoint"],
                compile=True
            )

            assert model.optimizer is not None

            assert int(
                model.optimizer.iterations.numpy()
            ) == state["optimizer_iterations"]

            history = state["history"]

            start_epoch = state["completed_epochs"] + 1

            current_stage = state["stage"]

            print(
                "Resuming from completed epoch:",
                state["completed_epochs"]
            )

            print(
                "Optimizer iterations restored:",
                state["optimizer_iterations"]
            )

        else:

            model = initialize_model(seed)

            configure_stage(model, "head_only")

            history = []

            start_epoch = 1

            current_stage = "head_only"

            state = {
                "algorithm": "centralized",
                "seed": seed,
                "status": "running",
                "completed_epochs": 0,
                "stage": current_stage,
                "best_epoch": None,
                "best_val_loss": None,
                "best_val_accuracy": None,
                "best_val_macro_f1": None,
                "patience_counter": 0,
                "best_checkpoint": None,
                "best_checkpoint_sha256": None,
                "history": [],
                "protocol_sha256":
                    sha256_file(protocol_path),
                "test_set_used": False
            }

        val_ds = make_dataset(
            val_df,
            training=False
        )

        # --------------------------------------------------------
        # Formal training loop
        # --------------------------------------------------------

        for epoch in range(
            start_epoch,
            MAX_EPOCHS + 1
        ):

            epoch_start = time.perf_counter()

            required_stage = (
                "head_only"
                if epoch <= HEAD_EPOCHS
                else "fine_tuning"
            )

            if required_stage != current_stage:

                configure_stage(
                    model,
                    required_stage
                )

                current_stage = required_stage

            # Deterministic epoch-specific shuffle.
            # This allows the same epoch to be reconstructed
            # after an interruption.

            epoch_seed = seed * 1000 + epoch

            keras.utils.set_random_seed(epoch_seed)

            train_ds = make_dataset(
                train_df,
                training=True,
                seed=epoch_seed
            )

            fit_history = model.fit(
                train_ds,
                epochs=1,
                verbose=0
            ).history

            train_loss = float(
                fit_history["loss"][0]
            )

            train_accuracy = float(
                fit_history["accuracy"][0]
            )

            assert np.isfinite(train_loss)

            validation = evaluate_validation(
                model,
                val_ds
            )

            assert np.isfinite(
                validation["val_loss"]
            )

            improved = (
                state["best_val_loss"] is None
                or validation["val_loss"] <
                state["best_val_loss"]
            )

            # Save complete model including Adam state.

            epoch_checkpoint = (
                run_dir / f"epoch_{epoch:03d}.keras"
            )

            atomic_model_save(
                model,
                epoch_checkpoint
            )

            epoch_hash = sha256_file(
                epoch_checkpoint
            )

            if improved:

                state["best_epoch"] = epoch

                state["best_val_loss"] = (
                    validation["val_loss"]
                )

                state["best_val_accuracy"] = (
                    validation["val_accuracy"]
                )

                state["best_val_macro_f1"] = (
                    validation["val_macro_f1"]
                )

                state["best_checkpoint"] = (
                    epoch_checkpoint.name
                )

                state["best_checkpoint_sha256"] = (
                    epoch_hash
                )

                state["patience_counter"] = 0

            elif epoch > HEAD_EPOCHS:

                state["patience_counter"] += 1

            elapsed = time.perf_counter() - epoch_start

            record = {
                "epoch": epoch,
                "stage": current_stage,
                "algorithm": "centralized",
                "seed": seed,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": validation["val_loss"],
                "val_accuracy":
                    validation["val_accuracy"],
                "val_macro_f1":
                    validation["val_macro_f1"],
                "learning_rate": (
                    HEAD_LR
                    if current_stage == "head_only"
                    else FINE_LR
                ),
                "improved": bool(improved),
                "patience_counter":
                    state["patience_counter"],
                "elapsed_seconds": elapsed
            }

            history.append(record)

            state.update({
                "completed_epochs": epoch,
                "stage": current_stage,
                "latest_checkpoint":
                    epoch_checkpoint.name,
                "latest_checkpoint_sha256":
                    epoch_hash,
                "optimizer_iterations": int(
                    model.optimizer.iterations.numpy()
                ),
                "history": history
            })

            early_stop = (
                epoch > HEAD_EPOCHS
                and state["patience_counter"] >= PATIENCE
            )

            finished = (
                early_stop or epoch == MAX_EPOCHS
            )

            if finished:

                state["status"] = "completed"

                state["summary"] = {
                    "algorithm": "centralized",
                    "seed": seed,
                    "best_epoch": state["best_epoch"],
                    "epochs_completed": epoch,
                    "best_val_loss":
                        state["best_val_loss"],
                    "best_val_accuracy":
                        state["best_val_accuracy"],
                    "best_val_macro_f1":
                        state["best_val_macro_f1"],
                    "early_stopping_triggered":
                        bool(early_stop),
                    "checkpoint_selection_metric":
                        "minimum_validation_loss",
                    "training_elapsed_seconds": float(
                        sum(
                            h["elapsed_seconds"]
                            for h in history
                        )
                    ),
                    "initialization":
                        "original paired seed weights",
                    "initial_weights_sha256":
                        sha256_file(
                            FINAL_DIR /
                            f"initial_weights_seed{seed}.npz"
                        ),
                    "checkpoint_sha256":
                        state["best_checkpoint_sha256"],
                    "training_samples": 5040,
                    "validation_samples": 1080,
                    "test_set_used": False,
                    "trained_federated_weights_used":
                        False
                }

            # Commit state before deleting older checkpoints.

            atomic_json(
                state_path,
                state
            )

            atomic_csv(
                history_path,
                pd.DataFrame(history)
            )

            remove_unreferenced_checkpoints(
                run_dir,
                state
            )

            print(
                f"Seed {seed} | "
                f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
                f"{current_stage} | "
                f"Train loss {train_loss:.5f} | "
                f"Val loss {validation['val_loss']:.5f} | "
                f"Val acc {validation['val_accuracy']:.5f} | "
                f"Val F1 {validation['val_macro_f1']:.5f} | "
                f"{elapsed:.1f}s"
                + (" | BEST" if improved else ""),
                flush=True
            )

            del train_ds

            if finished:

                if early_stop:

                    print(
                        "Early stopping triggered at epoch",
                        epoch
                    )

                break

        # --------------------------------------------------------
        # Finalize best model and experiment records
        # --------------------------------------------------------

        assert state["status"] == "completed"

        best_path = run_dir / "best_model.keras"

        shutil.copy2(
            run_dir / state["best_checkpoint"],
            best_path
        )

        assert sha256_file(best_path) == (
            state["best_checkpoint_sha256"]
        )

        atomic_json(
            run_dir / "best_checkpoint.json",
            {
                "algorithm": "centralized",
                "seed": seed,
                "best_epoch": state["best_epoch"],
                "val_loss": state["best_val_loss"],
                "val_accuracy":
                    state["best_val_accuracy"],
                "val_macro_f1":
                    state["best_val_macro_f1"],
                "checkpoint_sha256":
                    state["best_checkpoint_sha256"],
                "checkpoint_selection":
                    "minimum_validation_loss"
            }
        )

        atomic_json(
            summary_path,
            state["summary"]
        )

        print("\nSEED", seed, "COMPLETED")

        print("Best epoch:", state["best_epoch"])

        print(
            "Best validation loss:",
            round(state["best_val_loss"], 6)
        )

        print(
            "Best validation accuracy:",
            round(state["best_val_accuracy"], 6)
        )

        print(
            "Best validation macro-F1:",
            round(state["best_val_macro_f1"], 6)
        )

        del model, val_ds

        keras.backend.clear_session()

        gc.collect()

        return state["summary"]


    # ============================================================
    # 10. EXECUTE ALL THREE CENTRALIZED EXPERIMENTS
    # ============================================================

    all_results = []

    for seed in SEEDS:

        result = train_centralized_seed(seed)

        all_results.append(result)

        atomic_csv(
            CENTRAL_DIR /
            "centralized_validation_results.csv",
            pd.DataFrame(all_results)
        )

        print(
            "\nCompleted centralized experiments:",
            len(all_results),
            "/",
            len(SEEDS)
        )


    # ============================================================
    # 11. VERIFY FINAL RESULTS
    # ============================================================

    results_df = pd.DataFrame(all_results)

    assert len(results_df) == 3

    assert set(results_df["seed"]) == set(SEEDS)

    assert not results_df["test_set_used"].any()

    assert not results_df[
        "trained_federated_weights_used"
    ].any()

    assert sha256_file(REFERENCE_MODEL_PATH) == (
        reference_checkpoint_hash
    )

    for result in all_results:

        seed = result["seed"]

        run_dir = (
            CENTRAL_DIR / f"centralized_seed{seed}"
        )

        verify_checkpoint(
            run_dir / "best_model.keras",
            result["checkpoint_sha256"]
        )

        print(
            f"Seed {seed} final checkpoint | VERIFIED"
        )

    # ============================================================
    # 12. VALIDATION SUMMARY
    # ============================================================

    metrics = [
        "best_val_loss",
        "best_val_accuracy",
        "best_val_macro_f1"
    ]

    summary_records = []

    for metric in metrics:

        summary_records.append({
            "algorithm": "centralized",
            "metric": metric,
            "number_of_seeds": 3,
            "mean": float(
                results_df[metric].mean()
            ),
            "std": float(
                results_df[metric].std(ddof=1)
            ),
            "minimum": float(
                results_df[metric].min()
            ),
            "maximum": float(
                results_df[metric].max()
            )
        })

    summary_df = pd.DataFrame(summary_records)

    atomic_csv(
        CENTRAL_DIR /
        "centralized_validation_summary.csv",
        summary_df
    )

    completion_record = {
        "centralized_training_completed": True,
        "completed_seeds": SEEDS,
        "number_of_completed_experiments": 3,
        "test_inference_performed": False,
        "trained_federated_weights_used": False,
        "reference_checkpoint_unchanged": True,
        "checkpoint_selection":
            "minimum_validation_loss",
        "execution_device": (
            "GPU"
            if tf.config.list_physical_devices("GPU")
            else "CPU"
        ),
        "total_recorded_training_seconds": float(
            results_df["training_elapsed_seconds"].sum()
        ),
        "current_cell_elapsed_seconds": float(
            time.perf_counter() - OVERALL_START
        )
    }

    atomic_json(
        CENTRAL_DIR /
        "centralized_training_completion.json",
        completion_record
    )

    # ============================================================
    # 13. FINAL REPORT
    # ============================================================

    print("\n" + "=" * 75)
    print("CENTRALIZED VALIDATION RESULTS")
    print("=" * 75)

    print(
        results_df[
            [
                "seed",
                "best_epoch",
                "epochs_completed",
                "best_val_loss",
                "best_val_accuracy",
                "best_val_macro_f1"
            ]
        ].round(6).to_string(index=False)
    )

    print("\nCENTRALIZED MEAN AND STANDARD DEVIATION")

    print(
        summary_df.round(6).to_string(index=False)
    )

    print(
        "\nRecorded training duration:",
        round(
            results_df[
                "training_elapsed_seconds"
            ].sum() / 60,
            2
        ),
        "minutes"
    )

    print("\nResults directory:", CENTRAL_DIR)

    print("\n" + "=" * 75)
    print("STEP 51A PASSED")
    print("All three centralized experiments completed.")
    print("Best checkpoints verified.")
    print("Original federated checkpoint unchanged.")
    print("Frozen test set not used.")
    print("Manuscript preparation not commenced.")
    print("=" * 75)
