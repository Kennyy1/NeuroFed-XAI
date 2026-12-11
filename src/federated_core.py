
# STEP 39D (CORRECTED): Restore all federated training functions
# Does not start training or overwrite completed experiments.

from pathlib import Path
from sklearn.metrics import f1_score
import tensorflow as tf
import keras
import numpy as np
import pandas as pd
import json
import os
import gc
import time

IMAGE_SIZE = (224, 224)
AUTOTUNE = tf.data.AUTOTUNE

def resolve_image_path(path):
    return str(PROJECT_ROOT / str(path))

def load_image(path, label):
    image = tf.io.decode_png(tf.io.read_file(path), channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    return tf.cast(image, tf.float32), tf.cast(label, tf.int32)

def make_dataset(df, batch_size=32, shuffle=False, seed=42):
    paths = [resolve_image_path(p) for p in df["image_path"]]
    labels = df["class_index"].astype("int32").tolist()

    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(missing[0])

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(
            len(paths), seed=seed, reshuffle_each_iteration=True
        )
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)

def build_model():
    backbone = keras.applications.MobileNetV3Small(
        input_shape=(224, 224, 3),
        alpha=1.0,
        include_top=False,
        weights="imagenet",
        include_preprocessing=True
    )
    backbone.trainable = False
    inputs = keras.Input(shape=(224, 224, 3))
    x = backbone(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    outputs = keras.layers.Dense(4, name="logits")(x)
    return keras.Model(
        inputs, outputs, name="BrainTumour_MobileNetV3Small"
    )

def set_training_stage(model, stage):
    backbone = model.layers[1]
    if stage == "head":
        backbone.trainable = False
    elif stage == "fine_tune":
        backbone.trainable = True
        for layer in backbone.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False
    else:
        raise ValueError(stage)

    count = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    print(f"Stage: {stage} | Trainable parameters: {count}")
    return count

def train_local_model(global_model, dataset, learning_rate, mu):
    local_model = keras.models.clone_model(global_model)
    local_model.set_weights(global_model.get_weights())

    stage = "fine_tune" if global_model.layers[1].trainable else "head"
    set_training_stage(local_model, stage)

    anchors = [tf.identity(w) for w in local_model.trainable_weights]
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    total_loss = 0.0
    total_samples = 0

    for images, labels in dataset:
        with tf.GradientTape() as tape:
            logits = local_model(images, training=True)
            loss = loss_fn(labels, logits)
            if mu > 0:
                penalty = tf.add_n([
                    tf.reduce_sum(tf.square(w - a))
                    for w, a in zip(local_model.trainable_weights, anchors)
                ])
                loss = loss + (mu / 2.0) * penalty

        gradients = tape.gradient(loss, local_model.trainable_weights)
        optimizer.apply_gradients(
            zip(gradients, local_model.trainable_weights)
        )

        n = int(tf.shape(labels)[0])
        total_loss += float(loss.numpy()) * n
        total_samples += n

    weights = local_model.get_weights()
    average_loss = total_loss / total_samples
    del local_model, optimizer
    gc.collect()
    return weights, average_loss

def aggregate_client_weights(client_results):
    total = sum(n for _, n, _ in client_results)
    aggregated = []

    for i in range(len(client_results[0][0])):
        reference = client_results[0][0][i]
        weighted = sum(
            weights[i].astype(np.float64) * (n / total)
            for weights, n, _ in client_results
        )
        aggregated.append(weighted.astype(reference.dtype))

    return aggregated

def run_federated_round(global_model, mu, learning_rate, seed):
    results = []
    total_loss = 0.0
    total_samples = 0

    for client_id in range(1, 6):
        df = clients[client_id]
        dataset = make_dataset(
            df, batch_size=BATCH_SIZE,
            shuffle=True, seed=seed + client_id
        )
        weights, loss = train_local_model(
            global_model, dataset, learning_rate, mu
        )
        n = len(df)
        results.append((weights, n, loss))
        total_loss += loss * n
        total_samples += n
        print(f"Client {client_id}: loss={loss:.4f}", flush=True)

    global_model.set_weights(aggregate_client_weights(results))
    del results
    gc.collect()
    return total_loss / total_samples

def evaluate_global_model(model, dataset):
    loss_fn = keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, reduction="none"
    )
    y_true, y_pred = [], []
    total_loss, total_samples = 0.0, 0

    for images, labels in dataset:
        logits = model(images, training=False)
        losses = loss_fn(labels, logits)
        predictions = tf.argmax(logits, axis=1, output_type=tf.int32)

        y_true.extend(labels.numpy().tolist())
        y_pred.extend(predictions.numpy().tolist())
        total_loss += float(tf.reduce_sum(losses).numpy())
        total_samples += len(labels)

    return {
        "val_loss": total_loss / total_samples,
        "val_accuracy": float(np.mean(
            np.array(y_true) == np.array(y_pred)
        )),
        "val_macro_f1": float(f1_score(
            y_true, y_pred, labels=[0, 1, 2, 3],
            average="macro", zero_division=0
        ))
    }

def save_training_checkpoint(model, experiment_dir, round_number, metrics):
    experiment_dir = Path(experiment_dir)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    model.save(experiment_dir / "best_model.keras")
    metadata = {
        "round": int(round_number),
        **{k: float(v) for k, v in metrics.items()}
    }
    with open(experiment_dir / "best_checkpoint.json", "w") as f:
        json.dump(metadata, f, indent=2)

def save_round_state(
    model, experiment_dir, round_number, history,
    best_loss, best_round, patience_counter
):
    experiment_dir = Path(experiment_dir)
    temp = experiment_dir / "latest_weights.tmp.npz"
    final = experiment_dir / "latest_weights.npz"

    np.savez_compressed(
        temp,
        **{f"arr_{i}": w for i, w in enumerate(model.get_weights())}
    )
    os.replace(temp, final)

    state = {
        "last_completed_round": int(round_number),
        "best_loss": float(best_loss),
        "best_round": int(best_round),
        "patience_counter": int(patience_counter),
        "history": history
    }
    temp_state = experiment_dir / "training_state.tmp.json"
    with open(temp_state, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(temp_state, experiment_dir / "training_state.json")

    pd.DataFrame(history).to_csv(
        experiment_dir / "history.csv", index=False
    )

def load_round_state(model, experiment_dir):
    experiment_dir = Path(experiment_dir)
    state_path = experiment_dir / "training_state.json"
    weights_path = experiment_dir / "latest_weights.npz"

    if not state_path.exists() or not weights_path.exists():
        return None

    with open(state_path) as f:
        state = json.load(f)

    with np.load(weights_path) as saved:
        weights = [
            saved[f"arr_{i}"]
            for i in range(len(model.get_weights()))
        ]
    model.set_weights(weights)
    return state

def run_final_experiment(algorithm, seed):
    algorithm = algorithm.lower()
    assert algorithm in ("fedavg", "fedprox")
    assert seed in FINAL_SEEDS

    mu = 0.0 if algorithm == "fedavg" else SELECTED_MU
    experiment_dir = FINAL_DIR / f"{algorithm}_seed{seed}"
    experiment_dir.mkdir(parents=True, exist_ok=True)

    summary_path = experiment_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        print("Experiment already completed; no retraining.")
        return summary

    init_path = FINAL_DIR / f"initial_weights_seed{seed}.npz"

    if init_path.exists():
        with np.load(init_path) as saved:
            initial_weights = [
                saved[f"arr_{i}"] for i in range(len(saved.files))
            ]
    else:
        tf.keras.utils.set_random_seed(seed)
        initial_model = build_model()
        initial_weights = initial_model.get_weights()
        np.savez_compressed(
            init_path,
            **{f"arr_{i}": w for i, w in enumerate(initial_weights)}
        )
        del initial_model
        gc.collect()

    tf.keras.utils.set_random_seed(seed)
    global_model = build_model()
    global_model.set_weights(initial_weights)

    state = load_round_state(global_model, experiment_dir)
    if state is None:
        start_round = 1
        history = []
        best_loss = float("inf")
        best_round = 0
        patience_counter = 0
        print("Starting new experiment.", flush=True)
    else:
        start_round = state["last_completed_round"] + 1
        history = state["history"]
        best_loss = state["best_loss"]
        best_round = state["best_round"]
        patience_counter = state["patience_counter"]
        print(f"Resuming from round {start_round}.", flush=True)

    print(f"Algorithm: {algorithm} | Seed: {seed} | Mu: {mu}")

    for round_number in range(start_round, MAX_ROUNDS + 1):
        start_time = time.time()
        stage = "head" if round_number <= HEAD_ROUNDS else "fine_tune"
        lr = 0.001 if stage == "head" else 0.0001

        set_training_stage(global_model, stage)
        train_loss = run_federated_round(
            global_model, mu, lr, seed + round_number * 100
        )
        metrics = evaluate_global_model(global_model, val_ds)

        history.append({
            "round": round_number,
            "stage": stage,
            "algorithm": algorithm,
            "seed": seed,
            "mu": mu,
            "train_loss": train_loss,
            **metrics,
            "elapsed_seconds": time.time() - start_time
        })

        if metrics["val_loss"] < best_loss:
            best_loss = metrics["val_loss"]
            best_round = round_number
            patience_counter = 0
            save_training_checkpoint(
                global_model, experiment_dir, round_number, metrics
            )
        elif round_number > HEAD_ROUNDS:
            patience_counter += 1

        save_round_state(
            global_model, experiment_dir, round_number, history,
            best_loss, best_round, patience_counter
        )

        print(
            f"Round {round_number:02d} | "
            f"Val loss: {metrics['val_loss']:.4f} | "
            f"Accuracy: {metrics['val_accuracy']:.4f} | "
            f"Macro-F1: {metrics['val_macro_f1']:.4f} | "
            f"Best round: {best_round}",
            flush=True
        )

        if round_number > HEAD_ROUNDS and patience_counter >= PATIENCE:
            print("Early stopping triggered.", flush=True)
            break

    summary = {
        "algorithm": algorithm,
        "seed": seed,
        "mu": mu,
        "best_round": best_round,
        "best_validation_loss": best_loss,
        "rounds_completed": len(history)
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    del global_model
    gc.collect()
    print("\nEXPERIMENT COMPLETED")
    print(summary)
    return summary

# New explicit setup wrapper; original function bodies above unchanged.
def configure(project_root, output_root):
    global PROJECT_ROOT, FINAL_DIR, FINAL_SEEDS, SELECTED_MU, MAX_ROUNDS, HEAD_ROUNDS, PATIENCE, BATCH_SIZE, clients, val_ds
    PROJECT_ROOT = Path(project_root)
    FINAL_DIR = Path(output_root)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_SEEDS = [42, 123, 2026]
    SELECTED_MU = 0.01
    MAX_ROUNDS, HEAD_ROUNDS, PATIENCE, BATCH_SIZE = 30, 5, 7, 32
    data = PROJECT_ROOT / "experiments/leakage_aware_v2/phase5/v001/data"
    clients = {i: pd.read_csv(data / "clients" / f"client_{i:02d}.csv") for i in range(1,6)}
    val_df = pd.read_csv(data / "validation.csv")
    assert [len(clients[i]) for i in range(1,6)] == [1268,798,1156,1013,805]
    assert len(val_df) == 1080
    val_ds = make_dataset(val_df, batch_size=BATCH_SIZE, shuffle=False)
