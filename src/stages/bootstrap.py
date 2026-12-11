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
    # Original notebook cell 123

    # STEP 52A: Group-aware paired bootstrap analysis
    # No training and no additional model inference

    import json
    import time
    import hashlib
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from pathlib import Path

    START = time.perf_counter()

    DRIVE_ROOT = args.research_root

    PROJECT_ROOT = args.project_root

    FINAL_DIR = (
        DRIVE_ROOT / "federated_final/final_experiments"
    )

    TEST_EVAL_DIR = FINAL_DIR / "final_test_evaluation"

    COMPARE_DIR = TEST_EVAL_DIR / "nine_model_comparison"

    DATA_DIR = (
        PROJECT_ROOT /
        "experiments/leakage_aware_v2/phase5/v001/data"
    )

    STAT_DIR = COMPARE_DIR / "statistical_uncertainty"

    STAT_DIR.mkdir(parents=True, exist_ok=True)

    SEEDS = [42, 123, 2026]

    ALGORITHMS = [
        "centralized", "fedavg", "fedprox"
    ]

    N_BOOTSTRAP = 5000
    BOOTSTRAP_SEED = 20261206

    GROUP_COLUMN = "phase2_group_id"

    print("=" * 75)
    print("GROUP-AWARE PAIRED BOOTSTRAP ANALYSIS")
    print("=" * 75)

    # ============================================================
    # 1. VERIFY TEST MANIFEST AND GROUP STRUCTURE
    # ============================================================

    test_path = DATA_DIR / "test.csv"

    df = pd.read_csv(test_path)

    assert len(df) == 1080
    assert df["sample_id"].is_unique

    assert GROUP_COLUMN in df.columns
    assert df[GROUP_COLUMN].notna().all()

    manifest_hash = hashlib.sha256(
        test_path.read_bytes()
    ).hexdigest()

    y_true = df["class_index"].to_numpy(
        dtype=np.int64
    )

    groups, group_index = np.unique(
        df[GROUP_COLUMN].astype(str),
        return_inverse=True
    )

    n_groups = len(groups)

    group_sizes = np.bincount(group_index)

    group_audit = (
        df.groupby(GROUP_COLUMN)
        .agg(
            samples=("sample_id", "size"),
            classes=("class_index", "nunique"),
            sources=("source", "nunique")
        )
        .reset_index()
    )

    group_audit.to_csv(
        STAT_DIR / "bootstrap_group_structure.csv",
        index=False
    )

    print("Test images:", len(df))
    print("Resampling groups:", n_groups)
    print("Minimum group size:", group_sizes.min())
    print("Maximum group size:", group_sizes.max())
    print("Mean group size:", round(group_sizes.mean(), 3))

    print(
        "Groups containing multiple classes:",
        int((group_audit["classes"] > 1).sum())
    )

    # Verify that exact pixel duplicates are not
    # separated across bootstrap groups.

    pixel_group_counts = df.groupby(
        "pixel_sha256"
    )[GROUP_COLUMN].nunique()

    assert pixel_group_counts.max() == 1, (
        "Identical pixel hashes cross bootstrap groups."
    )

    print("Exact duplicate grouping: VERIFIED")

    # ============================================================
    # 2. LOAD ALL NINE SAVED PREDICTIONS
    # ============================================================

    experiments = []

    predictions = []

    for algorithm in ALGORITHMS:

        for seed in SEEDS:

            name = f"{algorithm}_seed{seed}"

            directory = TEST_EVAL_DIR / name

            with np.load(
                directory / "test_inference_outputs.npz",
                allow_pickle=False
            ) as data:

                saved_y = data["y_true"]
                saved_pred = data["y_pred"]

            assert np.array_equal(saved_y, y_true)

            assert len(saved_pred) == len(df)

            assert np.isin(
                saved_pred, [0, 1, 2, 3]
            ).all()

            pred_df = pd.read_csv(
                directory / "test_predictions.csv"
            )

            assert pred_df["sample_id"].tolist() == (
                df["sample_id"].tolist()
            )

            with open(
                directory / "test_inference_summary.json"
            ) as f:

                metadata = json.load(f)

            assert metadata["test_manifest_sha256"] == (
                manifest_hash
            )

            experiments.append(name)

            predictions.append(
                saved_pred.astype(np.int64)
            )

            print(name, "| VERIFIED")

    predictions = np.asarray(predictions)

    assert predictions.shape == (9, 1080)

    # ============================================================
    # 3. CONSTRUCT GROUP-LEVEL CONFUSION MATRICES
    # ============================================================

    group_cm = np.zeros(
        (9, n_groups, 16),
        dtype=np.float64
    )

    for m in range(9):

        cell_index = (
            4 * y_true + predictions[m]
        )

        np.add.at(
            group_cm[m],
            (group_index, cell_index),
            1
        )

    assert np.all(
        group_cm.sum(axis=(1, 2)) == 1080
    )

    def metrics_from_cm(cm):

        cm = cm.reshape(-1, 4, 4)

        tp = np.diagonal(
            cm, axis1=1, axis2=2
        )

        support = cm.sum(axis=2)

        predicted = cm.sum(axis=1)

        denominator = support + predicted

        class_f1 = np.divide(
            2 * tp,
            denominator,
            out=np.zeros_like(tp),
            where=denominator > 0
        )

        accuracy = (
            tp.sum(axis=1) /
            cm.sum(axis=(1, 2))
        )

        macro_f1 = class_f1.mean(axis=1)

        return np.column_stack([
            accuracy, macro_f1
        ])

    point_metrics = metrics_from_cm(
        group_cm.sum(axis=1)
    )

    # Verify point estimates against Step 51B.

    original = pd.read_csv(
        COMPARE_DIR /
        "nine_model_comprehensive_metrics.csv"
    )

    for m, name in enumerate(experiments):

        algorithm, seed_text = name.split("_seed")

        row = original[
            (original["algorithm"] == algorithm) &
            (original["seed"] == int(seed_text))
        ].iloc[0]

        assert np.isclose(
            point_metrics[m, 0],
            row["accuracy"],
            atol=1e-10
        )

        assert np.isclose(
            point_metrics[m, 1],
            row["macro_f1"],
            atol=1e-10
        )

    print("\nOriginal point estimates: VERIFIED")

    # ============================================================
    # 4. PAIRED GROUP BOOTSTRAP
    # ============================================================

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    bootstrap = np.empty(
        (N_BOOTSTRAP, 9, 2),
        dtype=np.float64
    )

    # Each resample draws n_groups groups with replacement.
    # Every model receives exactly the same group weights.

    flat_cm = group_cm.transpose(
        1, 0, 2
    ).reshape(n_groups, 9 * 16)

    accepted = 0
    attempts = 0
    rejected = 0

    while accepted < N_BOOTSTRAP:

        attempts += 1

        sampled = rng.integers(
            0, n_groups, size=n_groups
        )

        weights = np.bincount(
            sampled,
            minlength=n_groups
        ).astype(np.float64)

        cm = (
            weights @ flat_cm
        ).reshape(9, 4, 4)

        # Require all four true classes to be present.

        if np.any(cm[0].sum(axis=1) == 0):

            rejected += 1
            continue

        bootstrap[accepted] = metrics_from_cm(cm)

        accepted += 1

        if accepted % 1000 == 0:

            print(
                f"Bootstrap replicates: "
                f"{accepted}/{N_BOOTSTRAP}"
            )

    # ============================================================
    # 5. MODEL-LEVEL CONFIDENCE INTERVALS
    # ============================================================

    METRICS = ["accuracy", "macro_f1"]

    records = []

    for m, name in enumerate(experiments):

        algorithm, seed_text = name.split("_seed")

        for k, metric in enumerate(METRICS):

            values = bootstrap[:, m, k]

            low, high = np.percentile(
                values, [2.5, 97.5]
            )

            records.append({
                "algorithm": algorithm,
                "seed": int(seed_text),
                "metric": metric,
                "point_estimate": point_metrics[m, k],
                "bootstrap_mean": values.mean(),
                "ci95_lower": low,
                "ci95_upper": high
            })

    model_ci = pd.DataFrame(records)

    model_ci.to_csv(
        STAT_DIR / "model_group_bootstrap_ci.csv",
        index=False
    )

    # ============================================================
    # 6. ALGORITHM-LEVEL CONFIDENCE INTERVALS
    # ============================================================

    # Average the three fixed trained seeds within each
    # resample. These intervals reflect test-group sampling
    # uncertainty, conditional on the trained models.

    algorithm_bootstrap = bootstrap.reshape(
        N_BOOTSTRAP, 3, 3, 2
    ).mean(axis=2)

    algorithm_points = point_metrics.reshape(
        3, 3, 2
    ).mean(axis=1)

    records = []

    for a, algorithm in enumerate(ALGORITHMS):

        for k, metric in enumerate(METRICS):

            values = algorithm_bootstrap[:, a, k]

            low, high = np.percentile(
                values, [2.5, 97.5]
            )

            records.append({
                "algorithm": algorithm,
                "metric": metric,
                "point_estimate": algorithm_points[a, k],
                "bootstrap_mean": values.mean(),
                "ci95_lower": low,
                "ci95_upper": high
            })

    algorithm_ci = pd.DataFrame(records)

    algorithm_ci.to_csv(
        STAT_DIR / "algorithm_group_bootstrap_ci.csv",
        index=False
    )

    # ============================================================
    # 7. PAIRED ALGORITHM DIFFERENCE INTERVALS
    # ============================================================

    comparisons = [
        (0, 1),
        (0, 2),
        (2, 1)
    ]

    records = []

    for first, second in comparisons:

        for k, metric in enumerate(METRICS):

            values = (
                algorithm_bootstrap[:, first, k] -
                algorithm_bootstrap[:, second, k]
            )

            point = (
                algorithm_points[first, k] -
                algorithm_points[second, k]
            )

            low, high = np.percentile(
                values, [2.5, 97.5]
            )

            records.append({
                "comparison": (
                    f"{ALGORITHMS[first]}_minus_"
                    f"{ALGORITHMS[second]}"
                ),
                "metric": metric,
                "point_difference": point,
                "bootstrap_mean_difference":
                    values.mean(),
                "ci95_lower": low,
                "ci95_upper": high,
                "interval_excludes_zero": bool(
                    low > 0 or high < 0
                )
            })

    paired_ci = pd.DataFrame(records)

    paired_ci.to_csv(
        STAT_DIR / "paired_algorithm_bootstrap_ci.csv",
        index=False
    )

    np.savez_compressed(
        STAT_DIR / "bootstrap_replicates.npz",
        model_bootstrap=bootstrap,
        algorithm_bootstrap=algorithm_bootstrap,
        experiment_names=np.asarray(experiments),
        algorithm_names=np.asarray(ALGORITHMS),
        metric_names=np.asarray(METRICS)
    )

    # ============================================================
    # 8. PUBLICATION FIGURE
    # ============================================================

    plot_df = paired_ci[
        paired_ci["metric"] == "macro_f1"
    ].reset_index(drop=True)

    labels = [
        "Centralized - FedAvg",
        "Centralized - FedProx",
        "FedProx - FedAvg"
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))

    for i, row in plot_df.iterrows():

        point = row["point_difference"] * 100

        low = row["ci95_lower"] * 100

        high = row["ci95_upper"] * 100

        ax.hlines(
            i, low, high,
            linewidth=2
        )

        ax.scatter(
            point, i,
            color="black",
            s=35,
            zorder=3
        )

    ax.axvline(
        0,
        color="gray",
        linestyle="--",
        linewidth=1
    )

    ax.set_yticks(
        range(len(labels)),
        labels
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Paired macro-F1 difference "
        "(percentage points)"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            STAT_DIR /
            f"paired_macro_f1_bootstrap_intervals.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.show()
    plt.close(fig)

    # ============================================================
    # 9. SAVE METHODOLOGICAL RECORD
    # ============================================================

    metadata = {
        "method": "Paired nonparametric group bootstrap",
        "confidence_interval": "Percentile 95%",
        "bootstrap_replicates": N_BOOTSTRAP,
        "bootstrap_random_seed": BOOTSTRAP_SEED,
        "resampling_column": GROUP_COLUMN,
        "test_images": len(df),
        "number_of_groups": n_groups,
        "maximum_group_size": int(group_sizes.max()),
        "minimum_group_size": int(group_sizes.min()),
        "attempted_replicates": attempts,
        "rejected_missing_class_replicates": rejected,
        "models": experiments,
        "paired_resampling": True,
        "algorithm_aggregation": (
            "Mean of three fixed trained seeds "
            "within each bootstrap replicate"
        ),
        "test_manifest_sha256": manifest_hash,
        "patient_level_independence_established": False,
        "training_seed_uncertainty_incorporated": False,
        "population_prevalence_estimated": False,
        "multiple_comparison_adjustment": False,
        "analysis_status": "Exploratory post-hoc",
        "additional_training_performed": False,
        "additional_inference_performed": False,
        "elapsed_seconds": time.perf_counter() - START
    }

    with open(
        STAT_DIR / "bootstrap_methodology.json",
        "w"
    ) as f:

        json.dump(metadata, f, indent=2)

    # ============================================================
    # 10. FINAL REPORT
    # ============================================================

    print("\n" + "=" * 75)
    print("ALGORITHM GROUP-BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 75)

    print(
        algorithm_ci.round(6).to_string(index=False)
    )

    print("\nPAIRED ALGORITHM DIFFERENCE INTERVALS")

    print(
        paired_ci.round(6).to_string(index=False)
    )

    print("\nSELECTED DEPLOYED FEDAVG MODEL")

    print(
        model_ci[
            (model_ci["algorithm"] == "fedavg") &
            (model_ci["seed"] == 123)
        ].round(6).to_string(index=False)
    )

    print("\nResampling groups:", n_groups)

    print("Successful bootstrap replicates:", accepted)

    print("Rejected replicates:", rejected)

    print("Results directory:", STAT_DIR)

    print(
        "Elapsed time:",
        round(time.perf_counter() - START, 2),
        "seconds"
    )

    print("\n" + "=" * 75)
    print("STEP 52A PASSED")
    print("Group-aware paired uncertainty analysis completed.")
    print("Original model predictions unchanged.")
    print("No training or additional inference performed.")
    print("Manuscript preparation not commenced.")
    print("=" * 75)
