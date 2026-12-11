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
    # Original notebook cell 128

    # STEP 53B.3
    # Conservative overlap exclusion and external cohort freezing
    # No model inference or training

    import json
    import time
    import hashlib
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from pathlib import Path

    START = time.perf_counter()

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    DRIVE_ROOT = args.research_root

    EXTERNAL_DIR = DRIVE_ROOT / "external_validation"

    OVERLAP_DIR = EXTERNAL_DIR / "overlap_audit"

    FREEZE_DIR = EXTERNAL_DIR / "frozen_external_cohort"

    FREEZE_DIR.mkdir(parents=True, exist_ok=True)

    CLASS_NAMES = [
        "glioma", "meningioma", "pituitary", "notumor"
    ]

    PRIMARY_THRESHOLD = 6

    SCREENING_THRESHOLDS = [6, 8, 10]

    print("=" * 75)
    print("CONSERVATIVE EXTERNAL COHORT PREPARATION")
    print("=" * 75)

    def sha256_file(path):

        return hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()

    # ============================================================
    # 2. LOAD VERIFIED AUDIT RECORDS
    # ============================================================

    external = pd.read_csv(
        OVERLAP_DIR / "external_labelled_manifest.csv"
    )

    external_hashes = pd.read_csv(
        OVERLAP_DIR / "external_consistent_hashes.csv",
        dtype={"consistent_phash64": str}
    )

    original_hashes = pd.read_csv(
        OVERLAP_DIR / "original_consistent_hashes.csv",
        dtype={"consistent_phash64": str}
    )

    byte_matches = pd.read_csv(
        OVERLAP_DIR /
        "cross_dataset_byte_sha256_matches.csv"
    )

    pixel_matches = pd.read_csv(
        OVERLAP_DIR /
        "cross_dataset_consistent_pixel_sha256_matches.csv"
    )

    perceptual_pairs = pd.read_csv(
        OVERLAP_DIR /
        "perceptual_overlap_candidates.csv"
    )

    nearest = pd.read_csv(
        OVERLAP_DIR /
        "nearest_original_image_distances.csv"
    )

    root_exclusions = pd.read_csv(
        OVERLAP_DIR / "excluded_root_level_images.csv"
    )

    assert len(external) == 5941
    assert len(external_hashes) == 5941
    assert len(original_hashes) == 7200
    assert len(nearest) == 5941
    assert len(root_exclusions) == 2

    assert external["sample_id"].is_unique

    assert external_hashes["sample_id"].is_unique

    assert np.array_equal(
        external["sample_id"].to_numpy(),
        external_hashes["sample_id"].to_numpy()
    )

    assert set(nearest["external_index"]) == set(
        range(5941)
    )

    assert set(root_exclusions["image_path"]) == {
        "class_distribution_final.png",
        "model_benchmark.png"
    }

    print("Original audit records: VERIFIED")
    print("Root-level documentation exclusions: CONFIRMED")

    root_exclusions["visual_review_confirmed"] = True

    root_exclusions["exclusion_reason"] = (
        "Repository documentation figure; not an MRI sample"
    )

    root_exclusions.to_csv(
        FREEZE_DIR / "confirmed_documentation_exclusions.csv",
        index=False
    )

    # ============================================================
    # 3. IDENTIFY ALL EXACT MATCHES
    # ============================================================

    byte_ids = set(
        byte_matches["sample_id_external"]
    )

    pixel_ids = set(
        pixel_matches["sample_id_external"]
    )

    exact_ids = byte_ids | pixel_ids

    perceptual_ids = set(
        perceptual_pairs["external_sample_id"]
    )

    print("\nEXACT AND PERCEPTUAL OVERLAP")

    print("Byte-matched external images:", len(byte_ids))

    print("Pixel-matched external images:", len(pixel_ids))

    print("Combined exact matches:", len(exact_ids))

    print("Perceptual candidates:", len(perceptual_ids))

    print(
        "Exact matches outside perceptual candidates:",
        len(exact_ids - perceptual_ids)
    )

    # ============================================================
    # 4. ATTACH NEAREST ORIGINAL IMAGE DISTANCE
    # ============================================================

    nearest = nearest.sort_values(
        "external_index"
    ).reset_index(drop=True)

    assert np.array_equal(
        nearest["external_index"].to_numpy(),
        np.arange(len(external))
    )

    external["minimum_original_phash_distance"] = (
        nearest["minimum_hamming_distance"].to_numpy()
    )

    external["exact_byte_overlap"] = (
        external["sample_id"].isin(byte_ids)
    )

    external["exact_pixel_overlap"] = (
        external["sample_id"].isin(pixel_ids)
    )

    external["any_exact_overlap"] = (
        external["sample_id"].isin(exact_ids)
    )

    external["perceptual_candidate_le6"] = (
        external["minimum_original_phash_distance"] <= 6
    )

    assert set(
        external.loc[
            external["perceptual_candidate_le6"],
            "sample_id"
        ]
    ) == perceptual_ids

    # ============================================================
    # 5. CONSTRUCT PREDEFINED SCREENING COHORTS
    # ============================================================

    summary_records = []
    class_records = []
    partition_records = []
    manifest_registry = []

    for threshold in SCREENING_THRESHOLDS:

        excluded_mask = (
            external["any_exact_overlap"] |
            (
                external["minimum_original_phash_distance"]
                <= threshold
            )
        )

        retained = external.loc[
            ~excluded_mask
        ].copy()

        excluded = external.loc[
            excluded_mask
        ].copy()

        retained = retained.sort_values(
            "sample_id"
        ).reset_index(drop=True)

        excluded = excluded.sort_values(
            "sample_id"
        ).reset_index(drop=True)

        assert len(retained) + len(excluded) == 5941

        assert not retained["any_exact_overlap"].any()

        assert (
            retained["minimum_original_phash_distance"]
            > threshold
        ).all()

        assert retained["sample_id"].is_unique

        assert retained["pixel_sha256"].is_unique

        assert set(retained["sample_id"]).isdisjoint(
            excluded["sample_id"]
        )

        excluded["exclusion_reason"] = np.where(
            excluded["any_exact_overlap"],
            "Exact cross-dataset overlap",
            "Conservative perceptual similarity exclusion"
        )

        retained["screening_threshold"] = threshold

        retained["cohort_type"] = (
            "primary"
            if threshold == PRIMARY_THRESHOLD
            else "sensitivity"
        )

        manifest_path = (
            FREEZE_DIR /
            f"external_cohort_phash_gt{threshold}.csv"
        )

        retained.to_csv(
            manifest_path,
            index=False
        )

        excluded.to_csv(
            FREEZE_DIR /
            f"excluded_images_phash_le{threshold}.csv",
            index=False
        )

        summary_records.append({
            "screening_threshold": threshold,
            "original_external_images": len(external),
            "excluded_images": len(excluded),
            "retained_images": len(retained),
            "retention_rate": len(retained) / len(external),
            "classes_retained": retained["class_name"].nunique(),
            "cohort_type": (
                "primary"
                if threshold == PRIMARY_THRESHOLD
                else "sensitivity"
            )
        })

        manifest_registry.append({
            "screening_threshold": threshold,
            "filename": manifest_path.name,
            "samples": len(retained),
            "sha256": sha256_file(manifest_path)
        })

        for class_name in CLASS_NAMES:

            original_count = int(
                (external["class_name"] == class_name).sum()
            )

            retained_count = int(
                (retained["class_name"] == class_name).sum()
            )

            class_records.append({
                "screening_threshold": threshold,
                "class_name": class_name,
                "original_images": original_count,
                "excluded_images": (
                    original_count - retained_count
                ),
                "retained_images": retained_count,
                "retention_rate": (
                    retained_count / original_count
                )
            })

        for partition in [
            "train", "validation", "test"
        ]:

            original_count = int(
                (
                    external["repository_partition"]
                    == partition
                ).sum()
            )

            retained_count = int(
                (
                    retained["repository_partition"]
                    == partition
                ).sum()
            )

            partition_records.append({
                "screening_threshold": threshold,
                "repository_partition": partition,
                "original_images": original_count,
                "retained_images": retained_count,
                "excluded_images": (
                    original_count - retained_count
                )
            })

    # ============================================================
    # 6. SAVE COHORT COMPARISON
    # ============================================================

    summary = pd.DataFrame(summary_records)

    class_summary = pd.DataFrame(class_records)

    partition_summary = pd.DataFrame(partition_records)

    registry = pd.DataFrame(manifest_registry)

    summary.to_csv(
        FREEZE_DIR / "external_cohort_summary.csv",
        index=False
    )

    class_summary.to_csv(
        FREEZE_DIR / "classwise_cohort_retention.csv",
        index=False
    )

    partition_summary.to_csv(
        FREEZE_DIR / "partitionwise_cohort_retention.csv",
        index=False
    )

    registry.to_csv(
        FREEZE_DIR / "frozen_manifest_registry.csv",
        index=False
    )

    external.to_csv(
        FREEZE_DIR / "external_overlap_decision_registry.csv",
        index=False
    )

    print("\nCOHORT SCREENING SUMMARY")

    print(
        summary.round(6).to_string(index=False)
    )

    print("\nCLASS-WISE COHORT RETENTION")

    print(
        class_summary.round(6).to_string(index=False)
    )

    print("\nREPOSITORY PARTITION RETENTION")

    print(
        partition_summary.to_string(index=False)
    )

    # ============================================================
    # 7. VERIFY NESTED COHORTS
    # ============================================================

    cohorts = {}

    for threshold in SCREENING_THRESHOLDS:

        path = (
            FREEZE_DIR /
            f"external_cohort_phash_gt{threshold}.csv"
        )

        cohorts[threshold] = pd.read_csv(path)

    assert set(
        cohorts[10]["sample_id"]
    ).issubset(
        set(cohorts[8]["sample_id"])
    )

    assert set(
        cohorts[8]["sample_id"]
    ).issubset(
        set(cohorts[6]["sample_id"])
    )

    print("\nNested sensitivity cohorts: VERIFIED")

    primary = cohorts[PRIMARY_THRESHOLD]

    primary_path = (
        FREEZE_DIR /
        "external_cohort_phash_gt6.csv"
    )

    # ============================================================
    # 8. OVERLAP BY ORIGINAL SOURCE AND PARTITION
    # ============================================================

    source_overlap = (
        pixel_matches.groupby(
            ["source_original", "partition_original"]
        )
        .agg(
            matched_pairs=(
                "sample_id_external", "size"
            ),
            unique_external_images=(
                "sample_id_external", "nunique"
            )
        )
        .reset_index()
    )

    source_overlap.to_csv(
        FREEZE_DIR / "exact_overlap_by_original_source.csv",
        index=False
    )

    print("\nEXACT PIXEL OVERLAP BY ORIGINAL SOURCE")

    print(source_overlap.to_string(index=False))

    # ============================================================
    # 9. PUBLICATION FIGURE
    # ============================================================

    original_counts = (
        external["class_name"]
        .value_counts()
        .reindex(CLASS_NAMES)
    )

    x = np.arange(len(CLASS_NAMES))

    fig, ax = plt.subplots(figsize=(8, 4.8))

    width = 0.19

    ax.bar(
        x - 1.5 * width,
        original_counts.to_numpy(),
        width,
        label="Original external dataset"
    )

    for i, threshold in enumerate(
        SCREENING_THRESHOLDS
    ):

        counts = (
            cohorts[threshold]["class_name"]
            .value_counts()
            .reindex(CLASS_NAMES, fill_value=0)
        )

        ax.bar(
            x + (i - 0.5) * width,
            counts.to_numpy(),
            width,
            label=f"pHash distance > {threshold}"
        )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Glioma", "Meningioma",
        "Pituitary", "No tumour"
    ])

    ax.set_ylabel("Number of MRI images")

    ax.set_title(
        "External cohort retention after overlap screening"
    )

    ax.legend(fontsize=8)

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    for ext in ["png", "pdf"]:

        fig.savefig(
            FREEZE_DIR /
            f"external_cohort_retention.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.show()
    plt.close(fig)

    # ============================================================
    # 10. FREEZE EVALUATION PROTOCOL
    # ============================================================

    primary_counts = (
        primary["class_name"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
    )

    all_classes_present = bool(
        (primary_counts > 0).all()
    )

    protocol = {
        "dataset_name": "BDNeuro-MRI",
        "dataset_version": 7,
        "doi": "10.17632/zwr4ntf94j.7",
        "original_external_mri_images": 5941,
        "documentation_images_excluded": 2,
        "original_comparison_images": 7200,
        "exact_byte_overlap_images": len(byte_ids),
        "exact_pixel_overlap_images": len(pixel_ids),
        "combined_exact_overlap_images": len(exact_ids),
        "primary_perceptual_threshold": PRIMARY_THRESHOLD,
        "sensitivity_thresholds": [8, 10],
        "primary_cohort_images": len(primary),
        "primary_cohort_class_counts": {
            k: int(v)
            for k, v in primary_counts.items()
        },
        "primary_manifest_sha256": sha256_file(primary_path),
        "all_classes_present": all_classes_present,
        "cohort_definition": (
            "Exclude union of exact byte, exact pixel "
            "and perceptual similarity candidates"
        ),
        "cohort_selection_based_on_predictions": False,
        "cohort_selection_based_on_confidence": False,
        "perceptual_candidates_confirmed_duplicates": False,
        "patient_level_independence_established": False,
        "independent_clinical_validation_established": False,
        "evaluation_type": (
            "Overlap-screened cross-dataset evaluation"
        ),
        "repository_partitions_combined": True,
        "models_to_evaluate": [
            f"{algorithm}_seed{seed}"
            for algorithm in [
                "centralized", "fedavg", "fedprox"
            ]
            for seed in [42, 123, 2026]
        ],
        "primary_metric": "macro_f1",
        "deployed_model": "fedavg_seed123",
        "frozen_temperature": 1.3641760447751972,
        "frozen_confidence_threshold": 0.878,
        "external_parameter_optimization_allowed": False,
        "external_model_selection_allowed": False,
        "external_inference_performed": False,
        "training_performed": False,
        "manifest_frozen": all_classes_present,
        "elapsed_seconds": time.perf_counter() - START
    }

    with open(
        FREEZE_DIR / "external_evaluation_protocol.json",
        "w"
    ) as f:

        json.dump(protocol, f, indent=2)

    # ============================================================
    # 11. FINAL REPORT
    # ============================================================

    print("\n" + "=" * 75)
    print("FINAL EXTERNAL COHORT REPORT")
    print("=" * 75)

    print("Original external MRI images:", len(external))

    print(
        "Primary cohort excluded images:",
        len(external) - len(primary)
    )

    print("Primary cohort retained images:", len(primary))

    print(
        "Primary cohort retention rate:",
        f"{len(primary)/len(external):.2%}"
    )

    print("\nPRIMARY COHORT CLASS DISTRIBUTION")

    print(primary_counts.to_string())

    print("\nSENSITIVITY COHORT SIZES")

    for threshold in SCREENING_THRESHOLDS:

        print(
            f"pHash distance > {threshold}:",
            len(cohorts[threshold])
        )

    print("\nPrimary manifest SHA256:")

    print(sha256_file(primary_path))

    print("\nResults directory:", FREEZE_DIR)

    print(
        "Elapsed time:",
        round(time.perf_counter() - START, 2),
        "seconds"
    )

    print("\n" + "=" * 75)

    if all_classes_present:

        print("STEP 53B.3 PASSED")
        print("External evaluation manifests frozen.")

    else:

        print("STEP 53B.3 REQUIRES REVIEW")
        print("At least one class is absent from primary cohort.")

    print("Conservative overlap exclusion completed.")
    print("Sensitivity cohorts prepared.")
    print("Patient-level independence not established.")
    print("No external inference performed.")
    print("No model training initiated.")
    print("Manuscript preparation not commenced.")
    print("=" * 75)
