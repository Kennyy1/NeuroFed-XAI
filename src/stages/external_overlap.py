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
    # Original notebook cell 127

    # STEP 53B.2: External dataset overlap screening
    # No training, inference or parameter optimization

    import json
    import time
    import hashlib
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from pathlib import Path
    from PIL import Image
    from scipy.fft import dct

    START = time.perf_counter()

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    DRIVE_ROOT = args.research_root

    PROJECT_ROOT = args.project_root

    DATA_DIR = (
        PROJECT_ROOT /
        "experiments/leakage_aware_v2/phase5/v001/data"
    )

    EXTERNAL_DIR = DRIVE_ROOT / "external_validation"

    IMAGE_DIR = args.external_root / "dataset"

    AUDIT_DIR = EXTERNAL_DIR / "integrity_audit"

    OVERLAP_DIR = EXTERNAL_DIR / "overlap_audit"

    OVERLAP_DIR.mkdir(parents=True, exist_ok=True)

    CLASS_NAMES = [
        "glioma", "meningioma", "pituitary", "notumor"
    ]

    PHASH_SCREENING_THRESHOLD = 6

    print("=" * 75)
    print("EXTERNAL DATASET CROSS-DATASET OVERLAP SCREENING")
    print("=" * 75)

    # ============================================================
    # 2. RESOLVE ADDITIONAL ROOT-LEVEL IMAGES
    # ============================================================

    candidate = pd.read_csv(
        AUDIT_DIR / "external_candidate_manifest.csv"
    )

    assert len(candidate) == 5943

    valid_classes = candidate["class_name"].isin(
        CLASS_NAMES
    )

    valid_partitions = candidate[
        "repository_partition"
    ].isin(["train", "validation", "test"])

    excluded = candidate[
        ~(valid_classes & valid_partitions)
    ].copy()

    external = candidate[
        valid_classes & valid_partitions
    ].copy().reset_index(drop=True)

    assert len(excluded) == 2
    assert len(external) == 5941

    assert all(
        len(Path(p).parts) == 1
        for p in excluded["image_path"]
    )

    print("\nADDITIONAL ROOT-LEVEL IMAGES")

    print(
        excluded[
            ["image_path", "width", "height"]
        ].to_string(index=False)
    )

    # Display both additional images for visual verification.

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6)
    )

    for ax, (_, row) in zip(
        axes, excluded.iterrows()
    ):

        with Image.open(
            IMAGE_DIR / row["image_path"]
        ) as image:

            ax.imshow(image.convert("RGB"))

        ax.set_title(
            Path(row["image_path"]).name,
            fontsize=10
        )

        ax.axis("off")

    plt.tight_layout()
    plt.show()
    plt.close(fig)

    excluded["exclusion_reason"] = (
        "Outside repository-defined labelled MRI partitions"
    )

    excluded.to_csv(
        OVERLAP_DIR / "excluded_root_level_images.csv",
        index=False
    )

    expected_counts = {
        "glioma": 2191,
        "meningioma": 1478,
        "pituitary": 1485,
        "notumor": 787
    }

    assert (
        external["class_name"].value_counts().to_dict()
        == expected_counts
    )

    print("\nLabelled external MRI images:", len(external))
    print("Root-level images excluded:", len(excluded))

    # ============================================================
    # 3. LOAD ORIGINAL FROZEN DATASET
    # ============================================================

    original_parts = []

    for partition in [
        "train", "validation", "test"
    ]:

        part = pd.read_csv(
            DATA_DIR / f"{partition}.csv"
        )

        part["audit_partition"] = partition

        original_parts.append(part)

    original = pd.concat(
        original_parts, ignore_index=True
    )

    assert len(original) == 7200

    assert original["sample_id"].is_unique

    print("\nORIGINAL DATASET")

    print(
        original["audit_partition"]
        .value_counts().to_string()
    )

    # ============================================================
    # 4. CONSISTENT IMAGE HASHING PROCEDURE
    # ============================================================

    def consistent_hashes(path):

        raw = Path(path).read_bytes()

        byte_hash = hashlib.sha256(raw).hexdigest()

        with Image.open(path) as image:

            rgb = image.convert("RGB")

            pixels = np.asarray(rgb)

            # Include dimensions to distinguish differently
            # shaped images with identical flattened bytes.

            dimension_bytes = np.asarray(
                pixels.shape, dtype="<u8"
            ).tobytes()

            pixel_hash = hashlib.sha256(
                dimension_bytes + pixels.tobytes()
            ).hexdigest()

            gray = rgb.convert("L").resize(
                (32, 32),
                Image.Resampling.LANCZOS
            )

            arr = np.asarray(
                gray, dtype=np.float64
            )

            coefficients = dct(
                dct(arr, axis=0),
                axis=1
            )[:8, :8]

            bits = (
                coefficients >
                np.median(coefficients)
            ).flatten()

            phash = int(
                "".join(
                    str(int(b)) for b in bits
                ),
                2
            )

        return (
            byte_hash,
            pixel_hash,
            f"{phash:016x}"
        )


    def build_consistent_hash_table(
        df, root, dataset_name
    ):

        records = []

        for i, (_, row) in enumerate(
            df.iterrows(), start=1
        ):

            path = root / row["image_path"]

            assert path.is_file(), str(path)

            byte_hash, pixel_hash, phash = (
                consistent_hashes(path)
            )

            # Verify against the original byte hash.

            assert byte_hash == row["byte_sha256"], (
                "Image integrity mismatch",
                row["sample_id"]
            )

            records.append({
                "sample_id": row["sample_id"],
                "image_path": row["image_path"],
                "class_name": row["class_name"],
                "source": row["source"],
                "partition": (
                    row["audit_partition"]
                    if dataset_name == "original"
                    else row["repository_partition"]
                ),
                "byte_sha256": byte_hash,
                "consistent_pixel_sha256": pixel_hash,
                "consistent_phash64": phash
            })

            if i % 1000 == 0:

                print(
                    f"{dataset_name}: {i}/{len(df)}",
                    flush=True
                )

        return pd.DataFrame(records)

    print("\nRECOMPUTING CONSISTENT HASHES")

    original_hashes = build_consistent_hash_table(
        original,
        PROJECT_ROOT,
        "original"
    )

    external_hashes = build_consistent_hash_table(
        external,
        IMAGE_DIR,
        "external"
    )

    original_hashes.to_csv(
        OVERLAP_DIR / "original_consistent_hashes.csv",
        index=False
    )

    external_hashes.to_csv(
        OVERLAP_DIR / "external_consistent_hashes.csv",
        index=False
    )

    print("All original and external byte hashes verified.")

    # ============================================================
    # 5. EXACT CROSS-DATASET OVERLAP
    # ============================================================

    exact_records = []

    for column in [
        "byte_sha256",
        "consistent_pixel_sha256"
    ]:

        matches = external_hashes.merge(
            original_hashes,
            on=column,
            suffixes=("_external", "_original")
        )

        matches["match_type"] = column

        matches.to_csv(
            OVERLAP_DIR /
            f"cross_dataset_{column}_matches.csv",
            index=False
        )

        exact_records.append({
            "match_type": column,
            "matched_pairs": len(matches),
            "matched_external_images": int(
                matches["sample_id_external"].nunique()
            ),
            "matched_original_images": int(
                matches["sample_id_original"].nunique()
            ),
            "conflicting_label_pairs": int(
                (
                    matches["class_name_external"] !=
                    matches["class_name_original"]
                ).sum()
            )
        })

    exact_summary = pd.DataFrame(exact_records)

    exact_summary.to_csv(
        OVERLAP_DIR / "exact_overlap_summary.csv",
        index=False
    )

    print("\nEXACT CROSS-DATASET OVERLAP")

    print(exact_summary.to_string(index=False))

    # ============================================================
    # 6. PERCEPTUAL HASH SIMILARITY SCREENING
    # ============================================================

    original_phashes = np.asarray(
        [
            int(h, 16)
            for h in original_hashes[
                "consistent_phash64"
            ]
        ],
        dtype=np.uint64
    )

    external_phashes = np.asarray(
        [
            int(h, 16)
            for h in external_hashes[
                "consistent_phash64"
            ]
        ],
        dtype=np.uint64
    )

    # Lookup table for Hamming distance computation.

    popcount = np.asarray(
        [i.bit_count() for i in range(256)],
        dtype=np.uint8
    )

    def hamming_distances(a, b):

        xor = np.bitwise_xor(
            a[:, None],
            b[None, :]
        )

        bytes_view = xor.view(
            np.uint8
        ).reshape(
            len(a), len(b), 8
        )

        return popcount[
            bytes_view
        ].sum(axis=2)

    candidate_pairs = []
    nearest_records = []

    BATCH_SIZE = 128

    print("\nPERCEPTUAL SIMILARITY SCREENING")

    for start in range(
        0, len(external_phashes), BATCH_SIZE
    ):

        stop = min(
            start + BATCH_SIZE,
            len(external_phashes)
        )

        distances = hamming_distances(
            external_phashes[start:stop],
            original_phashes
        )

        nearest = distances.argmin(axis=1)

        for i, j in enumerate(nearest):

            nearest_records.append({
                "external_index": start + i,
                "original_index": int(j),
                "minimum_hamming_distance": int(
                    distances[i, j]
                )
            })

        rows, cols = np.where(
            distances <= PHASH_SCREENING_THRESHOLD
        )

        for i, j in zip(rows, cols):

            candidate_pairs.append({
                "external_index": start + int(i),
                "original_index": int(j),
                "hamming_distance": int(
                    distances[i, j]
                )
            })

        if start % 1024 == 0:

            print(
                f"Screened {stop}/{len(external_phashes)}",
                flush=True
            )

    pairs = pd.DataFrame(
        candidate_pairs,
        columns=[
            "external_index",
            "original_index",
            "hamming_distance"
        ]
    )

    nearest_df = pd.DataFrame(nearest_records)

    # Attach complete image metadata to each candidate pair.

    external_metadata = external_hashes.add_prefix(
        "external_"
    )

    original_metadata = original_hashes.add_prefix(
        "original_"
    )

    pairs = pairs.merge(
        external_metadata,
        left_on="external_index",
        right_index=True,
        how="left"
    ).merge(
        original_metadata,
        left_on="original_index",
        right_index=True,
        how="left"
    )

    pairs = pairs.sort_values(
        [
            "hamming_distance",
            "external_sample_id",
            "original_sample_id"
        ]
    )

    pairs["same_class"] = (
        pairs["external_class_name"] ==
        pairs["original_class_name"]
    )

    pairs.to_csv(
        OVERLAP_DIR / "perceptual_overlap_candidates.csv",
        index=False
    )

    nearest_df.to_csv(
        OVERLAP_DIR / "nearest_original_image_distances.csv",
        index=False
    )

    print("\nPERCEPTUAL SCREENING SUMMARY")

    print("Candidate image pairs:", len(pairs))

    print(
        "External images with candidates:",
        pairs["external_sample_id"].nunique()
    )

    print(
        "Original images with candidates:",
        pairs["original_sample_id"].nunique()
    )

    print("\nCandidate pairs by Hamming distance:")

    print(
        pairs["hamming_distance"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nCandidate pairs by original partition:")

    print(
        pairs["original_partition"]
        .value_counts()
        .to_string()
    )

    print(
        "\nCandidate pairs with different labels:",
        int((~pairs["same_class"]).sum())
    )

    # ============================================================
    # 7. VISUAL INSPECTION OF CLOSEST CANDIDATES
    # ============================================================

    # Illustrative inspection only.
    # This does not resolve every candidate pair.

    if len(pairs) > 0:

        examples = (
            pairs.drop_duplicates("external_sample_id")
            .head(8)
        )

        fig, axes = plt.subplots(
            len(examples), 2,
            figsize=(8, 3 * len(examples)),
            squeeze=False
        )

        for i, (_, row) in enumerate(
            examples.iterrows()
        ):

            with Image.open(
                IMAGE_DIR / row["external_image_path"]
            ) as image:

                axes[i, 0].imshow(
                    image.convert("RGB")
                )

            with Image.open(
                PROJECT_ROOT /
                row["original_image_path"]
            ) as image:

                axes[i, 1].imshow(
                    image.convert("RGB")
                )

            axes[i, 0].set_title(
                f"External: {row['external_class_name']}"
            )

            axes[i, 1].set_title(
                f"Original: {row['original_class_name']}\n"
                f"Hamming distance: "
                f"{row['hamming_distance']}"
            )

            axes[i, 0].axis("off")
            axes[i, 1].axis("off")

        plt.tight_layout()

        fig.savefig(
            OVERLAP_DIR / "closest_candidate_examples.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.show()
        plt.close(fig)

    # ============================================================
    # 8. SAVE PROVISIONAL EXTERNAL MANIFEST AND AUDIT
    # ============================================================

    external.to_csv(
        OVERLAP_DIR / "external_labelled_manifest.csv",
        index=False
    )

    audit = {
        "dataset_name": "BDNeuro-MRI",
        "dataset_version": 7,
        "doi": "10.17632/zwr4ntf94j.7",
        "original_images": len(original),
        "external_labelled_images": len(external),
        "excluded_root_level_images": len(excluded),
        "all_image_byte_hashes_verified": True,
        "consistent_hashing_applied": True,
        "cross_dataset_pairs_screened": (
            len(original) * len(external)
        ),
        "exact_overlap_summary": exact_records,
        "phash_screening_threshold":
            PHASH_SCREENING_THRESHOLD,
        "perceptual_candidate_pairs": len(pairs),
        "external_images_with_perceptual_candidates":
            int(pairs["external_sample_id"].nunique()),
        "perceptual_candidates_are_confirmed_duplicates":
            False,
        "root_level_visual_review_pending": True,
        "external_evaluation_manifest_frozen": False,
        "patient_level_independence_established": False,
        "model_inference_performed": False,
        "training_performed": False,
        "elapsed_seconds": time.perf_counter() - START
    }

    with open(
        OVERLAP_DIR / "cross_dataset_overlap_audit.json",
        "w"
    ) as f:

        json.dump(audit, f, indent=2)

    # ============================================================
    # 9. FINAL REPORT
    # ============================================================

    print("\n" + "=" * 75)
    print("CROSS-DATASET OVERLAP SCREENING REPORT")
    print("=" * 75)

    print("Original MRI images:", len(original))
    print("External labelled MRI images:", len(external))

    print(
        "Total image pairs screened:",
        f"{len(original) * len(external):,}"
    )

    print(
        "Perceptual candidate pairs:",
        len(pairs)
    )

    print("Results directory:", OVERLAP_DIR)

    print(
        "Elapsed time:",
        round(time.perf_counter() - START, 2),
        "seconds"
    )

    print("\n" + "=" * 75)
    print("STEP 53B.2 COMPLETED")
    print("Consistent cross-dataset hashing completed.")
    print("Exact overlap screening completed.")
    print("Perceptual similarity screening completed.")
    print("Candidate review pending.")
    print("External evaluation manifest not yet frozen.")
    print("No model inference performed.")
    print("No training initiated.")
    print("Manuscript preparation not commenced.")
    print("=" * 75)
