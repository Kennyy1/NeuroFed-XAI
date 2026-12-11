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
    # Original notebook cell 126

    # STEP 53B.1: External dataset extraction and integrity audit
    # No model inference or training

    import json
    import time
    import hashlib
    import zipfile
    import io
    import shutil
    import numpy as np
    import pandas as pd

    from PIL import Image
    from pathlib import Path
    from scipy.fft import dct

    START = time.perf_counter()

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    DRIVE_ROOT = args.research_root

    EXTERNAL_DIR = DRIVE_ROOT / "external_validation"

    OUTER_ZIP = EXTERNAL_DIR / (
        "BDNeuro-MRI A Bangladeshi Clinical Brain Tumor MRI.zip"
    )

    LOCAL_DIR = args.external_root

    IMAGE_DIR = LOCAL_DIR / "dataset"

    AUDIT_DIR = EXTERNAL_DIR / "integrity_audit"

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    EXPECTED_HASH = (
        "c0c76f2008fca444e0a29e4462d13eeb7"
        "ebb845e95702a0de0b96e33ba0acce9"
    )

    CLASS_NAMES = [
        "glioma", "meningioma", "pituitary", "notumor"
    ]

    print("=" * 75)
    print("EXTERNAL DATASET EXTRACTION AND INTEGRITY AUDIT")
    print("=" * 75)

    def sha256_file(path):

        return hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()

    assert OUTER_ZIP.is_file()

    assert sha256_file(OUTER_ZIP) == EXPECTED_HASH

    print("Original downloaded archive: VERIFIED")

    # ============================================================
    # 2. EXTRACT NESTED ARCHIVE
    # ============================================================

    with zipfile.ZipFile(OUTER_ZIP) as outer:

        assert outer.testzip() is None

        nested = [
            name for name in outer.namelist()
            if name.lower().endswith(".zip")
        ]

        assert len(nested) == 1

        inner_bytes = outer.read(nested[0])

        inner_hash = hashlib.sha256(
            inner_bytes
        ).hexdigest()

        for name in outer.namelist():

            if name.lower().endswith(".png"):

                destination = (
                    AUDIT_DIR / Path(name).name
                )

                destination.write_bytes(
                    outer.read(name)
                )

        with zipfile.ZipFile(
            io.BytesIO(inner_bytes)
        ) as inner:

            assert inner.testzip() is None

            # Prevent extraction outside the target directory.

            for member in inner.infolist():

                destination = (
                    IMAGE_DIR / member.filename
                ).resolve()

                assert destination.is_relative_to(
                    IMAGE_DIR.resolve()
                ), "Unsafe archive path detected."

            inner.extractall(IMAGE_DIR)

            archive_members = inner.namelist()

    print("Nested archive integrity: VERIFIED")
    print("Nested archive SHA256:", inner_hash)
    print("Extraction completed:", IMAGE_DIR)

    # ============================================================
    # 3. DISCOVER IMAGE FILES AND FOLDER STRUCTURE
    # ============================================================

    image_files = sorted([
        p for p in IMAGE_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp",
            ".tif", ".tiff"
        }
        and "__MACOSX" not in p.parts
        and not p.name.startswith(".")
    ])

    print("\nCandidate MRI image files:", len(image_files))

    folder_counts = pd.Series([
        str(p.parent.relative_to(IMAGE_DIR))
        for p in image_files
    ]).value_counts()

    print("\nDISCOVERED IMAGE FOLDERS")

    print(folder_counts.to_string())

    folder_counts.rename(
        "image_count"
    ).to_csv(
        AUDIT_DIR / "external_folder_inventory.csv"
    )

    # ============================================================
    # 4. CLASS AND PARTITION IDENTIFICATION
    # ============================================================

    def normalize_name(value):

        return "".join(
            ch for ch in value.lower()
            if ch.isalnum()
        )

    class_aliases = {
        "glioma": "glioma",
        "gliomatumor": "glioma",
        "gliomatumour": "glioma",

        "meningioma": "meningioma",
        "meningiomatumor": "meningioma",
        "meningiomatumour": "meningioma",

        "pituitary": "pituitary",
        "pituitarytumor": "pituitary",
        "pituitarytumour": "pituitary",

        "notumor": "notumor",
        "notumour": "notumor",
        "normal": "notumor",
        "notumornormal": "notumor",
        "healthy": "notumor"
    }

    partition_aliases = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
        "testing": "test"
    }

    def identify_metadata(path):

        parts = [
            normalize_name(p)
            for p in path.relative_to(
                IMAGE_DIR
            ).parts[:-1]
        ]

        classes = {
            class_aliases[p]
            for p in parts
            if p in class_aliases
        }

        partitions = {
            partition_aliases[p]
            for p in parts
            if p in partition_aliases
        }

        class_name = (
            next(iter(classes))
            if len(classes) == 1
            else "unresolved"
        )

        partition = (
            next(iter(partitions))
            if len(partitions) == 1
            else "unresolved"
        )

        return class_name, partition

    # ============================================================
    # 5. IMAGE HASHING AND INTEGRITY VERIFICATION
    # ============================================================

    def perceptual_hash64(image):

        gray = image.convert("L").resize(
            (32, 32),
            Image.Resampling.LANCZOS
        )

        pixels = np.asarray(
            gray, dtype=np.float64
        )

        coefficients = dct(
            dct(pixels, axis=0),
            axis=1
        )

        low_frequency = coefficients[:8, :8]

        bits = (
            low_frequency >
            np.median(low_frequency)
        ).flatten()

        return "".join(
            f"{int(''.join(str(int(b)) for b in bits[i:i+4]), 2):x}"
            for i in range(0, 64, 4)
        )

    records = []
    failures = []

    for i, path in enumerate(
        image_files, start=1
    ):

        class_name, partition = (
            identify_metadata(path)
        )

        try:

            byte_hash = sha256_file(path)

            with Image.open(path) as image:

                image.verify()

            with Image.open(path) as image:

                original_mode = image.mode

                width, height = image.size

                rgb = image.convert("RGB")

                pixels = np.asarray(rgb)

                pixel_hash = hashlib.sha256(
                    pixels.tobytes()
                ).hexdigest()

                phash = perceptual_hash64(rgb)

            records.append({
                "sample_id": f"bdneuro_v7_{i:06d}",
                "source": "bdneuro_mri_v7",
                "image_path": str(
                    path.relative_to(IMAGE_DIR)
                ),
                "repository_partition": partition,
                "class_name": class_name,
                "class_index": (
                    CLASS_NAMES.index(class_name)
                    if class_name in CLASS_NAMES
                    else -1
                ),
                "width": width,
                "height": height,
                "original_mode": original_mode,
                "byte_sha256": byte_hash,
                "pixel_sha256": pixel_hash,
                "phash64": phash
            })

        except Exception as exc:

            failures.append({
                "image_path": str(path),
                "error": str(exc)
            })

        if i % 1000 == 0:

            print(
                f"Processed {i}/{len(image_files)} images",
                flush=True
            )

    manifest = pd.DataFrame(records)

    failure_df = pd.DataFrame(
        failures,
        columns=["image_path", "error"]
    )

    manifest.to_csv(
        AUDIT_DIR / "external_candidate_manifest.csv",
        index=False
    )

    failure_df.to_csv(
        AUDIT_DIR / "external_unreadable_images.csv",
        index=False
    )

    # ============================================================
    # 6. DATASET DISTRIBUTION
    # ============================================================

    distribution = pd.crosstab(
        manifest["class_name"],
        manifest["repository_partition"],
        margins=True,
        margins_name="total"
    )

    distribution.to_csv(
        AUDIT_DIR / "external_class_distribution.csv"
    )

    print("\nEXTERNAL DATASET CLASS DISTRIBUTION")

    print(distribution.to_string())

    print("\nIMAGE INTEGRITY SUMMARY")

    print("Discovered images:", len(image_files))
    print("Readable images:", len(manifest))
    print("Unreadable images:", len(failures))

    unresolved_classes = int(
        (manifest["class_name"] == "unresolved").sum()
    )

    unresolved_partitions = int(
        (
            manifest["repository_partition"]
            == "unresolved"
        ).sum()
    )

    print("Unresolved class labels:", unresolved_classes)
    print("Unresolved partitions:", unresolved_partitions)

    print("\nIMAGE DIMENSIONS")

    print(
        manifest[["width", "height"]]
        .describe()
        .round(2)
        .to_string()
    )

    # ============================================================
    # 7. INTERNAL EXACT DUPLICATE AUDIT
    # ============================================================

    duplicate_summary = {}

    for column in [
        "byte_sha256", "pixel_sha256"
    ]:

        duplicate_records = manifest[
            manifest.duplicated(
                column, keep=False
            )
        ].sort_values(column)

        duplicate_records.to_csv(
            AUDIT_DIR / f"external_duplicates_{column}.csv",
            index=False
        )

        conflicting_groups = (
            manifest.groupby(column)["class_name"]
            .nunique()
        )

        conflicting_groups = conflicting_groups[
            conflicting_groups > 1
        ]

        duplicate_summary[column] = {
            "unique_hashes": int(
                manifest[column].nunique()
            ),
            "additional_duplicate_records": int(
                len(manifest) -
                manifest[column].nunique()
            ),
            "records_in_duplicate_groups": int(
                len(duplicate_records)
            ),
            "conflicting_label_groups": int(
                len(conflicting_groups)
            )
        }

    print("\nINTERNAL EXACT DUPLICATE AUDIT")

    print(
        pd.DataFrame(
            duplicate_summary
        ).to_string()
    )

    # ============================================================
    # 8. COMPARE REPORTED AND OBSERVED DISTRIBUTIONS
    # ============================================================

    expected_distribution = pd.DataFrame(
        {
            "train": [1534, 1035, 1040, 551],
            "validation": [329, 222, 223, 118],
            "test": [328, 221, 222, 118]
        },
        index=CLASS_NAMES
    )

    observed_distribution = pd.crosstab(
        manifest["class_name"],
        manifest["repository_partition"]
    ).reindex(
        index=CLASS_NAMES,
        columns=["train", "validation", "test"],
        fill_value=0
    )

    distribution_difference = (
        observed_distribution -
        expected_distribution
    )

    distribution_matches = bool(
        (distribution_difference == 0)
        .to_numpy().all()
    )

    print("\nPUBLISHED DISTRIBUTION COMPARISON")

    print(
        "Expected distribution matched:",
        distribution_matches
    )

    if not distribution_matches:

        print("\nObserved minus expected counts:")

        print(distribution_difference.to_string())

    distribution_difference.to_csv(
        AUDIT_DIR / "published_distribution_difference.csv"
    )

    # ============================================================
    # 9. SAVE AUDIT RECORD
    # ============================================================

    audit = {
        "dataset_name": "BDNeuro-MRI",
        "dataset_version": 7,
        "doi": "10.17632/zwr4ntf94j.7",
        "outer_archive_sha256": EXPECTED_HASH,
        "nested_archive_sha256": inner_hash,
        "archive_integrity_verified": True,
        "reported_images": 5941,
        "discovered_images": len(image_files),
        "readable_images": len(manifest),
        "unreadable_images": len(failures),
        "unresolved_classes": unresolved_classes,
        "unresolved_partitions": unresolved_partitions,
        "published_distribution_matched": distribution_matches,
        "internal_duplicate_summary": duplicate_summary,
        "cross_dataset_overlap_audit_completed": False,
        "patient_level_independence_established": False,
        "external_evaluation_manifest_frozen": False,
        "model_inference_performed": False,
        "training_performed": False,
        "elapsed_seconds": time.perf_counter() - START
    }

    with open(
        AUDIT_DIR / "external_integrity_audit.json",
        "w"
    ) as f:

        json.dump(audit, f, indent=2)

    # Verify original archive remains unchanged.

    assert sha256_file(OUTER_ZIP) == EXPECTED_HASH

    # ============================================================
    # 10. FINAL REPORT
    # ============================================================

    ready = (
        len(image_files) == 5941
        and len(manifest) == 5941
        and len(failures) == 0
        and unresolved_classes == 0
        and unresolved_partitions == 0
    )

    print("\nAudit directory:", AUDIT_DIR)

    print(
        "Elapsed time:",
        round(time.perf_counter() - START, 2),
        "seconds"
    )

    print("\n" + "=" * 75)

    if ready:

        print("STEP 53B.1 PASSED")

    else:

        print("STEP 53B.1 REQUIRES REVIEW")

    print("External dataset extraction completed.")
    print("Original downloaded archive unchanged.")
    print("Candidate image manifest saved.")
    print("Cross-dataset overlap audit pending.")
    print("No model inference performed.")
    print("No training initiated.")
    print("Manuscript preparation not commenced.")
    print("=" * 75)
