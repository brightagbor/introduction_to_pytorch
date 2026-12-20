
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import os


PROJECT_ROOT = Path.cwd()

INPUTS = {
    "train.en": Path("reports/data_quality/filtered_train.en"),
    "train.fr": Path("reports/data_quality/filtered_train.fr"),

    "validation.en": Path(
        "data/raw/opus-100-corpus/opus.en-fr-dev.en"
    ),
    "validation.fr": Path(
        "data/raw/opus-100-corpus/opus.en-fr-dev.fr"
    ),

    "test.en": Path(
        "data/raw/opus-100-corpus/opus.en-fr-test.en"
    ),
    "test.fr": Path(
        "data/raw/opus-100-corpus/opus.en-fr-test.fr"
    ),
}

REVIEW_FILE = Path(
    "reports/data_quality/review_candidates_reviewed.csv"
)

OUTPUT_DIR = Path("data/processed/finalized/v1")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as file:
        return sum(1 for _ in file)


def validate_review_decisions(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Reviewed candidates file not found: {path}"
        )

    counts = Counter()
    train_rows = 0

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "split",
            "review_status",
            "review_decision",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Review CSV is missing columns: {sorted(missing)}"
            )

        for row in reader:
            split = (row["split"] or "").strip().lower()

            if split != "train":
                continue

            train_rows += 1

            status = (
                row["review_status"] or ""
            ).strip().upper()

            decision = (
                row["review_decision"] or ""
            ).strip().upper()

            counts[(status, decision)] += 1

            if status != "REJECTED" or decision != "REJECT":
                raise ValueError(
                    "Training review is not complete. "
                    f"Found status={status!r}, "
                    f"decision={decision!r}."
                )

    if train_rows == 0:
        raise ValueError(
            "No training review candidates were found."
        )

    return {
        "training_candidates": train_rows,
        "decisions": {
            f"{status}/{decision}": count
            for (status, decision), count in counts.items()
        },
    }


def validate_inputs() -> dict:
    for name, path in INPUTS.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Required input does not exist: {path}"
            )

    review_summary = validate_review_decisions(REVIEW_FILE)

    line_counts = {
        name: count_lines(path)
        for name, path in INPUTS.items()
    }

    pairs = [
        ("train.en", "train.fr"),
        ("validation.en", "validation.fr"),
        ("test.en", "test.fr"),
    ]

    for source, target in pairs:
        source_count = line_counts[source]
        target_count = line_counts[target]

        print(
            f"{source}/{target}: "
            f"{source_count:,} / {target_count:,} lines"
        )

        if source_count == 0 or target_count == 0:
            raise ValueError(
                f"Empty corpus file detected: {source}, {target}"
            )

        if source_count != target_count:
            raise ValueError(
                f"Parallel alignment failure: "
                f"{source} has {source_count} lines, "
                f"{target} has {target_count} lines."
            )

    return {
        "line_counts": line_counts,
        "review": review_summary,
    }


def build_corpus(overwrite: bool = False) -> None:
    destination = PROJECT_ROOT / OUTPUT_DIR
    parent = destination.parent

    print("\nValidating input files...")
    validation = validate_inputs()

    print("\nReview decision verification:")
    print(
        json.dumps(
            validation["review"],
            indent=4,
            ensure_ascii=False,
        )
    )

    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"{destination} already exists. "
            "Refusing to overwrite it. "
            "Inspect the existing corpus first."
        )

    parent.mkdir(parents=True, exist_ok=True)

    staging = Path(
        tempfile.mkdtemp(
            prefix=".v1_staging_",
            dir=parent,
        )
    )

    try:
        print("\nCopying finalized corpus files...")

        for name, source in INPUTS.items():
            target = staging / name
            shutil.copy2(source, target)
            print(f"Copied: {source} -> {target}")

        # Verify copied files against their sources.
        for name, source in INPUTS.items():
            copied = staging / name

            if sha256_file(source) != sha256_file(copied):
                raise RuntimeError(
                    f"Checksum mismatch after copying {name}"
                )

        # Verify alignment again in the staging directory.
        final_counts = {
            name: count_lines(staging / name)
            for name in INPUTS
        }

        for source, target in [
            ("train.en", "train.fr"),
            ("validation.en", "validation.fr"),
            ("test.en", "test.fr"),
        ]:
            if final_counts[source] != final_counts[target]:
                raise RuntimeError(
                    f"Staging alignment failure: {source}/{target}"
                )

        manifest = {
            "corpus_version": "v1",
            "language_pair": "en-fr",
            "dataset": "OPUS-100",
            "training_policy": (
                "Use filtered training pairs only. "
                "No training review candidates are included."
            ),
            "validation_policy": (
                "Use original OPUS-100 development files unchanged."
            ),
            "test_policy": (
                "Use original OPUS-100 test files unchanged."
            ),
            "review_summary": validation["review"],
            "files": {},
        }

        for name, source in INPUTS.items():
            copied = staging / name

            manifest["files"][name] = {
                "original_source": str(source),
                "line_count": final_counts[name],
                "size_bytes": copied.stat().st_size,
                "sha256": sha256_file(copied),
            }

        manifest_path = staging / "corpus_manifest.json"

        with manifest_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                manifest,
                file,
                indent=4,
                ensure_ascii=False,
            )

        # Install the completed directory.
        if destination.exists():
            if not overwrite:
                raise FileExistsError(destination)

            backup = destination.with_name("v1_backup")

            if backup.exists():
                raise FileExistsError(
                    f"Backup already exists: {backup}. "
                    "Refusing to overwrite it."
                )

            destination.rename(backup)

        staging.rename(destination)

        print("\n" + "=" * 65)
        print("FINALIZED CORPUS CREATED SUCCESSFULLY")
        print("=" * 65)

        for name, count in final_counts.items():
            print(f"{name:20s}: {count:,} lines")

        print(f"\nOutput directory: {destination}")
        print(f"Manifest: {destination / 'corpus_manifest.json'}")

    except Exception:
        if staging.exists():
            shutil.rmtree(staging)

        raise


def main():
    parser = argparse.ArgumentParser(
        description="Finalize the OPUS-100 English-French corpus."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing v1 directory, preserving it as v1_backup.",
    )

    args = parser.parse_args()

    build_corpus(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
