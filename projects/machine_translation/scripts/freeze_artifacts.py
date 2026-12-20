"""
FREEZE THE TOKENIZER AND CORPUS
---------------------------------------------------------------

Purpose:
Preserve a verified, versioned snapshot of the finalized
English-French corpus and its corresponding tokenizer.

The snapshot records:
1. The six finalized corpus files.
2. The tokenizer JSON and configuration.
3. Vocabulary size and special-token IDs.
4. Checksums, versions, paths and creation information.

Freezing creates a reproducible snapshot and allows subsequent
integrity verification. It does not make files read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from tokenizers import Tokenizer

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "finalized"
    / "v1"
)

TOKENIZER_DIR = (
    PROJECT_ROOT
    / "model_artifacts"
    / "metadata"
    / "tokenizer_filtered_v1"
)

CORPUS_MANIFEST = CORPUS_DIR / "corpus_manifest.json"

TOKENIZER_FILE = (
    TOKENIZER_DIR / "shared_bpe_tokenizer.json"
)

TOKENIZER_CONFIG = (
    TOKENIZER_DIR / "tokenizer_config.json"
)

FREEZE_MANIFEST = (
    TOKENIZER_DIR / "freeze_manifest.json"
)


CORPUS_FILES = [
    "train.en",
    "train.fr",
    "validation.en",
    "validation.fr",
    "test.en",
    "test.fr"
]

TOKENIZER_FILES = [TOKENIZER_FILE, TOKENIZER_CONFIG]
EXPECTED_SPECIAL_TOKENS = {
    "pad": ("[PAD]", 0),
    "unk": ("[UNK]", 1),
    "bos": ("[BOS]", 2),
    "eos": ("[EOS]", 3),
}
EXPECTED_VOCAB_SIZE = 16000

# Utility functions

def sha256_file(path):
    """Calculate the SHA-256 checksum of a file"""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def get_file_metadata(path):
    """Return file size and SHA-256 checksum"""

    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path)
    }

def load_json(path):
    """Load a JSON file."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)

def package_version(package_name):
    """Return an installed package version."""
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "not-installed"


def validate_required_files():
    """Ensure all required artifacts exists."""

    required_files = [
        CORPUS_MANIFEST,
        *[CORPUS_DIR / name for name in CORPUS_FILES],
        *TOKENIZER_FILES,
    ]

    missing = [
        path for path in required_files
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing required artifacts:\n"
            + "\n".join(str(path) for path in missing)
        )

# Corpus validation
def inspect_corpus() -> dict:
    """Validate bilingual corpus files and collect metadata."""

    corpus_metadata = {}

    for split in ("train", "validation", "test"):

        source = CORPUS_DIR / f"{split}.en"
        target = CORPUS_DIR / f"{split}.fr"

        with source.open("r", encoding="utf-8") as file:
            source_count = sum(1 for _ in file)

        with target.open("r", encoding="utf-8") as file:
            target_count = sum(1 for _ in file)

        if source_count != target_count:
            raise ValueError(
                f"{split}: English/French line counts differ: "
                f"{source_count} != {target_count}"
            )

        corpus_metadata[split] = {
            "source_language": "en",
            "target_language": "fr",
            "sentence_pairs": source_count,
        }

    return corpus_metadata


# Verify the tokenizer configuration
def validate_tokenizer_config(
    tokenizer_metadata: dict,
    tokenizer_config: dict,
) -> None:
    """Validate configuration against the actual tokenizer."""

    configured_vocab_size = tokenizer_config.get(
        "vocab_size"
    )

    if configured_vocab_size is not None:
        if configured_vocab_size != tokenizer_metadata["vocabulary_size"]:
            raise ValueError(
                "Tokenizer vocabulary size mismatch: "
                f"config={configured_vocab_size}, "
                f"actual={tokenizer_metadata['vocabulary_size']}"
            )




# Tokenizer validation
def inspect_tokenizer() -> dict:
    """Inspect the actual tokenizer rather than trusting config."""

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

    vocabulary_size = tokenizer.get_vocab_size(
        with_added_tokens=True
    )

    if vocabulary_size != EXPECTED_VOCAB_SIZE:
        raise ValueError(
            f"Expected vocabulary size "
            f"{EXPECTED_VOCAB_SIZE}, got {vocabulary_size}"
        )

    actual_special_tokens = {}

    for name, (token, expected_id) in EXPECTED_SPECIAL_TOKENS.items():

        actual_id = tokenizer.token_to_id(token)

        if actual_id is None:
            raise ValueError(
                f"Missing special token: {token}"
            )

        if actual_id != expected_id:
            raise ValueError(
                f"{token}: expected ID {expected_id}, "
                f"got {actual_id}"
            )

        actual_special_tokens[name] = {
            "token": token,
            "id": actual_id,
        }

    return {
        "type": "Shared ByteLevel BPE",
        "vocabulary_size": vocabulary_size,
        "special_tokens": actual_special_tokens,
    }


# Build reproducibility manifest
def create_freeze_manifest() -> dict:

    validate_required_files()

    corpus_manifest = load_json(CORPUS_MANIFEST)
    tokenizer_config = load_json(TOKENIZER_CONFIG)

    provenance_verified = verify_tokenizer_training_provenance(
        tokenizer_config
    )
    corpus_metadata = inspect_corpus()
    tokenizer_metadata = inspect_tokenizer()

    corpus_metadata = inspect_corpus()
    tokenizer_metadata = inspect_tokenizer()

    validate_tokenizer_config(
        tokenizer_metadata,
        tokenizer_config,
    )

    # corpus_checksums = {
    #     filename: get_file_metadata(
    #         CORPUS_DIR / filename
    #     )
    #     for filename in CORPUS_FILES
    # }

    corpus_checksums = {
        filename: get_file_metadata(
            CORPUS_DIR / filename
        )
        for filename in [
            *CORPUS_FILES,
            "corpus_manifest.json",
        ]
    }

    tokenizer_checksums = {
        path.name: get_file_metadata(path)
        for path in TOKENIZER_FILES
    }

    manifest = {
        "freeze_version": "1.0",
        "experiment": "english_french_machine_translation",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "project": {
            "name": "machine_translation",
            "language_pair": "en-fr",
            "project_root": str(PROJECT_ROOT),
        },

        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "tokenizers_version": package_version(
                "tokenizers"
            ),
        },

        "corpus": {
            "version": "v1",
            "path": str(
                CORPUS_DIR.relative_to(PROJECT_ROOT)
            ),
            "manifest": corpus_manifest,
            "statistics": corpus_metadata,
            "checksums": corpus_checksums,
        },

        "tokenizer": {
            "version": "tokenizer_filtered_v1",
            "path": str(
                TOKENIZER_DIR.relative_to(PROJECT_ROOT)
            ),
            "configuration": tokenizer_config,
            "verified_metadata": tokenizer_metadata,
            "checksums": tokenizer_checksums,
        },

        # "reproducibility": {
        #     "corpus_version": "v1",
        #     "tokenizer_version": "tokenizer_filtered_v1",
        #     "training_data_only": True,
        #     "validation_used_for_tokenizer_training": False,
        #     "test_used_for_tokenizer_training": False,
        #     "hash_algorithm": "SHA-256",
        # },

        "reproducibility": {
            "corpus_version": "v1",
            "tokenizer_version": "tokenizer_filtered_v1",
            "required_tokenizer_training_splits": ["train"],
            "validation_used_for_tokenizer_training": False,
            "test_used_for_tokenizer_training": False,
            "training_data_provenance_verified": provenance_verified,
            "hash_algorithm": "SHA-256",
        },
    }

    return manifest

def verify_tokenizer_training_provenance(
    tokenizer_config: dict,
) -> bool:
    """Verify that tokenizer training files match the finalized corpus."""

    training_data = tokenizer_config.get("training_data")

    if not training_data:
        raise ValueError(
            "Tokenizer configuration does not contain training_data metadata."
        )

    if training_data.get("training_splits") != ["train"]:
        raise ValueError(
            "Tokenizer must be trained exclusively on the training split."
        )

    source_path = CORPUS_DIR / "train.en"
    target_path = CORPUS_DIR / "train.fr"

    source_hash = sha256_file(source_path)
    target_hash = sha256_file(target_path)

    if source_hash != training_data["source_sha256"]:
        raise ValueError(
            "English tokenizer training-data checksum mismatch."
        )

    if target_hash != training_data["target_sha256"]:
        raise ValueError(
            "French tokenizer training-data checksum mismatch."
        )

    print("[OK] Tokenizer training-data provenance verified.")

    return True


# Save manifest
def save_manifest(manifest: dict) -> None:

    temporary_file = FREEZE_MANIFEST.with_name(
        FREEZE_MANIFEST.name + ".tmp"
    )

    with temporary_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False,
        )

        file.write("\n")

    temporary_file.replace(FREEZE_MANIFEST)

    print("\nFreeze manifest saved:")
    print(FREEZE_MANIFEST)


# Freeze frozon artifacts
def verify_frozen_artifacts() -> bool:

    if not FREEZE_MANIFEST.is_file():
        raise FileNotFoundError(
            "Freeze manifest does not exist. "
            "Run without --verify first."
        )

    saved_manifest = load_json(FREEZE_MANIFEST)

    current_manifest = create_freeze_manifest()

    saved_files = {}

    saved_files.update(
        saved_manifest["corpus"]["checksums"]
    )

    saved_files.update(
        saved_manifest["tokenizer"]["checksums"]
    )

    current_files = {}

    current_files.update(
        current_manifest["corpus"]["checksums"]
    )

    current_files.update(
        current_manifest["tokenizer"]["checksums"]
    )

    print("\nVerifying frozen artifacts...\n")

    all_valid = True

    for filename, saved_metadata in saved_files.items():

        current_metadata = current_files.get(filename)

        if current_metadata is None:
            print(f"[MISSING] {filename}")
            all_valid = False
            continue

        if saved_metadata["sha256"] == current_metadata["sha256"]:
            print(f"[OK] {filename}")
        else:
            print(f"[MODIFIED] {filename}")
            all_valid = False

    if all_valid:
        print("\nAll frozen artifacts passed verification.")
    else:
        print("\nArtifact verification FAILED.")

    return all_valid


# Main
def main():

    parser = argparse.ArgumentParser(
        description="Freeze and verify NMT artifacts."
    )

    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify artifacts against an existing freeze manifest.",
    )

    args = parser.parse_args()

    if args.verify:

        success = verify_frozen_artifacts()

        if not success:
            sys.exit(1)

    else:

        print("Freezing corpus and tokenizer artifacts...")

        manifest = create_freeze_manifest()

        save_manifest(manifest)

        print("\nTokenizer metadata:")
        print(
            json.dumps(
                manifest["tokenizer"]["verified_metadata"],
                indent=4,
            )
        )

        print("\nCorpus statistics:")
        print(
            json.dumps(
                manifest["corpus"]["statistics"],
                indent=4,
            )
        )

        print("\nArtifact freezing completed successfully.")


if __name__ == "__main__":
    main()
