"""
Artifact verification utilities.

Responsibilities:
1. Load the frozen artifact manifest.
2. Verify SHA-256 checksums.
3. Verify tokenizer configuration.
4. Verify tokenizer vocabulary size.
5. Verify special-token IDs.
6. Verify tokenizer training-data provenance.

This module does not modify frozen artifacts.
"""

import hashlib
import json

from pathlib import Path


class ArtifactVerificationError(RuntimeError):
    """Raised when a frozen artifact fails verification."""


def calculate_sha256(file_path: Path) -> str:
    """
    Calculate a file's SHA-256 checksum.

    Files are read in chunks to avoid loading large
    corpus files entirely into memory.
    """

    digest = hashlib.sha256()

    with file_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(file_path: Path) -> dict:
    """Load a JSON file."""

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    with file_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def verify_checksum(
    project_root: Path,
    relative_path: str,
    expected_sha256: str,
) -> dict:
    """
    Verify an artifact against its recorded SHA-256 hash.
    """

    project_root = project_root.resolve()

    file_path = (
        project_root / relative_path
    ).resolve()

    # Prevent paths outside the project root.
    if not file_path.is_relative_to(project_root):
        raise ArtifactVerificationError(
            f"Artifact path escapes project root: {relative_path}"
        )

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Missing artifact: {file_path}"
        )

    actual_sha256 = calculate_sha256(file_path)

    if actual_sha256 != expected_sha256:
        raise ArtifactVerificationError(
            f"Checksum mismatch: {relative_path}\n"
            f"Expected: {expected_sha256}\n"
            f"Actual:   {actual_sha256}"
        )

    return {
        "file": relative_path,
        "status": "verified",
        "sha256": actual_sha256,
    }


def verify_frozen_artifacts(
    project_root,
    manifest_path=None,
):
    """
    Verify frozen corpus and tokenizer artifacts.

    Returns a verification report.
    """

    project_root = Path(project_root).resolve()

    if manifest_path is None:

        manifest_path = (
            project_root
            / "model_artifacts"
            / "metadata"
            / "tokenizer_filtered_v1"
            / "freeze_manifest.json"
        )

    else:
        manifest_path = Path(manifest_path)

        if not manifest_path.is_absolute():
            manifest_path = project_root / manifest_path

    manifest = load_json(manifest_path)

    if manifest.get("freeze_version") != "1.0":
        raise ArtifactVerificationError(
            "Unsupported freeze manifest version."
        )

    if not manifest.get(
        "reproducibility",
        {},
    ).get("training_data_provenance_verified"):

        raise ArtifactVerificationError(
            "Tokenizer training-data provenance "
            "was not verified."
        )

    report = {
        "manifest": str(manifest_path),
        "verified_files": [],
        "corpus_version": manifest["corpus"]["version"],
        "tokenizer_version": manifest["tokenizer"]["version"],
    }

    # --------------------------------------------------
    # Verify corpus files
    # --------------------------------------------------

    for name, metadata in manifest["corpus"]["checksums"].items():

        result = verify_checksum(
            project_root,
            metadata["path"],
            metadata["sha256"],
        )

        report["verified_files"].append(result)

    # --------------------------------------------------
    # Verify tokenizer files
    # --------------------------------------------------

    for name, metadata in manifest["tokenizer"]["checksums"].items():

        result = verify_checksum(
            project_root,
            metadata["path"],
            metadata["sha256"],
        )

        report["verified_files"].append(result)

    # --------------------------------------------------
    # Verify tokenizer configuration
    # --------------------------------------------------

    tokenizer_config_path = (
        project_root
        / manifest["tokenizer"]["path"]
        / "tokenizer_config.json"
    )

    config = load_json(tokenizer_config_path)

    expected_special_tokens = {
        "pad": 0,
        "unk": 1,
        "bos": 2,
        "eos": 3,
    }

    if config.get("vocab_size") != 16000:
        raise ArtifactVerificationError(
            "Unexpected tokenizer vocabulary size."
        )

    if config.get("special_tokens") != expected_special_tokens:
        raise ArtifactVerificationError(
            "Special-token IDs do not match the frozen configuration."
        )

    training_data = config.get("training_data", {})

    if training_data.get("training_splits") != ["train"]:
        raise ArtifactVerificationError(
            "Tokenizer must be trained using the training split only."
        )

    report["vocabulary_size"] = config["vocab_size"]

    report["special_tokens"] = config["special_tokens"]

    report["status"] = "verified"

    return report
