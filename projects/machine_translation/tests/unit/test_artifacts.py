import hashlib
import json

import pytest

from transformer_nmt.data.artifacts import (
    calculate_sha256,
    verify_checksum,
    ArtifactVerificationError,
)


def test_sha256_calculation(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "machine translation",
        encoding="utf-8",
    )

    expected = hashlib.sha256(
        b"machine translation"
    ).hexdigest()

    assert calculate_sha256(file_path) == expected


def test_checksum_verification(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "hello",
        encoding="utf-8",
    )

    expected = hashlib.sha256(
        b"hello"
    ).hexdigest()

    result = verify_checksum(
        tmp_path,
        "sample.txt",
        expected,
    )

    assert result["status"] == "verified"


def test_checksum_mismatch(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "hello",
        encoding="utf-8",
    )

    with pytest.raises(ArtifactVerificationError):

        verify_checksum(
            tmp_path,
            "sample.txt",
            "incorrect_hash",
        )


def test_missing_artifact(tmp_path):

    with pytest.raises(FileNotFoundError):

        verify_checksum(
            tmp_path,
            "missing.txt",
            "some_hash",
        )


def test_path_traversal_rejected(tmp_path):

    outside_file = tmp_path.parent / "outside.txt"

    outside_file.write_text("outside")

    with pytest.raises(ArtifactVerificationError):

        verify_checksum(
            tmp_path,
            "../outside.txt",
            "some_hash",
        )
