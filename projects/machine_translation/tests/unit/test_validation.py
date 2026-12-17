# Test data validation
import pytest

from transformer_nmt.data.validation import (
    validate_parallel_files
)


def test_validate_aligned_files(tmp_path):

    en_file = tmp_path / "sample.en"
    fr_file = tmp_path / "sample.fr"

    en_file.write_text("Hello.\nGood morning.\n", encoding="utf-8")
    fr_file.write_text("Bonjour.\nBonjour.\n", encoding="utf-8")

    result = validate_parallel_files(en_file, fr_file)

    assert result["english_lines"] == 2
    assert result["french_lines"] == 2
    assert result["aligned"] is True


def test_validate_unaligned_files(tmp_path):

    en_file = tmp_path / "sample.en"
    fr_file = tmp_path / "sample.fr"

    en_file.write_text("Hello.\nGood morning.\n", encoding="utf-8")
    fr_file.write_text("Bonjour.\n", encoding="utf-8")

    result = validate_parallel_files(en_file, fr_file)

    assert result["aligned"] is False


def test_missing_file_raises_error(tmp_path):

    with pytest.raises(FileNotFoundError):
        validate_parallel_files(
            tmp_path / "missing.en",
            tmp_path / "missing.fr"
        )
