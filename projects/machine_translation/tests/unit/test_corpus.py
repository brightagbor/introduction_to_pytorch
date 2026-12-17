# test teh corpus reader
# these test checks:
#   Correct ssentence-pair reading.
#   Detection of unequal file lengths
#   Exclusion of blank sentences fom tokenizer training.

import pytest

from transformer_nmt.data.corpus import (
    read_parallel_corpus, parallel_corpus_iterator
)

def test_read_parallel_corpus(tmp_path):

    en_file = tmp_path / "sample.en"
    fr_file = tmp_path / "sample.fr"

    en_file.write_text(
        "Hello.\nGood morning.\n",
        encoding="utf-8"
    )

    fr_file.write_text(
        "Bonjour.\nBonjour.\n",
        encoding="utf-8"
    )

    pairs = list(
        read_parallel_corpus(en_file, fr_file)
    )

    assert len(pairs) == 2
    assert pairs[0] == (1, "Hello.", "Bonjour.")
    assert pairs[1] == (2, "Good morning.", "Bonjour.")


def test_parallel_files_with_different_lengths(tmp_path):

    en_file = tmp_path / "sample.en"
    fr_file = tmp_path / "sample.fr"

    en_file.write_text("Hello.\nGood morning.\n", encoding="utf-8")
    fr_file.write_text("Bonjour.\n", encoding="utf-8")

    with pytest.raises(ValueError, match="alignment error"):
        list(read_parallel_corpus(en_file, fr_file))

def test_parallel_corpus_iterator(tmp_path):

    en_file = tmp_path / "sample.en"
    fr_file = tmp_path / "sample.fr"

    en_file.write_text("Hello.\n\n", encoding="utf-8")
    fr_file.write_text("Bonjour.\nSalut.\n", encoding="utf-8")

    sentences = list(
        parallel_corpus_iterator(en_file, fr_file)
    )

    assert sentences == [
        "Hello.",
        "Bonjour.",
        "Salut."
    ]
