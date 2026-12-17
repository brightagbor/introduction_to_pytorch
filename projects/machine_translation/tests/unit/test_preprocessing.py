# test preprocessing

import unicodedata

from transformer_nmt.data.preprocessing import (
    normalize_text,
    clean_sentence
)


def test_unicode_nfc_normalization():

    text = "cafe\u0301"

    result = normalize_text(text)

    assert result == unicodedata.normalize("NFC", text)


def test_clean_sentence():

    text = "  Bonjour le monde.  "

    result = clean_sentence(text)

    assert result == "Bonjour le monde."


def test_clean_sentence_preserves_accents():

    text = "Éléphant, français et Noël."

    result = clean_sentence(text)

    assert result == text
