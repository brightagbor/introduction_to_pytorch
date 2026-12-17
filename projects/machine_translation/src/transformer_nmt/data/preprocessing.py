import unicodedata


def normalize_text(text):
    """
    Apply Unicode NFC normalization.
    """
    return unicodedata.normalize("NFC", text)

def clean_sentence(text):
    """
    Remove leading and trailing whitespace and
    normalise Unicode.
    """

    return normalize_text(text).strip()