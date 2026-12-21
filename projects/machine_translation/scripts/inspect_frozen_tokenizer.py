from pathlib import Path
import unicodedata

from transformer_nmt.data.tokenizer import (
    load_tokenizer,
    get_special_token_ids,
    encode_text,
    encode_batch,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "model_artifacts"
    / "metadata"
    / "tokenizer_filtered_v1"
    / "shared_bpe_tokenizer.json"
)


def main():

    tokenizer = load_tokenizer(
        TOKENIZER_PATH
    )

    special_ids = get_special_token_ids(
        tokenizer
    )

    print("\n1. TOKENIZER INFORMATION")
    print("------------------------")

    print("Vocabulary:", tokenizer.get_vocab_size())

    print("Special tokens:", special_ids)

    # ------------------------------------------------
    # English example
    # ------------------------------------------------

    english = "Machine learning is transforming the world."

    english_result = encode_text(
        tokenizer,
        english,
        add_bos=False,
        add_eos=True,
    )

    english_ids = english_result["input_ids"]

    english_decoded = tokenizer.decode(
        english_ids,
        skip_special_tokens=True,
    )

    print("\n2. ENGLISH TOKENIZATION")
    print("-----------------------")

    print("Text:", english)

    print("Token IDs:", english_ids)

    print("Length:", english_result["length"])

    print("Decoded:", english_decoded)

    assert (
        unicodedata.normalize("NFC", english)
        ==
        unicodedata.normalize("NFC", english_decoded)
    )

    # ------------------------------------------------
    # French example
    # ------------------------------------------------

    french = "L'apprentissage automatique est passionnant."

    french_result = encode_text(
        tokenizer,
        french,
        add_bos=False,
        add_eos=True,
    )

    french_ids = french_result["input_ids"]

    french_decoded = tokenizer.decode(
        french_ids,
        skip_special_tokens=True,
    )

    print("\n3. FRENCH TOKENIZATION")
    print("----------------------")

    print("Text:", french)

    print("Token IDs:", french_ids)

    print("Length:", french_result["length"])

    print("Decoded:", french_decoded)

    assert (
        unicodedata.normalize("NFC", french)
        ==
        unicodedata.normalize("NFC", french_decoded)
    )

    # ------------------------------------------------
    # Unicode and accents
    # ------------------------------------------------

    unicode_examples = [
        "École française.",
        "Ça va très bien.",
        "Français, déjà, Noël.",
        "Où êtes-vous ?",
    ]

    print("\n4. FRENCH UNICODE TEST")
    print("---------------------")

    for sentence in unicode_examples:

        result = encode_text(
            tokenizer,
            sentence,
        )

        decoded = tokenizer.decode(
            result["input_ids"],
        )

        assert (
            unicodedata.normalize("NFC", sentence)
            ==
            unicodedata.normalize("NFC", decoded)
        )

        print("PASS:", sentence)

    # ------------------------------------------------
    # Batch encoding
    # ------------------------------------------------

    sentences = [
        "Hello world.",
        "Bonjour tout le monde.",
        "How are you?",
        "Comment allez-vous ?",
    ]

    batch = encode_batch(
        tokenizer,
        sentences,
        add_bos=True,
        add_eos=True,
        padding=True,
    )

    print("\n5. BATCH ENCODING")
    print("-----------------")

    print("Number of examples:", len(sentences))

    print("Batch shape:")

    print(
        len(batch["input_ids"]),
        len(batch["input_ids"][0]),
    )

    for index, (ids, mask, length) in enumerate(
        zip(
            batch["input_ids"],
            batch["attention_mask"],
            batch["lengths"],
        )
    ):

        assert ids[0] == special_ids["bos"]

        assert ids[length - 1] == special_ids["eos"]

        assert sum(mask) == length

        print(
            f"Example {index}: "
            f"length={length}, "
            f"padding={len(ids) - length}"
        )

    print("\nAll tokenizer checks passed.")


if __name__ == "__main__":
    main()
