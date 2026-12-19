
"""
Tokenizer utilities for the Transformer Neural Machine Translation project.

Features:
1. Consistent special-token management.
2. Vocabulary inspection.
3. ByteLevel BPE tokenizer creation and training.
4. Single and batch encoding.
5. Dynamic padding and truncation.
6. Attention-mask generation.
7. Optional BOS/EOS insertion.
8. Robust tokenizer saving and loading.
"""

from pathlib import Path
from typing import Iterable, Optional, Sequence

from tokenizers import (
    Tokenizer,
    models,
    trainers,
    decoders,
    normalizers,
)

from tokenizers.pre_tokenizers import ByteLevel


# ============================================================
# 1. SPECIAL TOKEN CONFIGURATION
# ============================================================

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
]

SPECIAL_TOKEN_MAP = {
    "pad": "[PAD]",
    "unk": "[UNK]",
    "bos": "[BOS]",
    "eos": "[EOS]",
}


# ============================================================
# 2. CREATE BPE TOKENIZER
# ============================================================

def create_bpe_tokenizer(
    vocab_size: int = 16000,
    min_frequency: int = 2,
    special_tokens: Optional[Sequence[str]] = None,
    add_prefix_space: bool = False,
):
    """
    Create a shared ByteLevel BPE tokenizer.

    Args:
        vocab_size: Maximum target vocabulary size.
        min_frequency: Minimum frequency for BPE merges.
        special_tokens: Ordered list of special tokens.
        add_prefix_space: Whether to add a leading space
                          during pre-tokenization.

    Returns:
        tokenizer: Untrained Tokenizer instance.
        trainer: BPE trainer.
    """

    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool):
        raise TypeError("vocab_size must be an integer.")

    if vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError(
            "Vocabulary size must exceed the number "
            "of special tokens."
        )

    if not isinstance(min_frequency, int) or isinstance(min_frequency, bool):
        raise TypeError("min_frequency must be an integer.")

    if min_frequency < 1:
        raise ValueError("min_frequency must be >= 1.")

    if not isinstance(add_prefix_space, bool):
        raise TypeError("add_prefix_space must be a boolean.")

    if special_tokens is None:
        special_tokens = SPECIAL_TOKENS.copy()

    else:
        special_tokens = list(special_tokens)

    if len(special_tokens) != len(set(special_tokens)):
        raise ValueError("Special tokens must be unique.")

    if special_tokens != SPECIAL_TOKENS:
        raise ValueError(
            f"Expected special tokens in this order: "
            f"{SPECIAL_TOKENS}"
        )

    # Initialise BPE model
    tokenizer = Tokenizer(
        models.BPE(
            unk_token="[UNK]"
        )
    )

    # Unicode normalization
    tokenizer.normalizer = normalizers.NFC()

    # Byte-level pre-tokenization
    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=add_prefix_space
    )

    # Byte-level decoding
    tokenizer.decoder = decoders.ByteLevel()

    # Configure BPE trainer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    return tokenizer, trainer


# ============================================================
# 3. TRAIN BPE TOKENIZER
# ============================================================

def train_bpe_tokenizer(
    tokenizer: Tokenizer,
    trainer,
    corpus_iterator: Iterable[str],
):
    """
    Train BPE using an iterable of training sentences.

    The corpus iterator may contain sentences from
    multiple languages for a shared vocabulary.
    """

    if not isinstance(corpus_iterator, Iterable):
        raise TypeError(
            "corpus_iterator must be iterable."
        )

    tokenizer.train_from_iterator(
        corpus_iterator,
        trainer=trainer,
    )

    return tokenizer


# ============================================================
# 4. SPECIAL TOKEN INSPECTION
# ============================================================

def get_special_token_ids(tokenizer: Tokenizer) -> dict:
    """
    Retrieve special-token IDs.

    Returns:
        {
            "pad": 0,
            "unk": 1,
            "bos": 2,
            "eos": 3
        }
    """

    special_ids = {}

    for name, token in SPECIAL_TOKEN_MAP.items():

        token_id = tokenizer.token_to_id(token)

        if token_id is None:
            raise ValueError(
                f"Required special token {token} "
                "is missing from the tokenizer vocabulary."
            )

        special_ids[name] = token_id

    return special_ids


# ============================================================
# 5. VOCABULARY INSPECTION
# ============================================================

def get_vocabulary(tokenizer: Tokenizer) -> dict:
    """
    Retrieve the complete vocabulary.

    Returns:
        Dictionary mapping tokens to their IDs.
    """

    return tokenizer.get_vocab()


def get_vocabulary_size(tokenizer: Tokenizer) -> int:
    """Return the tokenizer vocabulary size."""

    return tokenizer.get_vocab_size()


def inspect_vocabulary(
    tokenizer: Tokenizer,
    sample_size: int = 20,
) -> dict:
    """
    Inspect tokenizer vocabulary.

    Args:
        tokenizer: Trained tokenizer.
        sample_size: Number of vocabulary entries to display.

    Returns:
        Dictionary containing vocabulary information.
    """

    if not isinstance(sample_size, int) or isinstance(sample_size, bool):
        raise TypeError("sample_size must be an integer.")

    if sample_size < 0:
        raise ValueError("sample_size cannot be negative.")

    vocabulary = tokenizer.get_vocab()

    # Sort by token ID
    sorted_vocabulary = sorted(
        vocabulary.items(),
        key=lambda item: item[1],
    )

    return {
        "vocab_size": tokenizer.get_vocab_size(),
        "special_token_ids": get_special_token_ids(tokenizer),
        "sample_tokens": sorted_vocabulary[:sample_size],
        "all_tokens": sorted_vocabulary,
    }


# ============================================================
# 6. SINGLE SENTENCE ENCODING
# ============================================================

def encode_text(
    tokenizer: Tokenizer,
    text: str,
    add_bos: bool = False,
    add_eos: bool = False,
    max_length: Optional[int] = None,
):
    """
    Encode an individual sentence.

    Returns:
        input_ids
        length
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    result = encode_batch(
        tokenizer=tokenizer,
        texts=[text],
        add_bos=add_bos,
        add_eos=add_eos,
        padding=False,
        max_length=max_length,
    )

    return {
        "input_ids": result["input_ids"][0],
        "length": result["lengths"][0],
    }


# ============================================================
# 7. BATCH ENCODING, PADDING AND TRUNCATION
# ============================================================

def encode_batch(
    tokenizer: Tokenizer,
    texts: Sequence[str],
    add_bos: bool = False,
    add_eos: bool = False,
    padding: bool = True,
    max_length: Optional[int] = None,
):
    """
    Encode a batch of sentences with optional BOS/EOS,
    padding, truncation and attention-mask generation.

    Padding is performed on the right.

    Args:
        tokenizer: Trained tokenizer.
        texts: List or tuple of input sentences.
        add_bos: Whether to prepend BOS.
        add_eos: Whether to append EOS.
        padding: Whether to pad sequences.
        max_length: Maximum sequence length.

    Returns:
        Dictionary containing:

            input_ids:
                Encoded and optionally padded sequences.

            attention_mask:
                1 for valid tokens, 0 for padding.

            lengths:
                Sequence lengths before padding.
    """

    # --------------------------------------------------------
    # 1. Validate inputs
    # --------------------------------------------------------

    if not isinstance(texts, (list, tuple)):
        raise TypeError(
            "texts must be a list or tuple of strings."
        )

    if len(texts) == 0:
        raise ValueError(
            "Input batch cannot be empty."
        )

    if any(not isinstance(text, str) for text in texts):
        raise TypeError(
            "Every batch item must be a string."
        )

    if not isinstance(add_bos, bool):
        raise TypeError("add_bos must be a boolean.")

    if not isinstance(add_eos, bool):
        raise TypeError("add_eos must be a boolean.")

    if not isinstance(padding, bool):
        raise TypeError("padding must be a boolean.")

    if max_length is not None:

        if not isinstance(max_length, int) or isinstance(max_length, bool):
            raise TypeError(
                "max_length must be an integer or None."
            )

        if max_length <= 0:
            raise ValueError(
                "max_length must be greater than zero."
            )

    if add_bos and add_eos:
        if max_length is not None and max_length < 2:
            raise ValueError(
                "max_length must be at least 2 "
                "when both BOS and EOS are enabled."
            )

    # --------------------------------------------------------
    # 2. Retrieve special-token IDs
    # --------------------------------------------------------

    special_ids = get_special_token_ids(tokenizer)

    pad_id = special_ids["pad"]
    bos_id = special_ids["bos"]
    eos_id = special_ids["eos"]

    # --------------------------------------------------------
    # 3. Encode individual sentences
    # --------------------------------------------------------

    input_ids = []

    for text in texts:

        ids = tokenizer.encode(
            text,
            add_special_tokens=False,
        ).ids

        # Insert BOS
        if add_bos:
            ids = [bos_id] + ids

        # Insert EOS
        if add_eos:
            ids = ids + [eos_id]

        # ----------------------------------------------------
        # 4. Truncation
        # ----------------------------------------------------

        if max_length is not None and len(ids) > max_length:

            if add_bos and add_eos:

                # Preserve BOS and EOS
                ids = ids[:max_length]
                ids[-1] = eos_id

            elif add_bos:

                ids = ids[:max_length]

            elif add_eos:

                ids = ids[:max_length]
                ids[-1] = eos_id

            else:

                ids = ids[:max_length]

        input_ids.append(ids)

    # --------------------------------------------------------
    # 5. Record lengths before padding
    # --------------------------------------------------------

    lengths = [
        len(ids)
        for ids in input_ids
    ]

    # --------------------------------------------------------
    # 6. Padding and attention-mask generation
    # --------------------------------------------------------

    if padding:

        if max_length is not None:
            target_length = max_length

        else:
            target_length = max(lengths)

        padded_ids = []
        attention_masks = []

        for ids in input_ids:

            pad_count = target_length - len(ids)

            padded_ids.append(
                ids + [pad_id] * pad_count
            )

            attention_masks.append(
                [1] * len(ids) + [0] * pad_count
            )

        input_ids = padded_ids

    else:

        attention_masks = [
            [1] * len(ids)
            for ids in input_ids
        ]

    # --------------------------------------------------------
    # 7. Return results
    # --------------------------------------------------------

    return {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "lengths": lengths,
    }


# ============================================================
# 8. SAVE TOKENIZER
# ============================================================

def save_tokenizer(
    tokenizer: Tokenizer,
    save_path,
):
    """
    Save tokenizer to disk.

    Creates parent directories when necessary.
    """

    save_path = Path(save_path)

    if save_path.suffix != ".json":
        raise ValueError(
            "Tokenizer save path must have a .json extension."
        )

    save_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer.save(str(save_path))

    return save_path


# ============================================================
# 9. LOAD TOKENIZER
# ============================================================

def load_tokenizer(
    tokenizer_path,
) -> Tokenizer:
    """
    Load a trained tokenizer from disk.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required special tokens are missing.
    """

    tokenizer_path = Path(tokenizer_path)

    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}"
        )

    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer path is not a file: {tokenizer_path}"
        )

    tokenizer = Tokenizer.from_file(
        str(tokenizer_path)
    )

    # Validate the loaded tokenizer
    get_special_token_ids(tokenizer)

    return tokenizer
