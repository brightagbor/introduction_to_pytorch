# Create a tokenizer that emphasizes:
# 1. Consistent speial-token management
# 2. Vocabulary inspection
# 3. Batch encoding.
# 4. Padding and truncation
# 5. Attention-mask generation.
# 6. Optional BOS/EOS insertion
# 7. More robust save/load operations.

from pathlib import Path

from tokenizers import (
    Tokenizer, models, trainers, decoders, normalizers
)

from tokenizers.pre_tokenizers import ByteLevel

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]"
]

def create_bpe_tokenizer(
        vocab_size=16000, 
        min_frequency=2, 
        special_tokens=None,
        add_prefix_space=False
):

    """
    Create a shared ByteLevel BPE tokenizer.

    Returns:
        tokenizer: Untrained Tokenizer instance.
        trainer: BPE trainer.
    """

    if vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError(
            "Vocabulary size must exceed the number "
            "of special tokens"
        )

    if min_frequency < 1:
        raise ValueError("min_frequency must be >= 1")

    if special_tokens is None:
        special_tokens = SPECIAL_TOKENS.copy()

    if len(special_tokens) != len(set(special_tokens)):
        raise ValueError("Speial tokens must be unique.")

    if special_tokens != SPECIAL_TOKENS:
        raise ValueError(
            f"Expected special tokens in this order: "
            f"{SPECIAL_TOKENS}"
        )

    tokenizer = Tokenizer(
        models.BPE(unk_token="[UNK]")
    )

    # Unicode normalization.
    tokenizer.normalizer = normalizers.NFC()

    # Byte-level pre-tokenization
    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=add_prefix_space
    )

    # Decode token IDs back into text
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True
    )

    return tokenizer, trainer


def train_bpe_tokenizer(
        tokenizer, trainer, corpus_iterator
):
    """Train BPE from an iterable of training sentences."""


    tokenizer.train_from_iterator(
        corpus_iterator,
        trainer=trainer
    )

    return tokenizer

def get_special_token_ids(tokenizer):
    """Retrieve special-token IDs."""

    token_ids = {
        token: tokenizer.token_to_ids(token)
        for token in SPECIAL_TOKENS
    }

    missing = [
        token for token, token_id in token_ids.items()
        if token_ids is None
    ]

    if missing:
        raise ValueError(
            f"Missing special tokens: {missing}"
        )
    return token_ids

def encode_batch(tokenizer, texts, add_bos, add_eos, padding, max_length):
    """
    Encode a batch with optional BOS/EOS, padding and truncation.

    Padding uses the longest sequence in the batch unless
    max_length is supplied.

    Returns:
        input_ids: List[List[int]]
        attention_mask: List[List[int]]
        lengths: List[int]
    """

    if not texts:
        raise ValueError("Input batch cannot be empty.")

    if any(not isinstance(texts, str) for text in texts):
        raise TypeError("Every batch item must be a string.")

    token_ids = get_special_token_ids(tokenizer)

    bos_id = token_ids["[BOS]"]
    eos_id = token_ids["[EOS]"]
    pad_id = token_ids["[PAD]"]

    sequences = []

    for text in texts:

        ids = tokenizer.encode(text, add_special_tokens=False).ids

        if add_bos:
            ids.insert(0, bos_id)

        if add_eos:
            ids.append(eos_id)

        # Truncate while preserving EOS if requested.
        if max_length is not None:

            if max_length < 1:
                raise("Max_length must be positive.")

            if len(ids) > max_length:
                if add_bos and add_eos:

                    if max_length < 2:
                        raise("max_length must be >= 2 "
                              "when BOS and EOS are enabled.")

                    ids = ([bos_id] + ids[1:max_length - 1] + [eos_id])

                elif add_eos:
                    ids = ids[:max_length - 1] + [eos_id]

                else:
                    ids = ids[:max_length]

        sequences.append(ids)

    lengths = [len(ids) for ids in sequences] 

    if padding:
        padded_length = (
            max_length if max_length is not None else max(lengths)
        )

    else:
        padded_length = None

    attention_masks = []

    if padding:
        padded_sequences = []

        for ids in sequences:

            pad_count = padded_length - len(ids)

            padded_sequences.append(ids + [pad_id] * pad_count)

            attention_masks.append([1] * len(ids) + [0] * pad_count)

        sequences = padded_sequences

    else:
        attention_masks = [[1] * len(ids) for ids in sequences]

    return {
        "input_ids": sequences,
        "attention_mask": attention_masks,
        "lengths": lengths
    }


def save_tokenizer(tokenizer, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    tokenizer.save(str(save_path))

def load_tokenizer(tokenizer_path):
    tokenizer_path = Path(tokenizer_path)

    if not tokenizer_path.exists():
        raise ValueError(f"Tokenizer not found: {tokenizer_path}")
    
    return Tokenizer.from_file(str(tokenizer_path))