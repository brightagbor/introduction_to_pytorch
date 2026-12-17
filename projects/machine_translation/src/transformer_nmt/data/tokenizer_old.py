from pathlib import Path

from tokenizers import (
    Tokenizer, models, trainers, decoders, normalizers
)

from tokenizers.pre_tokenizers import ByteLevel

def create_bpe_tokenizer(
        vocab_size=16000, min_frequency=2, special_tokens=None,
        add_prefix_space=False
):

    """
    Create a shared ByteLevel BPE tokenizer.

    Returns:
        tokenizer: Untrained Tokenizer instance.
        trainer: BPE trainer.
    """
    
    if special_tokens is None:
        special_tokens = [
            "[PAD]",
            "[UNK]",
            "[BOS]",
            "[EOS]"
        ]

    tokenizer = Tokenizer(
        models.BPE(unk_token="[UNK]")
    )

    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = ByteLevel(
        add_prefix_space=add_prefix_space
    )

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

    tokenizer.train_from_iterator(
        corpus_iterator,
        trainer=trainer
    )

    return tokenizer

def save_tokenizer(tokenizer, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    tokenizer.save(str(save_path))

def load_tokenizer(tokenizer_path):
    return Tokenizer.from_file(str(tokenizer_path))