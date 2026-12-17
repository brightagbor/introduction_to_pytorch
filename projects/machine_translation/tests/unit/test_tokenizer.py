# test tokenizer
# the tokenizer tests check training, special-token IDs, encoding/decoding and saving/loading.

from transformer_nmt.data.tokenizer import (
    create_bpe_tokenizer,
    train_bpe_tokenizer,
    save_tokenizer,
    load_tokenizer,
)


def test_tokenizer_training_and_special_token():

    special_tokens = [
        "[PAD]", "[UNK]", "[BOS]", "[EOS]"
    ]

    corpus = [
        "Hello world.",
        "Good morning.",
        "Bonjour le monde.",
        "Bonjour tout le monde.",
        "Machine learning.",
        "Apprentissage automatique."
    ]

    tokenizer, trainer = create_bpe_tokenizer(
        vocab_size=300,
        min_frequency=1,
        special_tokens=special_tokens,
        add_prefix_space=False
    )

    tokenizer = train_bpe_tokenizer(
        tokenizer, trainer, iter(corpus)
    )

    assert tokenizer.get_vocab_size() > 4

    assert tokenizer.token_to_id("[PAD]") == 0
    assert tokenizer.token_to_id("[UNK]") == 1
    assert tokenizer.token_to_id("[BOS]") == 2
    assert tokenizer.token_to_id("[EOS]") == 3

def test_tokenizer_encoding_and_decoding():

    corpus = [
        "Hello world.",
        "Bonjour le monde.",
        "Machine learning.",
        "Apprentissage automatique."
    ]

    tokenizer, trainer = create_bpe_tokenizer(
        vocab_size=300,
        min_frequency=1,
        add_prefix_space=False
    )

    tokenizer = train_bpe_tokenizer(
        tokenizer, trainer, iter(corpus)
    )

    text = "Bonjour le monde."
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded.ids)

    assert decoded == text

def test_tokenizer_save_and_load(tmp_path):

    corpus = [
        "Hello world.",
        "Bonjour le monde.",
        "Machine learning."
    ]

    tokenizer, trainer = create_bpe_tokenizer(
        vocab_size=300, min_frequency=1
    )

    tokenizer = train_bpe_tokenizer(
        tokenizer,
        trainer,
        iter(corpus)
    )

    tokenizer_path = tmp_path / "tokenizer.json"
    save_tokenizer(tokenizer, tokenizer_path)

    loaded_tokenizer = load_tokenizer(tokenizer_path)

    text = "Hello world."

    assert (
        tokenizer.encode(text).ids
        == loaded_tokenizer.encode(text).ids
    )