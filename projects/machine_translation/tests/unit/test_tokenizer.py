import pytest

from transformer_nmt.data.tokenizer import (
    create_bpe_tokenizer,
    train_bpe_tokenizer,
    save_tokenizer,
    load_tokenizer,
    get_special_token_ids,
    encode_batch,
)


@pytest.fixture
def trained_tokenizer():

    corpus = [
        "Hello world.",
        "Good morning.",
        "Bonjour le monde.",
        "Bonjour tout le monde.",
        "Machine learning.",
        "Apprentissage automatique.",
        "Comment allez-vous ?",
        "How are you?",
    ]

    tokenizer, trainer = create_bpe_tokenizer(
        vocab_size=300,
        min_frequency=1,
    )

    return train_bpe_tokenizer(
        tokenizer,
        trainer,
        iter(corpus),
    )


def test_tokenizer_training_and_special_tokens(
    trained_tokenizer,
):

    assert trained_tokenizer.get_vocab_size() > 4

    ids = get_special_token_ids(trained_tokenizer)

    assert ids == {
        "pad": 0,
        "unk": 1,
        "bos": 2,
        "eos": 3,
    }


def test_tokenizer_encoding_and_decoding(
    trained_tokenizer,
):

    text = "Bonjour le monde."

    encoded = trained_tokenizer.encode(
        text,
        add_special_tokens=False,
    )

    decoded = trained_tokenizer.decode(encoded.ids)

    assert decoded == text


def test_tokenizer_batch_encoding(
    trained_tokenizer,
):

    texts = [
        "Hello world.",
        "Bonjour le monde.",
        "How are you?",
    ]

    result = encode_batch(
        trained_tokenizer,
        texts,
        add_bos=True,
        add_eos=True,
        padding=True,
    )

    assert len(result["input_ids"]) == 3

    assert len(result["attention_mask"]) == 3

    assert len(set(
        len(ids) for ids in result["input_ids"]
    )) == 1

    for ids, mask in zip(
        result["input_ids"],
        result["attention_mask"],
    ):

        # assert ids[0] == 2
        # assert ids[mask.index(0) - 1 if 0 in mask else -1] == 3
        sequence_length = sum(mask)

        assert ids[0] == 2
        assert ids[sequence_length - 1] == 3


def test_tokenizer_truncation(
    trained_tokenizer,
):

    text = "Hello world. " * 30

    result = encode_batch(
        trained_tokenizer,
        [text],
        add_bos=True,
        add_eos=True,
        max_length=16,
        padding=True,
    )

    ids = result["input_ids"][0]

    assert len(ids) == 16
    assert ids[0] == 2
    assert ids[-1] == 3


def test_tokenizer_save_and_load(
    trained_tokenizer,
    tmp_path,
):

    tokenizer_path = tmp_path / "tokenizer.json"

    save_tokenizer(
        trained_tokenizer,
        tokenizer_path,
    )

    loaded_tokenizer = load_tokenizer(
        tokenizer_path
    )

    text = "Hello world."

    assert (
        trained_tokenizer.encode(text).ids
        == loaded_tokenizer.encode(text).ids
    )

    assert (
        trained_tokenizer.get_vocab_size()
        == loaded_tokenizer.get_vocab_size()
    )


def test_missing_tokenizer():

    with pytest.raises(FileNotFoundError):

        load_tokenizer("missing_tokenizer.json")


def test_invalid_batch(trained_tokenizer):

    with pytest.raises(ValueError):

        encode_batch(
            trained_tokenizer,
            [],
        )
