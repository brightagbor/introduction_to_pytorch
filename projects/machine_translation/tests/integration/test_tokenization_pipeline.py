
from transformer_nmt.data.corpus import (
    parallel_corpus_iterator
)

from transformer_nmt.data.tokenizer import (
    create_bpe_tokenizer,
    train_bpe_tokenizer,
    save_tokenizer,
    load_tokenizer
)


def test_complete_tokenization_pipeline(tmp_path):

    en_file = tmp_path / "train.en"
    fr_file = tmp_path / "train.fr"

    en_file.write_text(
        "Hello world.\nGood morning.\n",
        encoding="utf-8"
    )

    fr_file.write_text(
        "Bonjour le monde.\nBonjour.\n",
        encoding="utf-8"
    )

    corpus = parallel_corpus_iterator(
        en_file,
        fr_file
    )

    tokenizer, trainer = create_bpe_tokenizer(
        vocab_size=300,
        min_frequency=1
    )

    tokenizer = train_bpe_tokenizer(
        tokenizer,
        trainer,
        corpus
    )

    text = "Hello world."

    token_ids = tokenizer.encode(text).ids

    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    sequence = [
        bos_id,
        *token_ids,
        eos_id
    ]

    assert sequence[0] == bos_id
    assert sequence[-1] == eos_id

    tokenizer_path = tmp_path / "tokenizer.json"

    save_tokenizer(
        tokenizer,
        tokenizer_path
    )

    loaded_tokenizer = load_tokenizer(
        tokenizer_path
    )

    loaded_ids = loaded_tokenizer.encode(text).ids

    assert loaded_ids == token_ids

    decoded = loaded_tokenizer.decode(loaded_ids)

    assert decoded == text
