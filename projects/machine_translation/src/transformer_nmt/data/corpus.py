# from transformer_nmt.data.corpus import (
#     parallel_corpus_iterator
# )

# from transformer_nmt.data.tokenizer import (
#     create_bpe_tokenizer,
#     train_bpe_tokenizer,
#     save_tokenizer,
#     load_tokenizer
# )

from pathlib import Path
from typing import Iterator

def read_parallel_corpus(en_path, fr_path):
    """
    Read aligned English-french sentence pairs
    
    Yields:
        (line_number, english_sentence, french_sentence)
    """

    en_path = Path(en_path)
    fr_path = Path(fr_path)

    if not en_path.exists():
        raise FileNotFoundError(en_path)

    if not fr_path.exists():
        raise FileNotFoundError(fr_path)

    with (
        en_path.open("r", encoding="utf-8") as en_file,
        fr_path.open("r", encoding="utf-8") as fr_file
    ):

        for line_number, (en, fr) in enumerate(
            zip(en_file, fr_file), start=1
        ):
            yield (
                line_number, en.rstrip("\r\n"), fr.rstrip("\r\n")
            )


def parallel_corpus_iterator(en_path, fr_path):
    """
    Yield English and French sentences for shared tokenizer training.
    """

    for _, en, fr, in read_parallel_corpus(en_path, fr_path):
        if en.strip():
            yield en.strip()

        if fr.strip():
            yield fr.strip()
