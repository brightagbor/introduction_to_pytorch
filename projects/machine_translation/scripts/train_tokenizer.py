import json
import yaml
import hashlib
from pathlib import Path
from itertools import zip_longest

from transformer_nmt.data.tokenizer import (
    create_bpe_tokenizer,
    train_bpe_tokenizer,
    save_tokenizer,
    get_special_token_ids,
)

# THis does not work in Jupyter Notebook
# Instead use Path.cwd().parent
PROJECT_ROOT = Path(__file__).resolve().parents[1]
print(PROJECT_ROOT)
def load_config():
    config_path = PROJECT_ROOT / "configs/data_config.yaml"

    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def training_corpus(source_path, target_path):
    """
    Stream aligned English-French training sentences.

    Each pair contributes both languages to the shared
    vocabulary training corpus.
    """
    sentinel = object()
    with (
        source_path.open(encoding="utf-8") as source_file,
        target_path.open(encoding="utf-8") as target_file,
    ):

        for line_number, (source, target) in enumerate(
            zip_longest(source_file, target_file, fillvalue=sentinel),
            start=1,
        ):

            if source is sentinel or target is sentinel:
                raise ValueError(
                    f"Parallel corpus alignment error"
                    f" at line {line_number}"
                )

            source = source.strip()
            target = target.strip()

            if not source or not target:
                continue

            yield source
            yield target

        # Check that both files have equal line counts.
        source_extra = next(source_file, None)
        target_extra = next(target_file, None)

        if source_extra is not None or target_extra is not None:
            raise ValueError(
                "Source and target files have "
                "different numbers of lines."
            )


def calculate_sha256(file_path: Path) -> str:
    """
    Calculate the SHA-256 checksum of a file.

    Reads the file in chunks to avoid loading large
    corpus files entirely into memory.
    """

    digest = hashlib.sha256()

    with file_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():

    config = load_config()

    dataset_config = config["processed_dataset"]
    tokenizer_config = config["tokenizer"]

    train_config = dataset_config["train"]

    source_path = PROJECT_ROOT / train_config["source"]
    target_path = PROJECT_ROOT / train_config["target"]

    # Capture training corpus checksums before training.
    source_sha256_before = calculate_sha256(source_path)
    target_sha256_before = calculate_sha256(target_path)

    if not source_path.exists():
        raise FileNotFoundError(source_path)

    if not target_path.exists():
        raise FileNotFoundError(target_path)

    tokenizer, trainer = create_bpe_tokenizer(
        vocab_size=tokenizer_config["vocab_size"],
        min_frequency=tokenizer_config["min_frequency"],
        add_prefix_space=tokenizer_config["add_prefix_space"],
    )

    corpus = training_corpus(
        source_path,
        target_path,
    )

    print("Training shared English-French BPE tokenizer...")

    tokenizer = train_bpe_tokenizer(
        tokenizer,
        trainer,
        corpus,
    )

    # Verify that the training corpus has not changed.
    source_sha256_after = calculate_sha256(source_path)
    target_sha256_after = calculate_sha256(target_path)

    if source_sha256_before != source_sha256_after:
        raise RuntimeError(
            "English training corpus changed during tokenizer training."
        )

    if target_sha256_before != target_sha256_after:
        raise RuntimeError(
            "French training corpus changed during tokenizer training."
        )

    special_ids = get_special_token_ids(tokenizer)

    expected_ids = tokenizer_config["special_token_ids"]

    for name, token_id in expected_ids.items():

        token = tokenizer_config["special_tokens"][name]

        actual_id = tokenizer.token_to_id(token)

        if actual_id != token_id:
            raise ValueError(
                f"Unexpected ID for {token}: "
                f"expected {token_id}, got {actual_id}"
            )

    tokenizer_path = (
        PROJECT_ROOT / tokenizer_config["output"]["tokenizer"]
    )

    config_path = (
        PROJECT_ROOT / tokenizer_config["output"]["config"]
    )

    save_tokenizer(
        tokenizer,
        tokenizer_path,
    )

    # metadata = {
    #     "dataset": dataset_config["name"],
    #     "source_language": dataset_config["source_language"],
    #     "target_language": dataset_config["target_language"],
    #     "algorithm": "ByteLevel BPE",
    #     "vocab_size": tokenizer.get_vocab_size(),
    #     "special_tokens": special_ids,
    #     "requested_vocab_size": tokenizer_config["vocab_size"],
    #     "min_frequency": tokenizer_config["min_frequency"],
    #     "shared_vocabulary": True,
    #     "training_files": [
    #         str(source_path.relative_to(PROJECT_ROOT)),
    #         str(target_path.relative_to(PROJECT_ROOT)),
    #     ],
    # }


    # Record the exact training corpus and its checksums.
    training_data = {
        "corpus_version": "v1",

        "source_file": str(
            source_path.relative_to(PROJECT_ROOT)
        ),

        "target_file": str(
            target_path.relative_to(PROJECT_ROOT)
        ),

        "source_sha256": calculate_sha256(source_path),

        "target_sha256": calculate_sha256(target_path),

        "training_splits": [
            "train"
        ],
    }

    metadata = {
        "dataset": dataset_config["name"],
        "source_language": dataset_config["source_language"],
        "target_language": dataset_config["target_language"],

        "algorithm": "ByteLevel BPE",

        "vocab_size": tokenizer.get_vocab_size(),

        "special_tokens": special_ids,

        "requested_vocab_size": tokenizer_config["vocab_size"],

        "min_frequency": tokenizer_config["min_frequency"],

        "shared_vocabulary": True,

        "training_data": training_data,
    }


    config_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nTokenizer training completed.")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"Special token IDs: {special_ids}")
    print(f"Saved tokenizer: {tokenizer_path}")
    print(f"Saved metadata: {config_path}")


if __name__ == "__main__":
    main()
