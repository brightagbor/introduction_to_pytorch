"""
Offline Tokenization Script
-----------------------------------------------

This script will:
1. Verify the frozen corpus and tokenizer.
2. Load the frozen BPE tokenizer.
3. Read aligned English–French sentence pairs.
4. Normalize the sentences.
5. Encode them in batches.
6. Add the required special tokens.
7. Write token IDs to binary storage.
8. Save sequence offsets.
9. Generate metadata containing counts, lengths and checksums.

"""


from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from transformer_nmt.data.artifacts import (
    verify_frozen_artifacts,
)
from transformer_nmt.data.corpus import read_parallel_corpus
from transformer_nmt.data.preprocessing import clean_sentence
from transformer_nmt.data.tokenizer import (
    load_tokenizer,
    get_special_token_ids,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "finalized"
    / "v1"
)

TOKENIZER_DIR = (
    PROJECT_ROOT
    / "model_artifacts"
    / "metadata"
    / "tokenizer_filtered_v1"
)

TOKENIZER_PATH = TOKENIZER_DIR / "shared_bpe_tokenizer.json"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "tokenized"
    / "tokenizer_filtered_v1"
    / "v1"
)

BATCH_SIZE = 1024

MAX_SOURCE_LENGTH = 1024
MAX_TARGET_LENGTH = 1024

SPLITS = {
    "train": (
        CORPUS_DIR / "train.en",
        CORPUS_DIR / "train.fr",
    ),
    "validation": (
        CORPUS_DIR / "validation.en",
        CORPUS_DIR / "validation.fr",
    ),
    "test": (
        CORPUS_DIR / "test.en",
        CORPUS_DIR / "test.fr",
    ),
}


def sha256_file(path: Path) -> str:
    """Calculate the SHA256 checksum of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def write_split(
    tokenizer,
    special_ids: dict[str, int],
    split_name: str,
    source_path: Path,
    target_path: Path,
) -> dict:

    print(f"\nProcessing {split_name} split...")

    source_path_out = OUTPUT_DIR / f"{split_name}.source.bin"
    target_path_out = OUTPUT_DIR / f"{split_name}.target.bin"

    source_offsets_path = (
        OUTPUT_DIR / f"{split_name}.source_offsets.npy"
    )

    target_offsets_path = (
        OUTPUT_DIR / f"{split_name}.target_offsets.npy"
    )

    source_offsets = [0]
    target_offsets = [0]

    source_total_tokens = 0
    target_total_tokens = 0

    source_max_observed = 0
    target_max_observed = 0

    source_batch = []
    target_batch = []

    example_count = 0

    bos_id = special_ids["bos"]
    eos_id = special_ids["eos"]

    def flush_batch(source_file, target_file):

        nonlocal source_total_tokens
        nonlocal target_total_tokens
        nonlocal source_max_observed
        nonlocal target_max_observed
        nonlocal example_count

        if not source_batch:
            return

        encoded_source = tokenizer.encode_batch(
            source_batch,
            add_special_tokens=False,
        )

        encoded_target = tokenizer.encode_batch(
            target_batch,
            add_special_tokens=False,
        )

        if len(encoded_source) != len(encoded_target):
            raise RuntimeError("Source/target batch alignment failed.")

        for source_encoding, target_encoding in zip(
            encoded_source,
            encoded_target,
        ):

            source_ids = source_encoding.ids + [eos_id]

            target_ids = (
                [bos_id]
                + target_encoding.ids
                + [eos_id]
            )

            source_length = len(source_ids)
            target_length = len(target_ids)

            if source_length > MAX_SOURCE_LENGTH:
                raise ValueError(
                    f"Source sequence exceeds configured maximum: "
                    f"{source_length}"
                )

            if target_length > MAX_TARGET_LENGTH:
                raise ValueError(
                    f"Target sequence exceeds configured maximum: "
                    f"{target_length}"
                )

            np.asarray(
                source_ids,
                dtype=np.int32,
            ).tofile(source_file)

            np.asarray(
                target_ids,
                dtype=np.int32,
            ).tofile(target_file)

            source_total_tokens += source_length
            target_total_tokens += target_length

            source_offsets.append(source_total_tokens)
            target_offsets.append(target_total_tokens)

            source_max_observed = max(
                source_max_observed,
                source_length,
            )

            target_max_observed = max(
                target_max_observed,
                target_length,
            )

            example_count += 1

        source_batch.clear()
        target_batch.clear()

    with (
        source_path_out.open("wb") as source_file,
        target_path_out.open("wb") as target_file,
    ):

        for line_number, source_text, target_text in read_parallel_corpus(
            source_path,
            target_path,
        ):

            source_text = clean_sentence(source_text)
            target_text = clean_sentence(target_text)

            if not source_text or not target_text:
                raise ValueError(
                    f"Empty sentence at line {line_number} "
                    f"in {split_name}."
                )

            source_batch.append(source_text)
            target_batch.append(target_text)

            if len(source_batch) >= BATCH_SIZE:
                flush_batch(source_file, target_file)

        flush_batch(source_file, target_file)

    np.save(
        source_offsets_path,
        np.asarray(source_offsets, dtype=np.int64),
    )

    np.save(
        target_offsets_path,
        np.asarray(target_offsets, dtype=np.int64),
    )

    if example_count != len(source_offsets) - 1:
        raise RuntimeError("Source offset count is inconsistent.")

    if example_count != len(target_offsets) - 1:
        raise RuntimeError("Target offset count is inconsistent.")

    result = {
        "examples": example_count,
        "source": {
            "data_file": source_path_out.name,
            "offsets_file": source_offsets_path.name,
            "total_tokens": source_total_tokens,
            "max_length": source_max_observed,
            "data_sha256": sha256_file(source_path_out),
            "offsets_sha256": sha256_file(source_offsets_path),
        },
        "target": {
            "data_file": target_path_out.name,
            "offsets_file": target_offsets_path.name,
            "total_tokens": target_total_tokens,
            "max_length": target_max_observed,
            "data_sha256": sha256_file(target_path_out),
            "offsets_sha256": sha256_file(target_offsets_path),
        },
    }

    print(f"Examples: {example_count:,}")
    print(f"Source tokens: {source_total_tokens:,}")
    print(f"Target tokens: {target_total_tokens:,}")
    print(f"Maximum source length: {source_max_observed}")
    print(f"Maximum target length: {target_max_observed}")

    return result


def main():

    print("Verifying frozen artifacts...")

    verification = verify_frozen_artifacts(PROJECT_ROOT)

    if verification["status"] != "verified":
        raise RuntimeError("Frozen artifact verification failed.")

    print("[OK] Frozen corpus and tokenizer verified.")

    tokenizer = load_tokenizer(TOKENIZER_PATH)

    special_ids = get_special_token_ids(tokenizer)

    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"Special token IDs: {special_ids}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "corpus_version": "v1",
        "tokenizer_version": "tokenizer_filtered_v1",
        "vocabulary_size": tokenizer.get_vocab_size(),
        "special_tokens": special_ids,
        "storage_dtype": "int32",
        "offset_dtype": "int64",
        "maximum_source_length": MAX_SOURCE_LENGTH,
        "maximum_target_length": MAX_TARGET_LENGTH,
        "truncation": False,
        "padding": "dynamic",
        "splits": {},
    }

    for split_name, paths in SPLITS.items():

        source_path, target_path = paths

        metadata["splits"][split_name] = write_split(
            tokenizer=tokenizer,
            special_ids=special_ids,
            split_name=split_name,
            source_path=source_path,
            target_path=target_path,
        )

    metadata_path = OUTPUT_DIR / "dataset_metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nTokenized dataset creation completed.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
