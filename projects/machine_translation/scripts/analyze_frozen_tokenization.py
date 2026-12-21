
import json

from pathlib import Path

import numpy as np

from transformer_nmt.data.tokenizer import (
    load_tokenizer,
)

from transformer_nmt.data.corpus import (
    read_parallel_corpus,
)

from transformer_nmt.data.preprocessing import (
    clean_sentence,
)

from transformer_nmt.data.artifacts import (
    verify_frozen_artifacts,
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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "tokenization"
    / "tokenizer_filtered_v1"
)

TOKENIZER_PATH = (
    TOKENIZER_DIR
    / "shared_bpe_tokenizer.json"
)

BATCH_SIZE = 1024

CANDIDATE_LENGTHS = [
    64,
    128,
    256,
    384,
    512,
    768,
    1024,
]


def calculate_statistics(lengths):

    values = np.asarray(
        lengths,
        dtype=np.int64,
    )

    if values.size == 0:
        raise ValueError("No sequences were analyzed.")

    percentiles = np.percentile(
        values,
        [50, 90, 95, 99, 99.9],
    )

    exceedance_rates = {}

    for limit in CANDIDATE_LENGTHS:

        count = int(
            np.sum(values > limit)
        )

        exceedance_rates[str(limit)] = {
            "count": count,
            "percentage": float(
                count / values.size * 100
            ),
        }

    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "min": int(np.min(values)),
        "max": int(np.max(values)),

        "percentiles": {
            str(p): float(v)
            for p, v in zip(
                [50, 90, 95, 99, 99.9],
                percentiles,
            )
        },

        "exceedance_rates": exceedance_rates,
    }


def encode_lengths(
    tokenizer,
    sentences,
    add_special_tokens,
):

    encodings = tokenizer.encode_batch(
        sentences,
        add_special_tokens=False,
    )

    lengths = []

    for encoding in encodings:

        length = len(encoding.ids)

        length += add_special_tokens

        lengths.append(length)

    return lengths


def analyze_split(
    tokenizer,
    split_name,
):

    source_path = (
        CORPUS_DIR
        / f"{split_name}.en"
    )

    target_path = (
        CORPUS_DIR
        / f"{split_name}.fr"
    )

    source_lengths = []
    target_lengths = []

    paired_ratios = []

    source_batch = []
    target_batch = []

    pair_count = 0

    def process_batch():

        nonlocal pair_count

        if not source_batch:
            return

        source_batch_encodings = tokenizer.encode_batch(
            source_batch,
            add_special_tokens=False,
        )

        target_batch_encodings = tokenizer.encode_batch(
            target_batch,
            add_special_tokens=False,
        )

        for source_encoding, target_encoding in zip(
            source_batch_encodings,
            target_batch_encodings,
        ):

            source_length = len(source_encoding.ids) + 1

            target_length = len(target_encoding.ids) + 2

            source_lengths.append(source_length)

            target_lengths.append(target_length)

            paired_ratios.append(
                source_length / max(target_length, 1)
            )

            pair_count += 1

        source_batch.clear()
        target_batch.clear()

    for _, source, target in read_parallel_corpus(
        source_path,
        target_path,
    ):

        source = clean_sentence(source)

        target = clean_sentence(target)

        if not source or not target:
            raise ValueError(
                f"Empty sentence in finalized {split_name} "
                f"split near pair {pair_count + 1}."
            )

        source_batch.append(source)
        target_batch.append(target)

        if len(source_batch) >= BATCH_SIZE:
            process_batch()

    process_batch()

    return {
        "sentence_pairs": pair_count,

        "source": calculate_statistics(
            source_lengths
        ),

        "target": calculate_statistics(
            target_lengths
        ),

        "paired_token_ratio": {
            "mean": float(np.mean(paired_ratios)),
            "median": float(np.median(paired_ratios)),
        },
    }


def main():

    print("\nVerifying frozen artifacts...")

    verify_frozen_artifacts(
        PROJECT_ROOT
    )

    print("[OK] Frozen artifacts verified.")

    tokenizer = load_tokenizer(
        TOKENIZER_PATH
    )

    print(
        f"[OK] Loaded tokenizer with "
        f"{tokenizer.get_vocab_size()} tokens."
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {
        "tokenizer_version": "tokenizer_filtered_v1",
        "corpus_version": "v1",
        "vocabulary_size": tokenizer.get_vocab_size(),
        "splits": {},
    }

    for split in [
        "train",
        "validation",
        "test",
    ]:

        print(f"\nAnalyzing {split} split...")

        statistics = analyze_split(
            tokenizer,
            split,
        )

        results["splits"][split] = statistics

        print(
            f"Sentence pairs: "
            f"{statistics['sentence_pairs']:,}"
        )

        print(
            "Source mean length:",
            statistics["source"]["mean"],
        )

        print(
            "Target mean length:",
            statistics["target"]["mean"],
        )

    output_path = (
        OUTPUT_DIR
        / "sequence_length_statistics.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nAnalysis completed.")

    print("Saved:", output_path)


if __name__ == "__main__":
    main()
