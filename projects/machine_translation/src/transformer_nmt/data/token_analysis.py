# TOKEN ANALYSIS
# This is an important components of this project.
# It is good to understand the tokenization behaviour of the
# entire training corpus before deciding sequence lengths, 
# batch sizes and padding strategies.

# This analysis involves calculating:
# 1. The number of tokens per English sentence.
# 2. The number of tokens per French sentence
# 3. Mean, median and standard deviation.
# 4. 50th, 90th, 95th, 99th and 99.9th percentiles.
# 5. Percentage of sentences exceeding candidates sequence lengths.
# 6. English-to-token ratios.
# 7. Empty and unusually long sequences.


from pathlib import Path
import csv
import json
import math

import numpy as np
import matplotlib.pyplot as plt


def calculate_statistics(lengths):
    """Calculate descriptive statistics for token lengths."""

    values = np.asarray(lengths, dtype=np.int64)

    if values.size == 0:
        raise ValueError("Cannot analyze an empty dataset.")

    percentiles = [50, 90, 95, 99, 99.9]

    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "min": int(np.min(values)),
        "max": int(np.max(values)),
        "percentiles": {
            str(p): float(np.percentile(values, p))
            for p in percentiles
        },
    }


def calculate_exceedance_rates(
    lengths,
    candidates=(32, 64, 128, 256, 512),
):
    """Calculate the proportion exceeding each sequence length."""

    values = np.asarray(lengths)

    return {
        str(limit): {
            "count": int(np.sum(values > limit)),
            "percentage": float(
                np.mean(values > limit) * 100
            ),
        }
        for limit in candidates
    }


def analyze_parallel_corpus(
    tokenizer,
    source_path,
    target_path,
    output_dir="reports/tokenization",
    candidates=(32, 64, 128, 256, 512),
):
    """
    Analyze an aligned parallel corpus using a shared tokenizer.

    Each sentence pair is processed together.
    """

    source_path = Path(source_path)
    target_path = Path(target_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    with (
        source_path.open(encoding="utf-8") as source_file,
        target_path.open(encoding="utf-8") as target_file,
    ):

        source_iterator = iter(source_file)
        target_iterator = iter(target_file)

        sentence_index = 0

        while True:

            source = next(source_iterator, None)
            target = next(target_iterator, None)

            if source is None and target is None:
                break

            if source is None or target is None:
                raise ValueError(
                    "Source and target files have "
                    "different numbers of lines."
                )

            source = source.strip()
            target = target.strip()

            if not source or not target:
                continue

            source_encoding = tokenizer.encode(
                source,
                add_special_tokens=False,
            )

            target_encoding = tokenizer.encode(
                target,
                add_special_tokens=False,
            )

            source_length = len(source_encoding.ids)
            target_length = len(target_encoding.ids)

            records.append({
                "sentence_id": sentence_index,
                "source_characters": len(source),
                "target_characters": len(target),
                "source_tokens": source_length,
                "target_tokens": target_length,
                "token_length_ratio": (
                    source_length / target_length
                    if target_length else None
                ),
                "source_char_token_ratio": (
                    len(source) / source_length
                    if source_length else None
                ),
                "target_char_token_ratio": (
                    len(target) / target_length
                    if target_length else None
                ),
            })

            sentence_index += 1

    if not records:
        raise ValueError("No valid sentence pairs found.")

    source_lengths = [
        r["source_tokens"] for r in records
    ]

    target_lengths = [
        r["target_tokens"] for r in records
    ]

    source_stats = calculate_statistics(source_lengths)
    target_stats = calculate_statistics(target_lengths)

    results = {
        "dataset_size": len(records),
        "source": {
            "statistics": source_stats,
            "exceedance_rates": calculate_exceedance_rates(
                source_lengths, candidates
            ),
        },
        "target": {
            "statistics": target_stats,
            "exceedance_rates": calculate_exceedance_rates(
                target_lengths, candidates
            ),
        },
        "paired_token_ratio": {
            "mean": float(
                np.mean([
                    r["token_length_ratio"]
                    for r in records
                    if r["token_length_ratio"] is not None
                ])
            ),
            "median": float(
                np.median([
                    r["token_length_ratio"]
                    for r in records
                    if r["token_length_ratio"] is not None
                ])
            ),
        },
    }

    # Save sentence-level analysis.
    csv_path = output_dir / "sentence_statistics.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys(),
        )

        writer.writeheader()
        writer.writerows(records)

    # Save summary.
    json_path = output_dir / "tokenization_summary.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Generate visualizations.
    source_values = np.asarray(source_lengths)
    target_values = np.asarray(target_lengths)

    # Visualise Token length distributions.
    plt.figure(figsize=(11, 6))

    plt.hist(
        source_values,
        bins=60,
        alpha=0.65,
        label="English",
        density=True,
    )

    plt.hist(
        target_values,
        bins=60,
        alpha=0.65,
        label="French",
        density=True,
    )

    plt.xlabel("Number of subword tokens")
    plt.ylabel("Density")
    plt.title("English-French Token Length Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "token_length_distribution.png",
        dpi=300,
    )

    plt.close()

    # Visualise Source-target length comparison.
    plt.figure(figsize=(8, 7))

    plt.scatter(
        source_values,
        target_values,
        alpha=0.15,
        s=8,
    )

    maximum = max(
        int(source_values.max()),
        int(target_values.max()),
    )

    plt.plot(
        [0, maximum],
        [0, maximum],
        linestyle="--",
        label="Equal token lengths",
    )

    plt.xlabel("English token length")
    plt.ylabel("French token length")
    plt.title("Source vs Target Token Lengths")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "source_target_lengths.png",
        dpi=300,
    )

    plt.close()

    # Sequence truncation analysis.
    limits = list(candidates)

    source_exceedance = [
        results["source"]["exceedance_rates"][str(x)][
            "percentage"
        ]
        for x in limits
    ]

    target_exceedance = [
        results["target"]["exceedance_rates"][str(x)][
            "percentage"
        ]
        for x in limits
    ]

    positions = np.arange(len(limits))
    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        positions - width / 2,
        source_exceedance,
        width,
        label="English",
    )

    plt.bar(
        positions + width / 2,
        target_exceedance,
        width,
        label="French",
    )

    plt.xticks(positions, limits)
    plt.xlabel("Maximum sequence length")
    plt.ylabel("Sequences exceeding limit (%)")
    plt.title("Sequence Truncation Analysis")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "sequence_truncation_analysis.png",
        dpi=300,
    )

    plt.close()

    return results
