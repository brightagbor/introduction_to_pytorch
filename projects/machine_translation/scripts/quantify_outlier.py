from pathlib import Path
from itertools import zip_longest
from collections import Counter
from tokenizers import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# print(PROJECT_ROOT)

tokenizer = Tokenizer.from_file(
    str(
        PROJECT_ROOT
        / "model_artifacts"
        / "metadata"
        / "tokenizer"
        / "shared_bpe_tokenizer.json"
    )
)

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "opus-100-corpus"

SPLITS = {
    "train": ("opus.en-fr-train.en", "opus.en-fr-train.fr"),
    "validation": ("opus.en-fr-dev.en", "opus.en-fr-dev.fr"),
    "test": ("opus.en-fr-test.en", "opus.en-fr-test.fr"),
}

THRESHOLDS = (64, 128, 256, 512)
SENTINEL = object()

for split, (source_file, target_file) in SPLITS.items():

    source_path = DATA_DIR / source_file
    target_path = DATA_DIR / target_file

    stats = Counter()
    source_lengths = []
    target_lengths = []
    length_ratios = []

    print(f"\n{'=' * 70}")
    print(f"{split.upper()} DATA QUALITY AUDIT")
    print("=" * 70)

    with source_path.open(encoding="utf-8") as src, \
         target_path.open(encoding="utf-8") as tgt:

        for line_number, pair in enumerate(
            zip_longest(src, tgt, fillvalue=SENTINEL),
            start=1,
        ):

            source, target = pair

            if source is SENTINEL or target is SENTINEL:
                stats["unmatched_lines"] += 1
                continue

            source = source.strip()
            target = target.strip()

            if not source or not target:
                stats["empty_pairs"] += 1
                continue

            source_length = len(tokenizer.encode(source).ids)
            target_length = len(tokenizer.encode(target).ids)

            source_lengths.append(source_length)
            target_lengths.append(target_length)

            ratio = max(source_length, target_length) / max(
                min(source_length, target_length), 1
            )
            length_ratios.append(ratio)

            stats["total_pairs"] += 1

            for threshold in THRESHOLDS:
                if source_length > threshold or target_length > threshold:
                    stats[f"either_over_{threshold}"] += 1

            if ratio > 3:
                stats["ratio_over_3"] += 1

            if ratio > 5:
                stats["ratio_over_5"] += 1

    print(f"Total valid pairs: {stats['total_pairs']:,}")
    print(f"Unmatched lines: {stats['unmatched_lines']:,}")
    print(f"Empty pairs: {stats['empty_pairs']:,}")

    for threshold in THRESHOLDS:
        count = stats[f"either_over_{threshold}"]
        total = stats["total_pairs"]

        percentage = 100 * count / total if total else 0

        print(
            f"Pairs with either side > {threshold}: "
            f"{count:,} ({percentage:.4f}%)"
        )

    print(f"Length ratio > 3: {stats['ratio_over_3']:,}")
    print(f"Length ratio > 5: {stats['ratio_over_5']:,}")

    if source_lengths:
        print(f"Maximum English length: {max(source_lengths):,}")
        print(f"Maximum French length: {max(target_lengths):,}")