"""
Filter and audit a parallel English-French corpus.

Filtering policy
----------------
1. If either side exceeds MAX_TOKENS:
   Exclude the pair and record it in excluded_pairs.csv.

2. If both sides are within MAX_TOKENS but their symmetric
   length ratio exceeds MAX_RATIO:
   Hold the pair for manual review. Do not include it in
   the filtered training dataset.

3. If both sides are within MAX_TOKENS and their symmetric
   length ratio is within MAX_RATIO:
   Retain the pair provisionally.

4. Validation and test datasets are audit-only.
   Their original files must never be modified.

Tokenization policy
-------------------
- Use the shared BPE tokenizer.
- Exclude special tokens from content-length calculations.
- Apply NFC Unicode normalization.
- Strip surrounding whitespace.
- Preserve sentence content otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import unicodedata

from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path
from typing import TextIO

from tokenizers import Tokenizer


# PROJECT CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# print(PROJECT_ROOT)

TOK = PROJECT_ROOT / "model_artifacts" / "metadata" / "tokenizer"

DEFAULT_TOKENIZER = TOK / "shared_bpe_tokenizer.json"
# print(DEFAULT_TOKENIZER)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "data_quality"

MAX_TOKENS = 256
MAX_RATIO = 5.0

SENTINEL = object()


# TEXT PROCESSING

def clean_text(text: str) -> str:
    """Apply NFC Unicode normalization and strip surrounding whitespace."""
    return unicodedata.normalize("NFC", text).strip()


def token_length(tokenizer: Tokenizer, text: str) -> int:
    """Return content-token count without special tokens."""

    encoding = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    return len(encoding.ids)


def symmetric_length_ratio(
    source_length: int,
    target_length: int
) -> float:
    """
    Calculate a symmetric source-target length ratio.

    Returns:
        0.0: Both sequences contain zero tokens.
        inf: Exactly one sequence contains zero tokens.
        Otherwise: Larger length / smaller length.
    """

    if source_length == 0 and target_length == 0:
        return 0.0

    if source_length == 0 or target_length == 0:
        return float("inf")

    return (
        max(source_length, target_length)
        / min(source_length, target_length)
    )


# CSV UTILITIES

def open_csv_writer(
    path: Path,
    fieldnames: list[str]
) -> tuple[TextIO, csv.DictWriter]:
    """Open a CSV file and initialize its header."""

    file = path.open(
        "w",
        encoding="utf-8",
        newline=""
    )

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    return file, writer


# SPLIT PROCESSING

def process_split(
    split: str,
    source_path: Path,
    target_path: Path,
    tokenizer: Tokenizer,
    excluded_writer: csv.DictWriter,
    review_writer: csv.DictWriter,
    train_source_writer: TextIO | None = None,
    train_target_writer: TextIO | None = None,
) -> dict:

    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    if not target_path.is_file():
        raise FileNotFoundError(target_path)

    if split == "train":
        if train_source_writer is None or train_target_writer is None:
            raise RuntimeError(
                "Training output writers are required for the train split."
            )

    stats = {
        "split": split,
        "total_records": 0,
        "valid_pairs": 0,
        "empty_pairs": 0,
        "unmatched_records": 0,
        "exceeds_max_length": 0,
        "high_ratio_review": 0,
        "retained_eligible": 0,
        "written_to_filtered_train": 0,
    }

    with (
        source_path.open("r", encoding="utf-8") as src_file,
        target_path.open("r", encoding="utf-8") as tgt_file
    ):

        for line_number, pair in enumerate(
            zip_longest(
                src_file,
                tgt_file,
                fillvalue=SENTINEL
            ),
            start=1
        ):

            source_raw, target_raw = pair

            stats["total_records"] += 1

            # ------------------------------------------------
            # Detect unmatched records
            # ------------------------------------------------

            if (
                source_raw is SENTINEL
                or target_raw is SENTINEL
            ):

                stats["unmatched_records"] += 1

                excluded_writer.writerow({
                    "split": split,
                    "line_number": line_number,
                    "source_tokens": "",
                    "target_tokens": "",
                    "symmetric_ratio": "",
                    "reason": "UNMATCHED_RECORD",
                    "source": (
                        "" if source_raw is SENTINEL
                        else source_raw.rstrip("\r\n")
                    ),
                    "target": (
                        "" if target_raw is SENTINEL
                        else target_raw.rstrip("\r\n")
                    ),
                })

                continue

            # Normalize text
            source = clean_text(source_raw)
            target = clean_text(target_raw)

            # Detect empty pairs
            if not source or not target:

                stats["empty_pairs"] += 1

                excluded_writer.writerow({
                    "split": split,
                    "line_number": line_number,
                    "source_tokens": "",
                    "target_tokens": "",
                    "symmetric_ratio": "",
                    "reason": "EMPTY_PAIR",
                    "source": source,
                    "target": target,
                })

                continue

            stats["valid_pairs"] += 1

            # Calculate token lengths
            source_tokens = token_length(
                tokenizer,
                source
            )

            target_tokens = token_length(
                tokenizer,
                target
            )

            ratio = symmetric_length_ratio(
                source_tokens,
                target_tokens
            )

            # Evaluate filtering conditions
            exceeds_length = (
                source_tokens > MAX_TOKENS
                or target_tokens > MAX_TOKENS
            )

            high_ratio = ratio > MAX_RATIO

            common_record = {
                "split": split,
                "line_number": line_number,
                "source_tokens": source_tokens,
                "target_tokens": target_tokens,
                "symmetric_ratio": (
                    round(ratio, 4)
                    if ratio != float("inf")
                    else "inf"
                ),
                "source": source,
                "target": target,
            }

            # Rule 1: Excessive sequence length
            if exceeds_length:

                stats["exceeds_max_length"] += 1

                excluded_writer.writerow({
                    **common_record,
                    "reason": "EXCEEDS_MAX_LENGTH",
                })

                continue

            # Rule 2: High length ratio
            if high_ratio:

                stats["high_ratio_review"] += 1

                review_writer.writerow({
                    **common_record,
                    "review_status": "PENDING",
                    "review_decision": "",
                    "review_notes": "",
                })

                continue

            # Rule 3: Retain eligible pair
            stats["retained_eligible"] += 1

            if split == "train":

                train_source_writer.write(
                    source + "\n"
                )

                train_target_writer.write(
                    target + "\n"
                )

                stats["written_to_filtered_train"] += 1

    # Verify processing consistency
    classified_records = (
        stats["empty_pairs"]
        + stats["unmatched_records"]
        + stats["exceeds_max_length"]
        + stats["high_ratio_review"]
        + stats["retained_eligible"]
    )

    if classified_records != stats["total_records"]:
        raise RuntimeError(
            f"Record accounting mismatch in {split}: "
            f"{classified_records} classified versus "
            f"{stats['total_records']} total."
        )

    return stats


# INPUT VALIDATION
def validate_input_files(paths: list[Path]) -> list[Path]:
    """Validate input files and return their resolved paths."""

    resolved_paths = []

    for path in paths:

        resolved = path.resolve()

        if not resolved.is_file():
            raise FileNotFoundError(
                f"Required input file does not exist: {resolved}"
            )

        resolved_paths.append(resolved)

    return resolved_paths


# MAIN
def main() -> None:

    parser = argparse.ArgumentParser(
        description="Audit and filter parallel translation data."
    )

    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=DEFAULT_TOKENIZER
    )

    parser.add_argument(
        "--train-source",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--train-target",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--validation-source",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--validation-target",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--test-source",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--test-target",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    # Validate tokenizer
    tokenizer_path = args.tokenizer.resolve()

    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}"
        )

    # Validate all dataset files before creating outputs
    input_paths = validate_input_files([
        args.train_source,
        args.train_target,
        args.validation_source,
        args.validation_target,
        args.test_source,
        args.test_target,
    ])

    (
        train_source_path,
        train_target_path,
        validation_source_path,
        validation_target_path,
        test_source_path,
        test_target_path,
    ) = input_paths

    print("Loading tokenizer...")

    tokenizer = Tokenizer.from_file(
        str(tokenizer_path)
    )

    # Prepare output directory
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    excluded_path = OUTPUT_DIR / "excluded_pairs.csv"
    review_path = OUTPUT_DIR / "review_candidates.csv"

    train_source_output = OUTPUT_DIR / "filtered_train.en"
    train_target_output = OUTPUT_DIR / "filtered_train.fr"

    report_path = OUTPUT_DIR / "quality_report.json"

    final_output_paths = [
        excluded_path.resolve(),
        review_path.resolve(),
        train_source_output.resolve(),
        train_target_output.resolve(),
        report_path.resolve(),
    ]

    if set(input_paths) & set(final_output_paths):
        raise ValueError(
            "An input dataset cannot also be an output file. "
            "Choose different output paths."
        )

    # CSV schemas
    excluded_fields = [
        "split",
        "line_number",
        "source_tokens",
        "target_tokens",
        "symmetric_ratio",
        "reason",
        "source",
        "target",
    ]

    review_fields = [
        "split",
        "line_number",
        "source_tokens",
        "target_tokens",
        "symmetric_ratio",
        "source",
        "target",
        "review_status",
        "review_decision",
        "review_notes",
    ]

    all_stats = {}

    # Temporary output paths
    temporary_paths = {
        excluded_path: OUTPUT_DIR / "excluded_pairs.tmp.csv",
        review_path: OUTPUT_DIR / "review_candidates.tmp.csv",
        train_source_output: OUTPUT_DIR / "filtered_train.tmp.en",
        train_target_output: OUTPUT_DIR / "filtered_train.tmp.fr",
        report_path: OUTPUT_DIR / "quality_report.tmp.json",
    }

    try:

        # Manage all output files safely
        with ExitStack() as stack:

            excluded_file, excluded_writer = open_csv_writer(
                temporary_paths[excluded_path],
                excluded_fields
            )

            review_file, review_writer = open_csv_writer(
                temporary_paths[review_path],
                review_fields
            )

            stack.callback(excluded_file.close)
            stack.callback(review_file.close)

            train_source_file = stack.enter_context(
                temporary_paths[train_source_output].open(
                    "w",
                    encoding="utf-8"
                )
            )

            train_target_file = stack.enter_context(
                temporary_paths[train_target_output].open(
                    "w",
                    encoding="utf-8"
                )
            )

            # Define processing splits
            split_arguments = [
                (
                    "train",
                    train_source_path,
                    train_target_path,
                    train_source_file,
                    train_target_file,
                ),
                (
                    "validation",
                    validation_source_path,
                    validation_target_path,
                    None,
                    None,
                ),
                (
                    "test",
                    test_source_path,
                    test_target_path,
                    None,
                    None,
                ),
            ]

            # Process all splits
            for (
                split,
                source_path,
                target_path,
                source_writer,
                target_writer,
            ) in split_arguments:

                print(f"\nProcessing {split}...")

                stats = process_split(
                    split=split,
                    source_path=source_path,
                    target_path=target_path,
                    tokenizer=tokenizer,
                    excluded_writer=excluded_writer,
                    review_writer=review_writer,
                    train_source_writer=source_writer,
                    train_target_writer=target_writer,
                )

                all_stats[split] = stats

                print(
                    json.dumps(
                        stats,
                        indent=4
                    )
                )

        # Create quality report
        report = {
            "policy": {
                "max_content_tokens_per_side": MAX_TOKENS,
                "max_symmetric_length_ratio": MAX_RATIO,
                "special_tokens_included_in_length": False,
                "high_ratio_policy": "Manual review; held out",
                "validation_test_policy": (
                    "Audit only; originals unchanged"
                ),
            },
            "tokenizer": str(tokenizer_path),
            "splits": all_stats,
        }

        with temporary_paths[report_path].open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

        # Commit completed outputs

        # Files are only promoted after successful processing.
        # Existing final outputs are preserved if processing fails.

        for final_path, temporary_path in temporary_paths.items():

            os.replace(
                temporary_path,
                final_path
            )

    except Exception:

        # Remove incomplete temporary files.
        for temporary_path in temporary_paths.values():

            if temporary_path.exists():
                temporary_path.unlink()

        raise

    # Final summary
    print("\n" + "=" * 65)
    print("CORPUS QUALITY FILTERING COMPLETED")
    print("=" * 65)

    print(f"Excluded manifest: {excluded_path}")
    print(f"Review candidates: {review_path}")
    print(f"Quality report: {report_path}")

    print(
        f"Filtered training source: {train_source_output}"
    )

    print(
        f"Filtered training target: {train_target_output}"
    )

    print("\nOriginal validation and test files were not modified.")

    print("\nProcessing summary:")

    for split, stats in all_stats.items():

        print(
            f"{split.capitalize():12} "
            f"Total={stats['total_records']:,} | "
            f"Retained={stats['retained_eligible']:,} | "
            f"Excluded={stats['exceeds_max_length']:,} | "
            f"Review={stats['high_ratio_review']:,}"
        )


if __name__ == "__main__":
    main()
