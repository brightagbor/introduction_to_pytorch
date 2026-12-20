from pathlib import Path
from itertools import zip_longest
import csv

from tokenizers import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "model_artifacts"
    / "metadata"
    / "tokenizer"
    / "shared_bpe_tokenizer.json"
)

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "opus-100-corpus"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "data_quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

SPLITS = {
    "train": ("opus.en-fr-train.en", "opus.en-fr-train.fr"),
    "validation": ("opus.en-fr-dev.en", "opus.en-fr-dev.fr"),
    "test": ("opus.en-fr-test.en", "opus.en-fr-test.fr"),
}

MAX_LENGTH = 256
RATIO_THRESHOLD = 5

SENTINEL = object()

output_path = OUTPUT_DIR / "quality_candidates.csv"

with output_path.open(
    "w",
    newline="",
    encoding="utf-8",
) as output_file:

    fieldnames = [
        "split",
        "line_number",
        "source_tokens",
        "target_tokens",
        "symmetric_ratio",
        "flags",
        "source",
        "target",
    ]

    writer = csv.DictWriter(
        output_file,
        fieldnames=fieldnames,
    )
    writer.writeheader()

    for split, (source_name, target_name) in SPLITS.items():

        count = 0

        with (
            (DATA_DIR / source_name).open(encoding="utf-8") as source_file,
            (DATA_DIR / target_name).open(encoding="utf-8") as target_file,
        ):

            for line_number, (source, target) in enumerate(
                zip_longest(
                    source_file,
                    target_file,
                    fillvalue=SENTINEL,
                ),
                start=1,
            ):

                if source is SENTINEL or target is SENTINEL:
                    raise ValueError(
                        f"Unmatched lines in {split}"
                    )

                source = source.strip()
                target = target.strip()

                if not source or not target:
                    continue

                source_length = len(
                    tokenizer.encode(source).ids
                )
                target_length = len(
                    tokenizer.encode(target).ids
                )

                ratio = max(
                    source_length,
                    target_length,
                ) / max(
                    min(source_length, target_length),
                    1,
                )

                flags = []

                if max(source_length, target_length) > MAX_LENGTH:
                    flags.append("EXCEEDS_MAX_LENGTH")

                if ratio > RATIO_THRESHOLD:
                    flags.append("HIGH_LENGTH_RATIO")

                if flags:
                    writer.writerow({
                        "split": split,
                        "line_number": line_number,
                        "source_tokens": source_length,
                        "target_tokens": target_length,
                        "symmetric_ratio": round(ratio, 3),
                        "flags": "|".join(flags),
                        "source": source,
                        "target": target,
                    })

                    count += 1

        print(f"{split}: exported {count:,} candidates")

print(f"\nSaved report: {output_path}")