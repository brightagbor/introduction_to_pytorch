from pathlib import Path
from itertools import zip_longest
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

tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

SPLITS = {
    "train": ("opus.en-fr-train.en", "opus.en-fr-train.fr"),
    "validation": ("opus.en-fr-dev.en", "opus.en-fr-dev.fr"),
    "test": ("opus.en-fr-test.en", "opus.en-fr-test.fr"),
}

MAX_CONTENT_LENGTH = 256
RATIO_THRESHOLD = 5
SENTINEL = object()

for split, (source_name, target_name) in SPLITS.items():

    candidates = []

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
                raise ValueError(f"Unmatched lines in {split}")

            source = source.strip()
            target = target.strip()

            if not source or not target:
                continue

            source_length = len(
                tokenizer.encode(source, add_special_tokens=False).ids
            )

            target_length = len(
                tokenizer.encode(target, add_special_tokens=False).ids
            )

            maximum = max(source_length, target_length)
            minimum = min(source_length, target_length)

            ratio = maximum / max(minimum, 1)

            if (
                maximum <= MAX_CONTENT_LENGTH
                and ratio > RATIO_THRESHOLD
            ):
                candidates.append({
                    "line": line_number,
                    "source_length": source_length,
                    "target_length": target_length,
                    "ratio": ratio,
                    "source": source,
                    "target": target,
                })

    candidates.sort(
        key=lambda item: item["ratio"],
        reverse=True,
    )

    print(f"\n{'=' * 75}")
    print(f"{split.upper()} — LENGTH-RATIO OUTLIERS")
    print(f"Eligible pairs: {len(candidates):,}")
    print("=" * 75)

    for item in candidates[:10]:
        print(f"\nLine: {item['line']}")
        print(f"English tokens: {item['source_length']}")
        print(f"French tokens: {item['target_length']}")
        print(f"Symmetric length ratio: {item['ratio']:.2f}")
        print(f"English: {item['source'][:700]}")
        print(f"French: {item['target'][:700]}")