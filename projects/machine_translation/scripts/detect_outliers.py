# python - <<'PY'
from pathlib import Path
from tokenizers import Tokenizer

root = Path.cwd()

tokenizer = Tokenizer.from_file(
    str(root / "model_artifacts/metadata/tokenizer/shared_bpe_tokenizer.json")
)

splits = {
    "train": (
        "opus.en-fr-train.en",
        "opus.en-fr-train.fr",
    ),
    "validation": (
        "opus.en-fr-dev.en",
        "opus.en-fr-dev.fr",
    ),
    "test": (
        "opus.en-fr-test.en",
        "opus.en-fr-test.fr",
    ),
}

data_dir = root / "data/raw/opus-100-corpus"

for split, (src_name, tgt_name) in splits.items():
    print(f"\n{'=' * 70}")
    print(f"{split.upper()} — LONGEST SENTENCE PAIRS")
    print("=" * 70)

    source_path = data_dir / src_name
    target_path = data_dir / tgt_name

    records = []

    with source_path.open(encoding="utf-8") as src, \
         target_path.open(encoding="utf-8") as tgt:

        for line_number, (source, target) in enumerate(
            zip(src, tgt), start=1
        ):
            source = source.strip()
            target = target.strip()

            source_length = len(tokenizer.encode(source).ids)
            target_length = len(tokenizer.encode(target).ids)

            if source_length > 256 or target_length > 256:
                records.append({
                    "line": line_number,
                    "source_tokens": source_length,
                    "target_tokens": target_length,
                    "source": source,
                    "target": target,
                })

    records.sort(
        key=lambda x: max(x["source_tokens"], x["target_tokens"]),
        reverse=True,
    )

    for record in records[:5]:
        print(f"\nLine: {record['line']}")
        print(f"English tokens: {record['source_tokens']}")
        print(f"French tokens: {record['target_tokens']}")
        print(f"English: {record['source'][:1000]}")
        print(f"French: {record['target'][:1000]}")