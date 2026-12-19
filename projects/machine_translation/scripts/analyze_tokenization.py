
from pathlib import Path
import yaml

from transformer_nmt.data.tokenizer import load_tokenizer
from transformer_nmt.data.token_analysis import (
    analyze_parallel_corpus,
)


ROOT = Path(__file__).resolve().parents[1]
# print(f"\nProject Root {ROOT}")

def main():

    with (ROOT / "configs/data_config.yaml").open() as file:
        config = yaml.safe_load(file)

    tokenizer_path = (
        ROOT
        / config["tokenizer"]["output"]["tokenizer"]
    )

    tokenizer = load_tokenizer(tokenizer_path)

    for split in ["train", "validation", "test"]:

        print(f"\nAnalyzing {split.upper()} dataset...")

        split_config = config["dataset"][split]

        source = ROOT / split_config["source"]
        target = ROOT / split_config["target"]

        output_dir = (
            ROOT / "reports/tokenization" / split
        )

        results = analyze_parallel_corpus(
            tokenizer=tokenizer,
            source_path=source,
            target_path=target,
            output_dir=output_dir,
        )

        print(f"Sentence pairs: {results['dataset_size']}")

        print(
            "English median:",
            results["source"]["statistics"]["median"],
        )

        print(
            "French median:",
            results["target"]["statistics"]["median"],
        )

        print(
            "English 99th percentile:",
            results["source"]["statistics"]["percentiles"]["99"],
        )

        print(
            "French 99th percentile:",
            results["target"]["statistics"]["percentiles"]["99"],
        )

        print(f"Reports saved to: {output_dir}")


if __name__ == "__main__":
    main()
