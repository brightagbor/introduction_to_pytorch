
from pathlib import Path
import json

from transformer_nmt.data.artifacts import (
    verify_frozen_artifacts,
)

from transformer_nmt.data.tokenizer import (
    load_tokenizer,
    get_special_token_ids,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_PATH = (
    PROJECT_ROOT
    / "model_artifacts"
    / "metadata"
    / "tokenizer_filtered_v1"
    / "shared_bpe_tokenizer.json"
)


def main():

    print("\nVerifying frozen artifacts...\n")

    report = verify_frozen_artifacts(
        PROJECT_ROOT
    )

    print("[OK] Frozen artifact checksums verified.")

    print("[OK] Tokenizer provenance verified.")

    tokenizer = load_tokenizer(
        TOKENIZER_PATH
    )

    special_ids = get_special_token_ids(
        tokenizer
    )

    print("\nTokenizer information")
    print("---------------------")

    print(
        "Vocabulary size:",
        tokenizer.get_vocab_size(),
    )

    print(
        "Special token IDs:",
        special_ids,
    )

    print("\nVerification summary")

    print(
        json.dumps(
            report,
            indent=4,
        )
    )


if __name__ == "__main__":
    main()
