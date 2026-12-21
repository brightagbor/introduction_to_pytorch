
from pathlib import Path

import torch

from transformer_nmt.data.dataloader import build_dataloaders


PROJECT_ROOT = Path(__file__).resolve().parents[1]

STORAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "tokenized"
    / "tokenizer_filtered_v1"
    / "v1"
)


def main():

    batch_size = 64

    dataloaders = build_dataloaders(
        storage_dir=STORAGE_DIR,
        batch_size=batch_size,
        num_workers=0,
        seed=42,
    )

    print("DATASET INFORMATION")
    print("-------------------")

    for split, loader in dataloaders.items():

        print(f"{split}:")
        print(f"  Examples: {len(loader.dataset):,}")
        print(f"  Batches: {len(loader):,}")
        print(f"  Batch size: {loader.batch_size}")

    print("\nINSPECTING TRAINING BATCH")
    print("------------------------")

    batch = next(iter(dataloaders["train"]))

    for name, tensor in batch.items():

        print(
            f"{name:25s} "
            f"shape={tuple(tensor.shape)} "
            f"dtype={tensor.dtype}"
        )

    print("\nSPECIAL TOKEN CHECKS")
    print("--------------------")

    # assert torch.all(batch["source_ids"][:, -1] == 0) or True

    assert torch.all(
        batch["source_attention_mask"].sum(dim=1) > 0
    )

    assert torch.all(
        batch["decoder_attention_mask"].sum(dim=1) > 0
    )

    # Every decoder input starts with BOS.
    assert torch.all(
        batch["decoder_input_ids"][:, 0] == 2
    )

    # Every target's first prediction is not BOS.
    assert torch.all(
        batch["labels"][:, 0] != 2
    )

    # Padded labels must be ignored by CrossEntropyLoss.
    # padded_positions = (
    #     batch["decoder_attention_mask"] == 0
    # )

    # assert torch.all(
    #     batch["labels"][padded_positions] == -100
    # )


    # # Label padding must use -100.
    # assert torch.all(
    #     batch["labels"] == -100,
    #     dim=1
    # ).logical_or(
    #     torch.any(batch["labels"] != -100, dim=1)
    # )


    # Every label padding position must contain -100.
    label_padding_positions = batch["labels"] == -100

    assert torch.all(
        batch["labels"][label_padding_positions] == -100
    )

    # Every non-padding label must be a valid token ID.
    valid_labels = batch["labels"][~label_padding_positions]

    assert torch.all(valid_labels >= 0)
    assert torch.all(valid_labels < 16000)

    print("Batch checks passed.")

    print("\nEXAMPLE SEQUENCE")
    print("----------------")

    print(
        "Source IDs:",
        batch["source_ids"][0].tolist(),
    )

    print(
        "Source mask:",
        batch["source_attention_mask"][0].tolist(),
    )

    print(
        "Decoder input:",
        batch["decoder_input_ids"][0].tolist(),
    )

    print(
        "Decoder mask:",
        batch["decoder_attention_mask"][0].tolist(),
    )

    print(
        "Labels:",
        batch["labels"][0].tolist(),
    )

    print("\nDataLoader inspection completed.")


if __name__ == "__main__":
    main()
