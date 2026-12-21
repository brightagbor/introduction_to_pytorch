
from pathlib import Path

import torch

from transformer_nmt.data.dataloader import build_dataloaders

from transformer_nmt.models.embeddings import (
    TokenEmbedding,
    TransformerInputEmbedding,
)

from transformer_nmt.models.positional_encoding import (
    SinusoidalPositionalEncoding,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

STORAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "tokenized"
    / "tokenizer_filtered_v1"
    / "v1"
)


def main():

    # Configuration
    vocab_size = 16000
    d_model = 512
    max_len = 1024
    batch_size = 4

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("DEVICE")
    print("------")
    print(device)

    # Load actual DataLoader
    dataloaders = build_dataloaders(
        storage_dir=STORAGE_DIR,
        batch_size=batch_size,
        num_workers=0,
        seed=42,
    )

    batch = next(iter(dataloaders["train"]))

    source_ids = batch["source_ids"].to(device)
    decoder_input_ids = batch["decoder_input_ids"].to(device)

    # Create shared token embedding
    token_embedding = TokenEmbedding(
        vocab_size=vocab_size,
        d_model=d_model,
        padding_idx=0,
    )

    # Create positional encoding
    positional_encoding = SinusoidalPositionalEncoding(
        d_model=d_model,
        max_len=max_len,
        dropout=0.0,
    )

    # Create combined input embedding
    input_embedding = TransformerInputEmbedding(
        token_embedding=token_embedding,
        positional_encoding=positional_encoding,
    )

    input_embedding = input_embedding.to(device)

    # Forward pass
    with torch.no_grad():

        source_embeddings = input_embedding(source_ids)

        decoder_embeddings = input_embedding(
            decoder_input_ids
        )

    # Inspect tensor dimensions
    print("\nSOURCE EMBEDDING")
    print("----------------")

    print("Source IDs:", tuple(source_ids.shape))

    print(
        "Source embeddings:",
        tuple(source_embeddings.shape),
    )

    print("\nDECODER EMBEDDING")
    print("-----------------")

    print(
        "Decoder input IDs:",
        tuple(decoder_input_ids.shape),
    )

    print(
        "Decoder embeddings:",
        tuple(decoder_embeddings.shape),
    )

    # Parameter information
    print("\nPARAMETER INFORMATION")
    print("---------------------")

    total_parameters = sum(
        parameter.numel()
        for parameter in token_embedding.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in token_embedding.parameters()
        if parameter.requires_grad
    )

    print("Embedding parameters:", total_parameters)

    print("Trainable parameters:", trainable_parameters)

    print(
        "Positional encoding parameters:",
        sum(
            parameter.numel()
            for parameter in positional_encoding.parameters()
        ),
    )

    # Verify shared embedding
    print("\nSHARED EMBEDDING CHECK")
    print("----------------------")

    print(
        "Encoder and decoder use the same embedding object:",
        input_embedding.token_embedding
        is token_embedding,
    )

    # Numerical inspection
    print("\nNUMERICAL INSPECTION")
    print("--------------------")

    print(
        "First source embedding:",
        source_embeddings[0, 0, :10].cpu().tolist(),
    )

    print(
        "First decoder embedding:",
        decoder_embeddings[0, 0, :10].cpu().tolist(),
    )

    # Assertions
    assert source_embeddings.shape == (
        source_ids.shape[0],
        source_ids.shape[1],
        d_model,
    )

    assert decoder_embeddings.shape == (
        decoder_input_ids.shape[0],
        decoder_input_ids.shape[1],
        d_model,
    )

    assert total_parameters == vocab_size * d_model

    print("\nAll embedding inspection checks passed.")


if __name__ == "__main__":
    main()
