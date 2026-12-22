from __future__ import annotations

import math

import torch
import torch.nn as nn

class TokenEmbedding(nn.Module):
    """
    Trainable token embedding layer for the Transformer.
    
    Input:
        input_ids: (B, L)
        
    Output:
        embeddings: (B, L, D)

    Where    
        B = Batch Size
        L = Sequence length
        D = Embedding dimension
    """

    def __init__(
            self,
            vocab_size,
            d_model,
            padding_idx=0,
            scale_embeddings=True
    ):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if not 0 <= padding_idx < vocab_size:
            raise ValueError(
                "padding_idx must be within vocabulary range."
            )

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.padding_idx = padding_idx
        self.scale_embeddings = scale_embeddings

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx,
        )

        self.scale = math.sqrt(d_model) if scale_embeddings else 1.0
        self.reset_parameters()

    def reset_parameters(self):
        """
        Initialise embeddings using a normal distribution.

        The padding embedding is explicitly initialised to zero.        
        """

        nn.init.normal_(
            self.embedding.weight,
            mean=0.0,
            std=self.d_model ** -0.5,
        )

        with torch.no_grad():
            self.embedding.weight[self.padding_idx].zero_()

    def forward(self, input_ids):
        """
        Convert token IDs into scaled dense embeddings.
        """

        if input_ids.ndim != 2:
            raise ValueError(
                f"Expeted input shape (B, L), got {tuple(input_ids.shape)}"
            )

        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long.")

        if input_ids.numel() > 0:
            if input_ids.min() < 0 or input_ids.max() >= self.vocab_size:
                raise ValueError("Token ID outside vocabulary range.")

        embeddings = self.embedding(input_ids)

        return embeddings * self.scale


class TransformerInputEmbedding(nn.Module):
    """Combine token embeddings and positional encoding.
    
    Input:
        input_ids: (B, L)

    Output:
        representations: (B, L, D)    
    """

    def __init__(self, token_embedding, positional_encoding):
        super().__init__()

        self.token_embedding = token_embedding
        self.positional_encoding = positional_encoding

    def forward(self, input_ids, position_offset=0):

        embeddings = self.token_embedding(input_ids)
        embeddings = self.positional_encoding(
            embeddings, position_offset=position_offset
        )


        return embeddings