from __future__ import annotations

import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from the original Transformer.
    
    Input:
        embeddings: (B, L, D)
        
    Output:
        embeddings + potisional_encoding: (B, L, D)
    
    Supports an optional potision offset for future increment
    decoder inference.
    """

    def __init__(self, d_model, max_len=1024, dropout=0.1):
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive")

        if max_len <= 0:
            raise ValueError("max_len msut be positive")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1].")

        self.d_model = d_model
        self.max_len = max_len

        # Position indices: (max_len, 1)
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)

        # Dimension indices: (ceil(d_model / 2), )
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32,)
            * (-math.log(10000.0) / d_model)
        )

        # Positional encoding matrix: (max_len, d_model)
        positional_encoding = torch.zeros(
            max_len, d_model, dtype=torch.float32)

        # Even dimension use sine.
        positional_encoding[:, 0::2] = torch.sin(
            positions * div_term
        )

        # Odd dimension use cosine.
        positional_encoding[:, 1::2] = torch.cos(
            positions * div_term[: positional_encoding[:, 1::2].shape[1]]
        )

        # Add batch dimension: (1, max_len, d_model)
        positional_encoding = positional_encoding.unsqueeze(0)

        # Fixed positional encodings are not trainable parameters
        self.register_buffer(
            "positional_encoding",
            positional_encoding,
            persistent=False
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        embeddings: torch.Tensor,
        position_offset: int = 0,
    ) -> torch.Tensor:
        """
        Add sinusoidal positional encodings to token embeddings.

        Args:
            embeddings:
                Tensor of shape (batch_size, sequence_length, d_model).

            position_offset:
                Starting position in the positional encoding table.

        Returns:
            Tensor of shape (batch_size, sequence_length, d_model).
        """

        if embeddings.ndim != 3:
            raise ValueError(
                "embeddings must have shape (batch_size, sequence_length, d_model)."
            )

        if embeddings.size(-1) != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, "
                f"got {embeddings.size(-1)}."
            )

        if not isinstance(position_offset, int) or isinstance(position_offset, bool):
            raise TypeError("position_offset must be an integer.")

        if position_offset < 0:
            raise ValueError("position_offset cannot be negative.")

        sequence_length = embeddings.size(1)

        end_position = position_offset + sequence_length

        if end_position > self.max_len:
            raise ValueError(
                f"Requested positions [{position_offset}, {end_position}) "
                f"exceed maximum positional encoding length {self.max_len}."
            )

        positional_encoding = self.positional_encoding[
            :, position_offset:end_position, :
        ]

        positional_encoding = positional_encoding.to(
            dtype=embeddings.dtype
        )

        embeddings = embeddings + positional_encoding

        return self.dropout(embeddings)