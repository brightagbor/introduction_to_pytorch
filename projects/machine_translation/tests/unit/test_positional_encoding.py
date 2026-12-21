
import pytest
import torch

from transformer_nmt.models.positional_encoding import (
    SinusoidalPositionalEncoding,
)


@pytest.fixture
def positional_encoding():
    return SinusoidalPositionalEncoding(
        d_model=512,
        max_len=1024,
        dropout=0.0,
    )


def test_positional_encoding_shape(positional_encoding):
    embeddings = torch.randn(4, 20, 512)

    output = positional_encoding(embeddings)

    assert output.shape == (4, 20, 512)


def test_first_position_sinusoidal_values(positional_encoding):
    embeddings = torch.zeros(1, 1, 512)

    output = positional_encoding(embeddings)

    # At position zero:
    # sin(0) = 0
    # cos(0) = 1

    assert torch.allclose(
        output[0, 0, 0::2],
        torch.zeros(256),
        atol=1e-6,
    )

    assert torch.allclose(
        output[0, 0, 1::2],
        torch.ones(256),
        atol=1e-6,
    )


def test_positional_encoding_is_not_trainable(
    positional_encoding,
):
    assert len(list(positional_encoding.parameters())) == 0


def test_positional_encoding_is_registered_buffer(
    positional_encoding,
):
    assert "positional_encoding" in dict(
        positional_encoding.named_buffers()
    )


def test_position_offset(positional_encoding):
    embeddings = torch.zeros(1, 5, 512)

    full_output = positional_encoding(embeddings)

    offset_output = positional_encoding(
        embeddings[:, :2, :],
        position_offset=3,
    )

    assert torch.allclose(
        offset_output,
        full_output[:, 3:5, :],
    )


def test_maximum_length_exceeded(positional_encoding):
    embeddings = torch.randn(1, 1025, 512)

    with pytest.raises(ValueError):
        positional_encoding(embeddings)


def test_invalid_embedding_dimension():
    positional_encoding = SinusoidalPositionalEncoding(
        d_model=512,
        dropout=0.0,
    )

    embeddings = torch.randn(1, 10, 256)

    with pytest.raises(ValueError):
        positional_encoding(embeddings)


def test_odd_embedding_dimension():
    positional_encoding = SinusoidalPositionalEncoding(
        d_model=7,
        max_len=32,
        dropout=0.0,
    )

    embeddings = torch.randn(2, 10, 7)

    output = positional_encoding(embeddings)

    assert output.shape == (2, 10, 7)
