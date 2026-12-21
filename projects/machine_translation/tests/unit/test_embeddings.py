
import pytest
import torch

from transformer_nmt.models.embeddings import TokenEmbedding


@pytest.fixture
def embedding():
    return TokenEmbedding(
        vocab_size=16000,
        d_model=512,
        padding_idx=0,
    )


def test_embedding_output_shape(embedding):
    input_ids = torch.randint(1, 16000, (4, 20))

    output = embedding(input_ids)

    assert output.shape == (4, 20, 512)


def test_embedding_scaling(embedding):
    input_ids = torch.tensor([[10, 20, 30]])

    output = embedding(input_ids)

    expected = (
        embedding.embedding(input_ids)
        * (512 ** 0.5)
    )

    assert torch.allclose(output, expected)


def test_padding_embedding_is_zero(embedding):
    padding_vector = embedding.embedding.weight[0]

    assert torch.all(padding_vector == 0)


def test_padding_output_is_zero(embedding):
    input_ids = torch.tensor([[10, 0, 20]])

    output = embedding(input_ids)

    assert torch.all(output[:, 1, :] == 0)


def test_padding_embedding_receives_no_gradient(embedding):
    input_ids = torch.tensor([[10, 0, 20]])

    output = embedding(input_ids)

    loss = output.sum()
    loss.backward()

    padding_gradient = embedding.embedding.weight.grad[0]

    assert torch.all(padding_gradient == 0)


def test_embedding_requires_long_input(embedding):
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.float32)

    with pytest.raises(TypeError):
        embedding(input_ids)


def test_invalid_token_id_raises_error(embedding):
    input_ids = torch.tensor([[1, 16000]])

    with pytest.raises(ValueError):
        embedding(input_ids)
