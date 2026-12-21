
import pytest
import torch

from transformer_nmt.data.collator import TranslationCollator


@pytest.fixture
def collator():
    return TranslationCollator(
        pad_id=0,
        bos_id=2,
        eos_id=3,
        label_pad_id=-100,
    )


def make_example(source, target):
    return {
        "source_ids": torch.tensor(source, dtype=torch.long),
        "target_ids": torch.tensor(target, dtype=torch.long),
    }


def test_dynamic_padding_shapes(collator):

    batch = [
        make_example(
            [10, 20, 3],
            [2, 11, 12, 3],
        ),
        make_example(
            [15, 16, 17, 3],
            [2, 21, 3],
        ),
        make_example(
            [30, 3],
            [2, 31, 32, 33, 3],
        ),
    ]

    result = collator(batch)

    assert result["source_ids"].shape == (3, 4)
    assert result["source_attention_mask"].shape == (3, 4)

    assert result["decoder_input_ids"].shape == (3, 4)
    assert result["decoder_attention_mask"].shape == (3, 4)

    assert result["labels"].shape == (3, 4)


def test_source_padding_and_attention_mask(collator):

    batch = [
        make_example(
            [10, 20, 3],
            [2, 11, 3],
        ),
        make_example(
            [15, 16, 17, 3],
            [2, 21, 22, 3],
        ),
    ]

    result = collator(batch)

    expected_source = torch.tensor([
        [10, 20, 3, 0],
        [15, 16, 17, 3],
    ])

    expected_mask = torch.tensor([
        [1, 1, 1, 0],
        [1, 1, 1, 1],
    ])

    assert torch.equal(
        result["source_ids"],
        expected_source,
    )

    assert torch.equal(
        result["source_attention_mask"],
        expected_mask,
    )


def test_target_shift_and_label_padding(collator):

    batch = [
        make_example(
            [10, 3],
            [2, 11, 12, 3],
        ),
        make_example(
            [20, 3],
            [2, 21, 3],
        ),
    ]

    result = collator(batch)

    expected_decoder_input = torch.tensor([
        [2, 11, 12],
        [2, 21, 0],
    ])

    expected_labels = torch.tensor([
        [11, 12, 3],
        [21, 3, -100],
    ])

    assert torch.equal(
        result["decoder_input_ids"],
        expected_decoder_input,
    )

    assert torch.equal(
        result["labels"],
        expected_labels,
    )


def test_decoder_attention_mask(collator):

    batch = [
        make_example(
            [10, 3],
            [2, 11, 3],
        ),
        make_example(
            [20, 3],
            [2, 21, 22, 3],
        ),
    ]

    result = collator(batch)

    expected_mask = torch.tensor([
        [1, 1, 0],
        [1, 1, 1],
    ])

    assert torch.equal(
        result["decoder_attention_mask"],
        expected_mask,
    )


def test_tensor_dtypes(collator):

    batch = [
        make_example(
            [10, 3],
            [2, 11, 3],
        ),
    ]

    result = collator(batch)

    for key, tensor in result.items():

        assert tensor.dtype == torch.long, key


def test_empty_batch_raises_error(collator):

    with pytest.raises(ValueError):
        collator([])


def test_invalid_source_eos_raises_error(collator):

    batch = [
        make_example(
            [10, 20],
            [2, 11, 3],
        ),
    ]

    with pytest.raises(ValueError, match="source must end with EOS"):
        collator(batch)


def test_invalid_target_bos_raises_error(collator):

    batch = [
        make_example(
            [10, 3],
            [11, 12, 3],
        ),
    ]

    with pytest.raises(ValueError, match="target must begin with BOS"):
        collator(batch)


def test_invalid_target_eos_raises_error(collator):

    batch = [
        make_example(
            [10, 3],
            [2, 11, 12],
        ),
    ]

    with pytest.raises(ValueError, match="target must end with EOS"):
        collator(batch)
