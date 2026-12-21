
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass
class TranslationCollator:
    """
    Dynamically pad a batch of English-French examples.

    Dataset target format:
        [BOS, y1, y2, ..., yn, EOS]

    Returned target format:
        decoder_input_ids:
            [BOS, y1, y2, ..., yn]

        labels:
            [y1, y2, ..., yn, EOS]

    Padding:
        Source and decoder inputs: PAD token ID.
        Labels: -100, ignored by CrossEntropyLoss.
    """

    pad_id: int = 0
    bos_id: int = 2
    eos_id: int = 3
    label_pad_id: int = -100

    def __call__(
        self,
        batch: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:

        if not batch:
            raise ValueError("Cannot collate an empty batch.")

        source_sequences = []
        decoder_sequences = []
        label_sequences = []

        for example_index, example in enumerate(batch):

            source_ids = example["source_ids"]
            target_ids = example["target_ids"]

            if source_ids.ndim != 1 or target_ids.ndim != 1:
                raise ValueError(
                    f"Example {example_index}: sequences must be 1D."
                )

            if source_ids.numel() < 1:
                raise ValueError(
                    f"Example {example_index}: empty source sequence."
                )

            if target_ids.numel() < 2:
                raise ValueError(
                    f"Example {example_index}: target must contain "
                    "at least BOS and EOS."
                )

            if source_ids[-1].item() != self.eos_id:
                raise ValueError(
                    f"Example {example_index}: source must end with EOS."
                )

            if target_ids[0].item() != self.bos_id:
                raise ValueError(
                    f"Example {example_index}: target must begin with BOS."
                )

            if target_ids[-1].item() != self.eos_id:
                raise ValueError(
                    f"Example {example_index}: target must end with EOS."
                )

            # Teacher forcing:
            #
            # Full target:    [BOS, y1, y2, EOS]
            # Decoder input:  [BOS, y1, y2]
            # Labels:         [y1, y2, EOS]

            decoder_input = target_ids[:-1]
            labels = target_ids[1:]

            source_sequences.append(source_ids)
            decoder_sequences.append(decoder_input)
            label_sequences.append(labels)

        # Dynamic right-padding.

        source_ids = pad_sequence(
            source_sequences,
            batch_first=True,
            padding_value=self.pad_id,
        )

        decoder_input_ids = pad_sequence(
            decoder_sequences,
            batch_first=True,
            padding_value=self.pad_id,
        )

        labels = pad_sequence(
            label_sequences,
            batch_first=True,
            padding_value=self.label_pad_id,
        )

        # 1 = valid token, 0 = padding.

        source_attention_mask = (
            source_ids != self.pad_id
        ).long()

        decoder_attention_mask = (
            decoder_input_ids != self.pad_id
        ).long()

        return {
            "source_ids": source_ids,
            "source_attention_mask": source_attention_mask,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "labels": labels,
        }
