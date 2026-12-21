from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenizedParallelDataset(Dataset):
    """
    Memory-mapped dataset for parallel machine-translation sequences.

    Each split contains:
        source.bin
        target.bin
        source_offsets.npy
        target_offsets.npy

    Token IDs are stored as int32 on disk and converted to
    torch.long when an individual example is retrieved.
    """

    def __init__(
        self,
        storage_dir: str | Path,
        split: str,
    ) -> None:

        self.storage_dir = Path(storage_dir)
        self.split = split

        metadata_path = self.storage_dir / "dataset_metadata.json"

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Dataset metadata not found: {metadata_path}"
            )

        with metadata_path.open("r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        if split not in self.metadata["splits"]:
            raise ValueError(
                f"Unknown split: {split}. "
                f"Available: {list(self.metadata['splits'])}"
            )

        split_info = self.metadata["splits"][split]

        source_info = split_info["source"]
        target_info = split_info["target"]

        self.source_offsets = np.load(
            self.storage_dir / source_info["offsets_file"],
            mmap_mode="r",
        )

        self.target_offsets = np.load(
            self.storage_dir / target_info["offsets_file"],
            mmap_mode="r",
        )

        self.source_tokens = np.memmap(
            self.storage_dir / source_info["data_file"],
            dtype=np.int32,
            mode="r",
            shape=(source_info["total_tokens"],),
        )

        self.target_tokens = np.memmap(
            self.storage_dir / target_info["data_file"],
            dtype=np.int32,
            mode="r",
            shape=(target_info["total_tokens"],),
        )

        self.num_examples = split_info["examples"]

        if len(self.source_offsets) != self.num_examples + 1:
            raise ValueError("Invalid source offsets.")

        if len(self.target_offsets) != self.num_examples + 1:
            raise ValueError("Invalid target offsets.")

        if self.source_offsets[0] != 0:
            raise ValueError("Source offsets must start at zero.")

        if self.target_offsets[0] != 0:
            raise ValueError("Target offsets must start at zero.")

        if self.source_offsets[-1] != len(self.source_tokens):
            raise ValueError("Source offsets do not match token storage.")

        if self.target_offsets[-1] != len(self.target_tokens):
            raise ValueError("Target offsets do not match token storage.")

    def __len__(self) -> int:
        return self.num_examples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:

        if index < 0:
            index += self.num_examples

        if index < 0 or index >= self.num_examples:
            raise IndexError(index)

        source_start = int(self.source_offsets[index])
        source_end = int(self.source_offsets[index + 1])

        target_start = int(self.target_offsets[index])
        target_end = int(self.target_offsets[index + 1])

        # Copy the selected slices before converting them to tensors.
        # This avoids creating tensors from read-only memory maps.

        source_ids = np.array(
            self.source_tokens[source_start:source_end],
            dtype=np.int64,
            copy=True,
        )

        target_ids = np.array(
            self.target_tokens[target_start:target_end],
            dtype=np.int64,
            copy=True,
        )

        return {
            "source_ids": torch.from_numpy(source_ids),
            "target_ids": torch.from_numpy(target_ids),
        }
