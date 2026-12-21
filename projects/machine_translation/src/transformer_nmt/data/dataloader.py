"""
DataLoader Factory
--------------------------------------------------
This module will connect teh Dataset and Collator.

It will provide:
1.  A shuffled training DataLoader.
2.  A non-shuffled validation DataLoader.
3.  A non-shuffled test DataLoader.
4.  Configurable batch size.
5.  Configurable number of workers.
6.  Optional pinned memory.
7.  Reproducible random shuffling.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from transformer_nmt.data.collator import TranslationCollator
from transformer_nmt.data.tokenized_storage import (
    TokenizedParallelDataset
)

def seed_worker(worker_id):
    """
    Seed NumPy and Python random generators inside each worker.
    
    PyTorch assigns each worker its own initial seed.
    """

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    storage_dir, 
    split, 
    batch_size=64,
    num_workers=0,
    seed=42,
    pin_memory=None,
    drop_last=False,
):

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    if split not in {"train", "validation", "test"}:
        raise ValueError(
            f"Unsupported split: {split}."
            f"Split must be in {('train', 'validation', 'test')}")

    dataset = TokenizedParallelDataset(
        storage_dir=storage_dir, split=split
    )

    collator = TranslationCollator(
        pad_id=0, bos_id=2, eos_id=3, label_pad_id=100,
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(seed)

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=pin_memory,
        drop_last=(drop_last if split == "train" else False),
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=(num_workers > 0)
    )

    return dataloader


def build_dataloaders(
        storage_dir,
        batch_size=None,
        num_workers=0,
        seed=43,
        pin_memory=None,
):

    return {
        "train": create_dataloader(
            storage_dir=storage_dir,
            split="train",
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
            pin_memory=pin_memory,
            drop_last=False,
        ),

        "validation": create_dataloader(
            storage_dir=storage_dir,
            split="validation",
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
            pin_memory=pin_memory,
            # drop_last=False,
        ),

        "test": create_dataloader(
            storage_dir=storage_dir,
            split="test",
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
            pin_memory=pin_memory,
            # drop_last=False,
        ),

    }