"""PyTorch Dataset utilities for RecipeForge."""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class RecipeSeq2SeqDataset(Dataset):
    """Dataset wrapping pre-encoded .npz sequence arrays."""

    def __init__(self, npz_path: Path | str, max_samples: Optional[int] = None) -> None:
        path = Path(npz_path)
        if not path.exists():
            raise FileNotFoundError(f"Encoded dataset not found: {path}")

        data = np.load(path)
        n = len(data["input_ids"])
        if max_samples is not None and max_samples < n:
            n = max_samples

        self.input_ids = torch.from_numpy(data["input_ids"][:n]).long()
        self.input_mask = torch.from_numpy(data["input_mask"][:n]).long()
        self.input_lengths = torch.from_numpy(data["input_lengths"][:n]).long()
        self.target_ids = torch.from_numpy(data["target_ids"][:n]).long()
        self.target_mask = torch.from_numpy(data["target_mask"][:n]).long()
        self.target_lengths = torch.from_numpy(data["target_lengths"][:n]).long()

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "input_mask": self.input_mask[idx],
            "input_lengths": self.input_lengths[idx],
            "target_ids": self.target_ids[idx],
            "target_mask": self.target_mask[idx],
            "target_lengths": self.target_lengths[idx],
        }
