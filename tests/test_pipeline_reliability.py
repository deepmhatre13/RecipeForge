"""Reliability tests for gradient safety, atomic checkpointing, and resume equivalence."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recipeforge.models.gru_seq2seq import GRUSeq2Seq
from recipeforge.training.trainer import seed_everything, train_epoch
from train_full_dataset import atomic_torch_save, validate_checkpoint_compat


def _make_loader(seed: int = 42):
    src_ids = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10], [4, 7, 8, 0], [5, 6, 9, 10]], dtype=torch.long)
    src_lens = torch.tensor([3, 4, 3, 4], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 11, 12, 3, 0], [2, 13, 14, 15, 3], [2, 11, 15, 3, 0], [2, 12, 13, 3, 0]], dtype=torch.long)
    tgt_lens = torch.tensor([4, 5, 4, 4], dtype=torch.long)
    ds = TensorDataset(src_ids, src_lens, tgt_ids, tgt_lens)

    class DictLoader:
        def __init__(self, tds, gen):
            self.tds = tds
            self.gen = gen
        def __iter__(self):
            for s, sl, t, tl in DataLoader(self.tds, batch_size=2, shuffle=True, generator=self.gen):
                yield {"input_ids": s, "input_lengths": sl, "target_ids": t, "target_lengths": tl}

    g = torch.Generator().manual_seed(seed)
    return DictLoader(ds, g), g


def test_fp32_non_finite_gradient_rejection():
    seed_everything(42)
    model = GRUSeq2Seq(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=16, dropout=0.0)
    loader, _ = _make_loader(42)
    criterion = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    # Hook to inject NaN into encoder embedding grad
    def nan_hook(grad):
        return torch.full_like(grad, float("nan"))

    h = model.encoder.embedding.weight.register_hook(nan_hook)
    before = [p.clone().detach() for p in model.parameters()]

    m = train_epoch(model, loader, optimizer, criterion, torch.device("cpu"), teacher_forcing_ratio=1.0, pad_id=0, max_invalid_batches=5)
    h.remove()

    assert m["invalid_batches"] == 2.0
    assert m["skipped_steps"] == 2.0
    assert all(torch.equal(b, a) for b, a in zip(before, model.parameters()))


def test_interrupted_vs_uninterrupted_equivalence(tmp_path: Path):
    # Run 1: 2 uninterrupted epochs
    seed_everything(42)
    m1 = GRUSeq2Seq(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=16, dropout=0.0)
    l1, _ = _make_loader(42)
    c1 = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")
    o1 = torch.optim.Adam(m1.parameters(), lr=1e-2)
    e1_a = train_epoch(m1, l1, o1, c1, torch.device("cpu"), teacher_forcing_ratio=0.5, pad_id=0)
    e1_b = train_epoch(m1, l1, o1, c1, torch.device("cpu"), teacher_forcing_ratio=0.5, pad_id=0)

    # Run 2: 1 epoch -> save full RNG + DataLoader state -> reload -> 2nd epoch
    seed_everything(42)
    m2 = GRUSeq2Seq(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=16, dropout=0.0)
    l2, g2 = _make_loader(42)
    c2 = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")
    o2 = torch.optim.Adam(m2.parameters(), lr=1e-2)
    e2_a = train_epoch(m2, l2, o2, c2, torch.device("cpu"), teacher_forcing_ratio=0.5, pad_id=0)

    ckpt_path = tmp_path / "latest.pt"
    atomic_torch_save({
        "model": m2.state_dict(),
        "opt": o2.state_dict(),
        "py": random.getstate(),
        "np": np.random.get_state(),
        "th": torch.get_rng_state(),
        "dl": g2.get_state(),
    }, ckpt_path)

    ckpt = torch.load(ckpt_path, weights_only=False)
    m2.load_state_dict(ckpt["model"])
    o2.load_state_dict(ckpt["opt"])
    random.setstate(ckpt["py"])
    np.random.set_state(ckpt["np"])
    torch.set_rng_state(ckpt["th"])
    g2.set_state(ckpt["dl"])

    e2_b = train_epoch(m2, l2, o2, c2, torch.device("cpu"), teacher_forcing_ratio=0.5, pad_id=0)

    assert e1_a["loss"] == pytest.approx(e2_a["loss"], abs=1e-6)
    assert e1_b["loss"] == pytest.approx(e2_b["loss"], abs=1e-6)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)


def test_checkpoint_compat_rejection():
    class DummyArgs:
        arch = "gru"
        embed_dim = 128
        hidden_dim = 128
    ckpt = {"config": {"arch": "lstm", "embed_dim": 128, "hidden_dim": 128}, "src_vocab_size": 100, "tgt_vocab_size": 200}
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        validate_checkpoint_compat(ckpt, DummyArgs(), 100, 200)
