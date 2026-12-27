"""Tests for bounded GPU/CPU smoke-test support (--max-train-batches, --max-val-batches)."""

import argparse
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recipeforge.models.attention_seq2seq import BiLSTMAttentionSeq2Seq
from recipeforge.models.bidirectional_seq2seq import BiGRUSeq2Seq, BiLSTMGRUSeq2Seq
from recipeforge.models.gru_seq2seq import GRUSeq2Seq
from recipeforge.models.lstm_seq2seq import LSTMSeq2Seq
from recipeforge.training.trainer import evaluate_epoch, train_epoch
from train_full_dataset import validate_args


def _make_loader():
    src_ids = torch.randint(4, 20, (8, 6))
    src_lens = torch.full((8,), 6, dtype=torch.long)
    tgt_ids = torch.randint(4, 30, (8, 8))
    tgt_ids[:, 0] = 2
    tgt_ids[:, -1] = 3
    tgt_lens = torch.full((8,), 8, dtype=torch.long)
    ds = TensorDataset(src_ids, src_lens, tgt_ids, tgt_lens)

    class DictLoader:
        def __iter__(self):
            for s, sl, t, tl in DataLoader(ds, batch_size=2):
                yield {"input_ids": s, "input_lengths": sl, "target_ids": t, "target_lengths": tl}

    return DictLoader()


@pytest.mark.parametrize("model_cls", [GRUSeq2Seq, LSTMSeq2Seq, BiGRUSeq2Seq, BiLSTMGRUSeq2Seq, BiLSTMAttentionSeq2Seq])
def test_bounded_train_and_val_batches(model_cls):
    model = model_cls(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=16, dropout=0.0)
    loader = _make_loader()
    criterion = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    tr = train_epoch(model, loader, optimizer, criterion, torch.device("cpu"), max_batches=2)
    va = evaluate_epoch(model, loader, criterion, torch.device("cpu"), max_batches=1)

    assert tr["batches_processed"] == 2.0
    assert tr["recipes_processed"] == 4.0
    assert va["batches_processed"] == 1.0
    assert va["recipes_processed"] == 2.0


def test_invalid_batch_limits_and_resume_rejected():
    with pytest.raises(ValueError, match="max_batches"):
        train_epoch(GRUSeq2Seq(20, 30, 16, 16), _make_loader(), torch.optim.Adam([torch.zeros(1, requires_grad=True)]), nn.CrossEntropyLoss(), torch.device("cpu"), max_batches=0)

    args = argparse.Namespace(
        epochs=1, batch_size=32, teacher_forcing=0.5, lr=1e-3,
        clip_grad=1.0, patience=5, lr_patience=2, num_workers=0,
        max_train_batches=0, max_val_batches=None, resume=False,
    )
    with pytest.raises(ValueError, match="--max-train-batches"):
        validate_args(args)

    args.max_train_batches = 2
    args.resume = True
    with pytest.raises(ValueError, match="--resume"):
        validate_args(args)
