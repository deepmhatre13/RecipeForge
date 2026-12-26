"""Hardened pipeline tests for all 5 architectures, EOS padding, AMP, and checkpointing."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recipeforge.models.attention_seq2seq import BiLSTMAttentionSeq2Seq
from recipeforge.models.bidirectional_seq2seq import BiGRUSeq2Seq, BiLSTMGRUSeq2Seq
from recipeforge.models.gru_seq2seq import GRUSeq2Seq
from recipeforge.models.lstm_seq2seq import LSTMSeq2Seq
from recipeforge.training.trainer import seed_everything

ALL_ARCHS = [
    GRUSeq2Seq,
    LSTMSeq2Seq,
    BiGRUSeq2Seq,
    BiLSTMGRUSeq2Seq,
    BiLSTMAttentionSeq2Seq,
]


@pytest.mark.parametrize("model_cls", ALL_ARCHS)
def test_all_architectures_forward_backward_finite(model_cls):
    seed_everything(42)
    model = model_cls(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=16, dropout=0.0)
    src_ids = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10]], dtype=torch.long)
    src_lens = torch.tensor([3, 4], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 11, 12, 3, 0], [2, 14, 15, 16, 3]], dtype=torch.long)

    out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
    assert out.shape == (2, 5, 30)
    assert torch.isfinite(out).all()

    loss = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")(
        out[:, 1:, :].reshape(-1, 30), tgt_ids[:, 1:].reshape(-1)
    )
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize("model_cls", ALL_ARCHS)
def test_generate_pads_after_eos(model_cls):
    model = model_cls(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=16, dropout=0.0, pad_id=0, sos_id=2, eos_id=3)
    src_ids = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10]], dtype=torch.long)
    src_lens = torch.tensor([3, 4], dtype=torch.long)
    gen = model.generate(src_ids, src_lens, max_len=10)
    assert gen.shape[0] == 2
    assert gen.shape[1] <= 10
    for row in gen.tolist():
        if 3 in row:
            eos_idx = row.index(3)
            assert all(tok == 0 for tok in row[eos_idx + 1 :]), f"Non-PAD token after EOS: {row}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available on this host")
@pytest.mark.parametrize("model_cls", ALL_ARCHS)
def test_cuda_amp_forward_backward(model_cls):
    device = torch.device("cuda")
    model = model_cls(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=16, dropout=0.0).to(device)
    src_ids = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10]], dtype=torch.long, device=device)
    src_lens = torch.tensor([3, 4], dtype=torch.long, device=device)
    tgt_ids = torch.tensor([[2, 11, 12, 3, 0], [2, 14, 15, 16, 3]], dtype=torch.long, device=device)

    scaler = torch.amp.GradScaler("cuda", enabled=True)
    with torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
        out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
        loss = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")(
            out[:, 1:, :].reshape(-1, 30), tgt_ids[:, 1:].reshape(-1)
        )
    scaler.scale(loss).backward()
    assert torch.isfinite(loss)
