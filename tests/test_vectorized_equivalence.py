"""Regression tests for vectorized teacher_forcing=1.0 equivalence."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recipeforge.models.bidirectional_seq2seq import BiGRUSeq2Seq, BiLSTMGRUSeq2Seq
from recipeforge.models.gru_seq2seq import GRUSeq2Seq
from recipeforge.models.lstm_seq2seq import LSTMSeq2Seq


@pytest.mark.parametrize("model_cls", [GRUSeq2Seq, LSTMSeq2Seq, BiGRUSeq2Seq, BiLSTMGRUSeq2Seq])
def test_vectorized_tf1_matches_step_by_step(model_cls):
    torch.manual_seed(42)
    model = model_cls(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=16, dropout=0.0)
    model.eval()

    src_ids = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10]], dtype=torch.long)
    src_lens = torch.tensor([3, 4], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 11, 12, 3, 0], [2, 14, 15, 16, 3]], dtype=torch.long)

    with torch.no_grad():
        vec_out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
        # Compare against step-by-step decoding using teacher_forcing_ratio=0.9999999 (hits loop)
        # Actually, force step-by-step manually:
        enc_res = model.encoder(src_ids, src_lens)
        if isinstance(enc_res, tuple):
            h = enc_res[1] if model_cls in (BiGRUSeq2Seq, BiLSTMGRUSeq2Seq) else enc_res
        else:
            h = enc_res
        step_out = torch.zeros_like(vec_out)
        for t in range(1, tgt_ids.size(1)):
            if isinstance(h, tuple):
                logits, nh, nc = model.decoder(tgt_ids[:, t - 1], h[0], h[1])
                h = (nh, nc)
            else:
                logits, h = model.decoder(tgt_ids[:, t - 1], h)
            step_out[:, t, :] = logits

    assert torch.allclose(vec_out, step_out, atol=1e-5)
