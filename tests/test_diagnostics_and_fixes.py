"""Regression tests for teacher-forced validation, forward/generate consistency, and diagnostics."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from diagnose_checkpoint import compute_ngram_repetition
from recipeforge.models.attention_seq2seq import BiLSTMAttentionSeq2Seq
from recipeforge.models.bidirectional_seq2seq import BiGRUSeq2Seq, BiLSTMGRUSeq2Seq
from recipeforge.models.gru_seq2seq import GRUSeq2Seq
from recipeforge.models.lstm_seq2seq import LSTMSeq2Seq
from recipeforge.training.trainer import evaluate_epoch, seed_everything

ALL_ARCHS = [
    GRUSeq2Seq,
    LSTMSeq2Seq,
    BiGRUSeq2Seq,
    BiLSTMGRUSeq2Seq,
    BiLSTMAttentionSeq2Seq,
]


@pytest.mark.parametrize("model_cls", ALL_ARCHS)
def test_forward_tf0_matches_generate_up_to_eos(model_cls):
    seed_everything(42)
    model = model_cls(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=16, dropout=0.0, pad_id=0, sos_id=2, eos_id=3)
    model.eval()
    src_ids = torch.tensor([[4, 5, 6, 0]], dtype=torch.long)
    src_lens = torch.tensor([3], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 10, 11, 12, 13, 3]], dtype=torch.long)

    with torch.no_grad():
        logits = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=0.0)
        fwd_preds = logits[0, 1:, :].argmax(dim=-1).tolist()
        gen_preds = model.generate(src_ids, src_lens, max_len=6)[0, 1:].tolist()

    # Compare up to first EOS or min length
    for f_tok, g_tok in zip(fwd_preds, gen_preds):
        assert f_tok == g_tok
        if g_tok == 3:
            break


def test_compute_ngram_repetition():
    assert compute_ngram_repetition(["a", "b", "c", "d"], 1) == 0.0
    assert compute_ngram_repetition(["the", "the", "the", "the"], 1) == 0.75
    assert compute_ngram_repetition(["a", "b", "a", "b"], 2) > 0.0


def test_evaluate_epoch_uses_teacher_forcing_by_default():
    seed_everything(42)
    model = GRUSeq2Seq(20, 30, 16, 16, dropout=0.0)
    src_ids = torch.tensor([[4, 5, 6, 0]], dtype=torch.long)
    src_lens = torch.tensor([3], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 10, 11, 12, 3, 0]], dtype=torch.long)
    tgt_lens = torch.tensor([5], dtype=torch.long)
    loader = [{"input_ids": src_ids, "input_lengths": src_lens, "target_ids": tgt_ids, "target_lengths": tgt_lens}]
    crit = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")

    m_default = evaluate_epoch(model, loader, crit, torch.device("cpu"), pad_id=0)
    m_tf1 = evaluate_epoch(model, loader, crit, torch.device("cpu"), pad_id=0, teacher_forcing_ratio=1.0)
    assert m_default["loss"] == pytest.approx(m_tf1["loss"], abs=1e-6)
