"""Automated tests for BiGRU+GRU and BiLSTM+GRU Seq2Seq architectures."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recipeforge.models.bidirectional_seq2seq import BiGRUSeq2Seq, BiLSTMGRUSeq2Seq


@pytest.mark.parametrize("model_cls", [BiGRUSeq2Seq, BiLSTMGRUSeq2Seq])
def test_bidirectional_shapes_and_padding_invariance(model_cls):
    model = model_cls(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=32, dropout=0.0)
    model.eval()

    src_short = torch.tensor([[4, 5, 6]], dtype=torch.long)
    len_short = torch.tensor([3], dtype=torch.long)

    src_padded = torch.tensor([[4, 5, 6, 0, 0, 0]], dtype=torch.long)
    len_padded = torch.tensor([3], dtype=torch.long)

    _, h_short = model.encoder(src_short, len_short)
    enc_out, h_padded = model.encoder(src_padded, len_padded)

    assert enc_out.shape == (1, 6, 64)  # [B, S, 2 * hidden_dim]
    assert h_short.shape == (1, 1, 32)
    assert torch.allclose(h_short, h_padded, atol=1e-5)


@pytest.mark.parametrize("model_cls", [BiGRUSeq2Seq, BiLSTMGRUSeq2Seq])
def test_bidirectional_forward_backward_grad_and_generate(model_cls, tmp_path: Path):
    model = model_cls(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=32, dropout=0.0)
    src_ids = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10]], dtype=torch.long)
    src_lens = torch.tensor([3, 4], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 11, 12, 3, 0], [2, 14, 15, 16, 3]], dtype=torch.long)

    out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
    assert out.shape == (2, 5, 30)

    loss = out[:, 1:, :].sum()
    loss.backward()
    for name, param in model.encoder.named_parameters():
        assert param.grad is not None, f"Missing grad on {name}"

    gen = model.generate(src_ids[:1], src_lens[:1], max_len=12)
    assert gen.shape[0] == 1 and gen.shape[1] <= 12 and gen[0, 0].item() == 2

    ckpt = tmp_path / "bi.pt"
    torch.save(model.state_dict(), ckpt)
    model2 = model_cls(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=32, dropout=0.0)
    model2.load_state_dict(torch.load(ckpt, map_location="cpu"))
    assert torch.equal(gen, model2.generate(src_ids[:1], src_lens[:1], max_len=12))
