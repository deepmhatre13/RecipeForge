"""Automated tests for BahdanauAttention and BiLSTMAttentionSeq2Seq."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recipeforge.models.attention_seq2seq import BahdanauAttention, BiLSTMAttentionSeq2Seq


def test_bahdanau_attention_masking_and_shapes():
    attn = BahdanauAttention(enc_dim=64, dec_dim=32, attn_dim=32)
    dec_h = torch.randn(2, 32)
    enc_out = torch.randn(2, 5, 64)
    src_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)

    ctx, weights = attn(dec_h, enc_out, src_mask)
    assert ctx.shape == (2, 64)
    assert weights.shape == (2, 5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-5)
    # Padded positions must have 0.0 attention weight
    assert torch.allclose(weights[0, 3:], torch.zeros(2), atol=1e-6)
    assert torch.allclose(weights[1, 2:], torch.zeros(3), atol=1e-6)


def test_attention_seq2seq_forward_grad_generate_and_ckpt(tmp_path: Path):
    model = BiLSTMAttentionSeq2Seq(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=32, dropout=0.0)
    src_ids = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10]], dtype=torch.long)
    src_lens = torch.tensor([3, 4], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 11, 12, 3, 0], [2, 14, 15, 16, 3]], dtype=torch.long)

    out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
    assert out.shape == (2, 5, 30)

    loss = out[:, 1:, :].sum()
    loss.backward()
    for name, param in model.decoder.attention.named_parameters():
        assert param.grad is not None, f"Missing grad on attention.{name}"
    for name, param in model.encoder.named_parameters():
        assert param.grad is not None, f"Missing grad on encoder.{name}"

    gen, attn_w = model.generate(src_ids[:1], src_lens[:1], max_len=12, return_attention=True)
    assert gen.shape[0] == 1 and gen.shape[1] <= 12 and gen[0, 0].item() == 2
    assert attn_w.shape[0] == 1 and attn_w.shape[2] == 4
    # Verify PAD column (index 3) has 0 attention
    assert torch.allclose(attn_w[0, :, 3], torch.zeros(attn_w.shape[1]), atol=1e-6)

    ckpt = tmp_path / "attn.pt"
    torch.save(model.state_dict(), ckpt)
    model2 = BiLSTMAttentionSeq2Seq(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=32, dropout=0.0)
    model2.load_state_dict(torch.load(ckpt, map_location="cpu"))
    assert torch.equal(gen, model2.generate(src_ids[:1], src_lens[:1], max_len=12))
