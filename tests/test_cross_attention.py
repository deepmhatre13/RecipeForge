"""Regression tests for BiGRUCrossAttentionSeq2Seq."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recipeforge.models.bigru_cross_attention import BiGRUCrossAttentionSeq2Seq


def test_cross_attention_shapes_mask_and_grad(tmp_path: Path):
    torch.manual_seed(42)
    model = BiGRUCrossAttentionSeq2Seq(
        src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=16, dropout=0.0, pad_id=0, sos_id=2, eos_id=3
    )
    src_ids = torch.tensor([[4, 5, 6, 0], [7, 8, 9, 10]], dtype=torch.long)
    src_lens = torch.tensor([3, 4], dtype=torch.long)
    tgt_ids = torch.tensor([[2, 11, 12, 3, 0], [2, 14, 15, 16, 3]], dtype=torch.long)

    out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
    assert out.shape == (2, 5, 30)
    out[:, 1:, :].sum().backward()

    for name, p in model.cross_attn.named_parameters():
        assert p.grad is not None, f"Missing grad on cross_attn.{name}"
    for name, p in model.encoder.named_parameters():
        assert p.grad is not None, f"Missing grad on encoder.{name}"

    gen, attn = model.generate(src_ids[:1], src_lens[:1], max_len=10, return_attention=True)
    assert gen.shape[0] == 1 and gen.shape[1] <= 10 and gen[0, 0].item() == 2
    assert torch.allclose(attn[0, :, 3], torch.zeros(attn.shape[1]), atol=1e-6)

    ckpt = tmp_path / "cross_attn.pt"
    torch.save(model.state_dict(), ckpt)
    model2 = BiGRUCrossAttentionSeq2Seq(20, 30, 16, 16, dropout=0.0, pad_id=0, sos_id=2, eos_id=3)
    model2.load_state_dict(torch.load(ckpt, map_location="cpu"))
    assert torch.equal(gen, model2.generate(src_ids[:1], src_lens[:1], max_len=10))
