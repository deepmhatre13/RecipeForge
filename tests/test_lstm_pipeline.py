"""Automated tests for LSTM Seq2Seq alignment, architecture, loss, and generation."""

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recipeforge.models.lstm_seq2seq import LSTMSeq2Seq
from recipeforge.training.trainer import evaluate_epoch, train_epoch


def _make_dummy_loader(batch_size: int = 4):
    src_ids = torch.tensor([
        [4, 5, 6, 0, 0, 0],
        [7, 8, 9, 10, 0, 0],
        [4, 9, 0, 0, 0, 0],
        [5, 6, 7, 8, 9, 0],
    ], dtype=torch.long)
    src_lens = torch.tensor([3, 4, 2, 5], dtype=torch.long)
    tgt_ids = torch.tensor([
        [2, 11, 12, 13, 3, 0, 0, 0],
        [2, 14, 15, 3, 0, 0, 0, 0],
        [2, 11, 14, 15, 16, 3, 0, 0],
        [2, 12, 13, 3, 0, 0, 0, 0],
    ], dtype=torch.long)
    tgt_lens = torch.tensor([5, 4, 6, 4], dtype=torch.long)
    ds = TensorDataset(src_ids, src_lens, tgt_ids, tgt_lens)

    class DictLoader:
        def __init__(self, tds):
            self.tds = tds
        def __iter__(self):
            for s, sl, t, tl in DataLoader(self.tds, batch_size=batch_size):
                yield {"input_ids": s, "input_lengths": sl, "target_ids": t, "target_lengths": tl}
        def __len__(self):
            return 1

    return DictLoader(ds)


def test_lstm_encoder_decoder_shapes_and_forward():
    model = LSTMSeq2Seq(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=32)
    src_ids = torch.randint(4, 20, (4, 6))
    src_lens = torch.tensor([6, 5, 4, 3])
    tgt_ids = torch.randint(4, 30, (4, 8))
    tgt_ids[:, 0] = 2
    tgt_ids[:, -1] = 3

    hidden, cell = model.encoder(src_ids, src_lens)
    assert hidden.shape == (1, 4, 32)
    assert cell.shape == (1, 4, 32)

    logits, next_h, next_c = model.decoder(tgt_ids[:, 0], hidden, cell)
    assert logits.shape == (4, 30)
    assert next_h.shape == (1, 4, 32)
    assert next_c.shape == (1, 4, 32)

    out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
    assert out.shape == (4, 8, 30)


def test_lstm_loss_pad_exclusion_and_gradient_flow():
    model = LSTMSeq2Seq(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=32)
    loader = _make_dummy_loader(batch_size=4)
    criterion = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    before_params = [p.clone().detach() for p in model.parameters()]
    metrics = train_epoch(model, loader, optimizer, criterion, torch.device("cpu"), teacher_forcing_ratio=1.0, pad_id=0)
    assert metrics["loss"] > 0.0
    assert metrics["grad_norm_before"] > 0.0
    assert metrics["non_finite_pct"] == 0.0
    assert any(not torch.equal(b, a) for b, a in zip(before_params, model.parameters()))

    val_metrics = evaluate_epoch(model, loader, criterion, torch.device("cpu"), pad_id=0)
    assert val_metrics["loss"] > 0.0


def test_lstm_greedy_generate_batch_one_and_checkpoint(tmp_path: Path):
    model = LSTMSeq2Seq(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=32, pad_id=0, sos_id=2, eos_id=3)
    src_ids = torch.tensor([[4, 5, 6, 0]], dtype=torch.long)
    src_lens = torch.tensor([3], dtype=torch.long)
    gen = model.generate(src_ids, src_lens, max_len=15)
    assert gen.shape[0] == 1
    assert gen.shape[1] <= 15
    assert gen[0, 0].item() == 2

    ckpt = tmp_path / "lstm.pt"
    torch.save(model.state_dict(), ckpt)
    model2 = LSTMSeq2Seq(src_vocab_size=20, tgt_vocab_size=30, embed_dim=16, hidden_dim=32, pad_id=0, sos_id=2, eos_id=3)
    model2.load_state_dict(torch.load(ckpt, map_location="cpu"))
    assert torch.equal(gen, model2.generate(src_ids, src_lens, max_len=15))
