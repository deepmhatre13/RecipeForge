"""Bounded architecture benchmark for RecipeForge (works on GPU with CUDA sync or CPU)."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from recipeforge.models.attention_seq2seq import BiLSTMAttentionSeq2Seq
from recipeforge.models.bidirectional_seq2seq import BiGRUSeq2Seq, BiLSTMGRUSeq2Seq
from recipeforge.models.bigru_cross_attention import BiGRUCrossAttentionSeq2Seq
from recipeforge.models.gru_seq2seq import GRUSeq2Seq
from recipeforge.models.lstm_seq2seq import LSTMSeq2Seq
from recipeforge.training.trainer import seed_everything

ARCHITECTURES = {
    "gru": GRUSeq2Seq,
    "lstm": LSTMSeq2Seq,
    "bigru": BiGRUSeq2Seq,
    "bilstm": BiLSTMGRUSeq2Seq,
    "attention": BiLSTMAttentionSeq2Seq,
    "bigru_cross_attention": BiGRUCrossAttentionSeq2Seq,
}


def benchmark_model(
    arch: str,
    batch_size: int = 32,
    src_len: int = 24,
    tgt_len: int = 120,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    warmup: int = 2,
    iters: int = 5,
    amp: bool = False,
) -> dict:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(amp and device.type == "cuda")

    model = ARCHITECTURES[arch](
        src_vocab_size=3561,
        tgt_vocab_size=17844,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        pad_id=0,
        sos_id=2,
        eos_id=3,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    src_ids = torch.randint(4, 3561, (batch_size, src_len), device=device)
    src_lens = torch.full((batch_size,), src_len, dtype=torch.long, device=device)
    tgt_ids = torch.randint(4, 17844, (batch_size, tgt_len), device=device)
    tgt_ids[:, 0] = 2
    tgt_ids[:, -1] = 3

    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
        loss = criterion(out[:, 1:, :].reshape(-1, out.size(-1)).float(), tgt_ids[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
    _sync()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    fwd_times, bwd_times = [], []
    for _ in range(iters):
        optimizer.zero_grad(set_to_none=True)
        _sync()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            out = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
        loss = criterion(out[:, 1:, :].reshape(-1, out.size(-1)).float(), tgt_ids[:, 1:].reshape(-1))
        _sync()
        t1 = time.perf_counter()
        loss.backward()
        optimizer.step()
        _sync()
        t2 = time.perf_counter()
        fwd_times.append(t1 - t0)
        bwd_times.append(t2 - t1)

    avg_fwd = sum(fwd_times) / len(fwd_times)
    avg_bwd = sum(bwd_times) / len(bwd_times)
    total_batch = avg_fwd + avg_bwd
    toks_per_sec = (batch_size * (tgt_len - 1)) / max(1e-9, total_batch)
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    return {
        "arch": arch,
        "device": str(device),
        "amp": use_amp,
        "params": n_params,
        "fwd_ms": round(avg_fwd * 1000, 2),
        "bwd_ms": round(avg_bwd * 1000, 2),
        "batch_ms": round(total_batch * 1000, 2),
        "tokens_per_sec": round(toks_per_sec, 1),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RecipeForge architectures.")
    parser.add_argument("--arch", choices=list(ARCHITECTURES.keys()), default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    targets = [args.arch] if args.arch else list(ARCHITECTURES.keys())
    results = [benchmark_model(a, batch_size=args.batch_size, amp=args.amp) for a in targets]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
