"""Encoder gradient, hidden-state variance, and conditioning diagnostics for RecipeForge."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from recipeforge.data.dataset import RecipeSeq2SeqDataset
from recipeforge.models.attention_seq2seq import BiLSTMAttentionSeq2Seq
from recipeforge.models.bidirectional_seq2seq import BiGRUSeq2Seq, BiLSTMGRUSeq2Seq
from recipeforge.models.bigru_cross_attention import BiGRUCrossAttentionSeq2Seq
from recipeforge.models.gru_seq2seq import GRUSeq2Seq
from recipeforge.models.lstm_seq2seq import LSTMSeq2Seq
from recipeforge.preprocessing.tokenizer import RecipeTokenizer
from recipeforge.training.trainer import seed_everything

ARCHITECTURES = {
    "gru": GRUSeq2Seq,
    "lstm": LSTMSeq2Seq,
    "bigru": BiGRUSeq2Seq,
    "bilstm": BiLSTMGRUSeq2Seq,
    "attention": BiLSTMAttentionSeq2Seq,
    "bigru_cross_attention": BiGRUCrossAttentionSeq2Seq,
}


def _grad_norm(module: nn.Module) -> float:
    norms = [p.grad.detach().norm(2) for p in module.parameters() if p.grad is not None]
    if not norms:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack(norms), 2).item())


def diagnose_conditioning(
    model: nn.Module,
    val_ds: RecipeSeq2SeqDataset,
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, Any]:
    src_ids = val_ds.input_ids[:batch_size].to(device)
    src_lens = val_ds.input_lengths[:batch_size].to(device)
    max_tgt = int(val_ds.target_lengths[:batch_size].max().item())
    tgt_ids = val_ds.target_ids[:batch_size, :max_tgt].to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, reduction="sum")

    # 1. Gradient norms from one backward pass
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
    pred = logits[:, 1:, :].reshape(-1, logits.size(-1)).float()
    gold = tgt_ids[:, 1:].reshape(-1)
    n_tok = int((gold != pad_id).sum().item())
    loss = criterion(pred, gold) / max(1, n_tok)
    loss.backward()

    grad_report = {
        "encoder_total": round(_grad_norm(model.encoder), 6),
        "decoder_total": round(_grad_norm(model.decoder), 6),
    }

    # 2. Encoder hidden-state variance & pairwise distances (eval mode)
    model.eval()
    with torch.no_grad():
        enc_res = model.encoder(src_ids, src_lens)
        h = enc_res[1] if isinstance(enc_res, tuple) else enc_res
        if isinstance(h, tuple):
            h = h[0]
        h_flat = h.squeeze(0)  # [B, H]
        h_var = float(h_flat.var(dim=0).mean().item())
        pdist = float(torch.pdist(h_flat).mean().item())

        # First-token decoder logit differences
        logits_orig = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
        first_tok_std = float(logits_orig[:, 1, :].std(dim=0).mean().item())

        # Shuffled encoder inputs
        perm = torch.roll(torch.arange(batch_size, device=device), shifts=1)
        logits_shuf = model(src_ids[perm], src_lens[perm], tgt_ids, teacher_forcing_ratio=1.0)

        # Zeroed encoder inputs
        logits_zero = model(torch.zeros_like(src_ids), torch.ones_like(src_lens), tgt_ids, teacher_forcing_ratio=1.0)

        def _loss(lg):
            return float((criterion(lg[:, 1:, :].reshape(-1, lg.size(-1)).float(), gold) / max(1, n_tok)).item())

        loss_orig = _loss(logits_orig)
        loss_shuf = _loss(logits_shuf)
        loss_zero = _loss(logits_zero)

    return {
        "grad_norms": grad_report,
        "encoder_hidden_var": round(h_var, 6),
        "encoder_pairwise_l2": round(pdist, 6),
        "first_token_logit_std": round(first_tok_std, 6),
        "loss_original": round(loss_orig, 4),
        "loss_shuffled": round(loss_shuf, 4),
        "loss_zeroed": round(loss_zero, 4),
        "shuffled_delta": round(loss_shuf - loss_orig, 6),
        "zeroed_delta": round(loss_zero - loss_orig, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose encoder conditioning.")
    parser.add_argument("--arch", choices=list(ARCHITECTURES.keys()), required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ingr_tok = RecipeTokenizer.load(PROJECT_ROOT / "artifacts/tokenizers/ingredient_tokenizer.json")
    instr_tok = RecipeTokenizer.load(PROJECT_ROOT / "artifacts/tokenizers/instruction_tokenizer.json")
    val_ds = RecipeSeq2SeqDataset(PROJECT_ROOT / "data/processed/validation_encoded.npz", max_samples=32)

    model = ARCHITECTURES[args.arch](
        src_vocab_size=ingr_tok.vocab_size,
        tgt_vocab_size=instr_tok.vocab_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        pad_id=instr_tok.pad_id,
        sos_id=instr_tok.sos_id,
        eos_id=instr_tok.eos_id,
    ).to(device)

    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)

    report = diagnose_conditioning(model, val_ds, instr_tok.pad_id, device)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
