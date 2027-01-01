"""Diagnostic script for RecipeForge checkpoints: teacher-forced eval, generation, conditioning, and repetition."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from recipeforge.data.dataset import RecipeSeq2SeqDataset
from recipeforge.models.attention_seq2seq import BiLSTMAttentionSeq2Seq
from recipeforge.models.bidirectional_seq2seq import BiGRUSeq2Seq, BiLSTMGRUSeq2Seq
from recipeforge.models.bigru_cross_attention import BiGRUCrossAttentionSeq2Seq
from recipeforge.models.gru_seq2seq import GRUSeq2Seq
from recipeforge.models.lstm_seq2seq import LSTMSeq2Seq
from recipeforge.preprocessing.tokenizer import RecipeTokenizer
from recipeforge.training.trainer import evaluate_epoch, seed_everything

ARCHITECTURES = {
    "gru": GRUSeq2Seq,
    "lstm": LSTMSeq2Seq,
    "bigru": BiGRUSeq2Seq,
    "bilstm": BiLSTMGRUSeq2Seq,
    "attention": BiLSTMAttentionSeq2Seq,
    "bigru_cross_attention": BiGRUCrossAttentionSeq2Seq,
}


def compute_ngram_repetition(tokens: Sequence[str], n: int) -> float:
    """Return fraction of repeated n-grams (0.0 = all unique, 1.0 = all repeated)."""
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(ngrams)


@torch.no_grad()
def run_diagnostics(
    model: nn.Module,
    val_ds: RecipeSeq2SeqDataset,
    ingr_tok: RecipeTokenizer,
    instr_tok: RecipeTokenizer,
    device: torch.device,
    batch_size: int = 32,
    max_batches: int = 5,
    num_gen_samples: int = 16,
    max_gen_len: int = 120,
) -> Dict[str, Any]:
    """Run teacher-forced eval, ingredient-conditioning permutation, generation, and repetition analysis."""
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=instr_tok.pad_id, reduction="sum")
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # A. Teacher-forced evaluation
    tf_metrics = evaluate_epoch(
        model, val_loader, criterion, device,
        pad_id=instr_tok.pad_id, max_batches=max_batches, teacher_forcing_ratio=1.0,
    )

    # C. Ingredient-conditioning experiment (permute inputs across samples)
    perm_idx = torch.randperm(len(val_ds))
    perm_loss_sum = 0.0
    perm_tokens = 0
    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        start = b_idx * batch_size
        end = start + batch["input_ids"].size(0)
        p_idx = perm_idx[start:end]
        src_ids = val_ds.input_ids[p_idx].to(device)
        src_lens = val_ds.input_lengths[p_idx].to(device)
        max_tgt = int(batch["target_lengths"].max().item())
        tgt_ids = batch["target_ids"][:, :max_tgt].to(device)

        logits = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=1.0)
        pred_logits = logits[:, 1:, :].reshape(-1, logits.size(-1)).float()
        gold = tgt_ids[:, 1:].reshape(-1)
        perm_loss_sum += float(criterion(pred_logits, gold).item())
        perm_tokens += int((gold != instr_tok.pad_id).sum().item())

    shuffled_loss = perm_loss_sum / max(1, perm_tokens)

    # B & D. Autoregressive generation + repetition analysis
    n_gen = min(num_gen_samples, len(val_ds))
    gen_ids = model.generate(
        val_ds.input_ids[:n_gen].to(device),
        val_ds.input_lengths[:n_gen].to(device),
        max_len=max_gen_len,
    )

    examples: List[Dict[str, Any]] = []
    eos_count = 0
    gen_lengths: List[int] = []
    rep_1, rep_2, rep_3 = [], [], []

    for i in range(n_gen):
        raw_gen = gen_ids[i].tolist()
        has_eos = instr_tok.eos_id in raw_gen
        if has_eos:
            eos_count += 1
            raw_gen = raw_gen[: raw_gen.index(instr_tok.eos_id) + 1]
        gen_text = instr_tok.decode(raw_gen, skip_special_tokens=True)
        toks = gen_text.split()
        gen_lengths.append(len(toks))
        rep_1.append(compute_ngram_repetition(toks, 1))
        rep_2.append(compute_ngram_repetition(toks, 2))
        rep_3.append(compute_ngram_repetition(toks, 3))
        examples.append({
            "idx": i,
            "ingredients": ingr_tok.decode(val_ds.input_ids[i].tolist(), skip_special_tokens=True)[:150],
            "reference": instr_tok.decode(val_ds.target_ids[i].tolist(), skip_special_tokens=True)[:150],
            "generated": gen_text[:150],
            "eos_terminated": has_eos,
            "gen_len": len(toks),
        })

    return {
        "teacher_forced": {k: round(v, 4) for k, v in tf_metrics.items()},
        "ingredient_conditioning": {
            "original_loss": round(tf_metrics["loss"], 4),
            "shuffled_input_loss": round(shuffled_loss, 4),
            "loss_delta": round(shuffled_loss - tf_metrics["loss"], 4),
        },
        "generation": {
            "num_samples": n_gen,
            "eos_completion_rate": round(eos_count / max(1, n_gen), 4),
            "avg_gen_len": round(sum(gen_lengths) / max(1, len(gen_lengths)), 2),
            "rep_unigram": round(sum(rep_1) / max(1, len(rep_1)), 4),
            "rep_bigram": round(sum(rep_2) / max(1, len(rep_2)), 4),
            "rep_trigram": round(sum(rep_3) / max(1, len(rep_3)), 4),
        },
        "examples": examples[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose a RecipeForge checkpoint.")
    parser.add_argument("--arch", choices=list(ARCHITECTURES.keys()), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--max-batches", type=int, default=5)
    parser.add_argument("--num-gen", type=int, default=16)
    parser.add_argument("--src-tokenizer", type=Path, default=PROJECT_ROOT / "artifacts/tokenizers/ingredient_tokenizer.json")
    parser.add_argument("--tgt-tokenizer", type=Path, default=PROJECT_ROOT / "artifacts/tokenizers/instruction_tokenizer.json")
    parser.add_argument("--val-data", type=Path, default=PROJECT_ROOT / "data/processed/validation_encoded.npz")
    parser.add_argument("--legacy-v1", action="store_true", help="Load v1.0 tokenizers in isolated read-only mode.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports/evaluation/checkpoint_diagnostic.json")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.legacy_v1:
        def _load_legacy(p: Path) -> RecipeTokenizer:
            with p.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            t = RecipeTokenizer(min_freq=int(payload["min_freq"]))
            t.token_to_id = {str(k): int(v) for k, v in payload["token_to_id"].items()}
            t.id_to_token = {v: k for k, v in t.token_to_id.items()}
            t.total_tokens_seen = int(payload.get("total_tokens_seen", 0))
            t.fitted = bool(payload.get("fitted", True))
            return t
        ingr_tok = _load_legacy(args.src_tokenizer)
        instr_tok = _load_legacy(args.tgt_tokenizer)
    else:
        ingr_tok = RecipeTokenizer.load(args.src_tokenizer)
        instr_tok = RecipeTokenizer.load(args.tgt_tokenizer)

    val_ds = RecipeSeq2SeqDataset(args.val_data)

    model = ARCHITECTURES[args.arch](
        src_vocab_size=ingr_tok.vocab_size,
        tgt_vocab_size=instr_tok.vocab_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        pad_id=instr_tok.pad_id,
        sos_id=instr_tok.sos_id,
        eos_id=instr_tok.eos_id,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)

    report = run_diagnostics(model, val_ds, ingr_tok, instr_tok, device, max_batches=args.max_batches, num_gen_samples=args.num_gen)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved diagnostic report to {args.output}")


if __name__ == "__main__":
    main()
