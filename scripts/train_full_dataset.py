"""Full-dataset training CLI for RecipeForge (requires CUDA GPU for 182,823 recipes)."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from recipeforge.data.dataset import RecipeSeq2SeqDataset
from recipeforge.models.attention_seq2seq import BiLSTMAttentionSeq2Seq
from recipeforge.models.bidirectional_seq2seq import BiGRUSeq2Seq, BiLSTMGRUSeq2Seq
from recipeforge.models.gru_seq2seq import GRUSeq2Seq
from recipeforge.models.lstm_seq2seq import LSTMSeq2Seq
from recipeforge.preprocessing.tokenizer import RecipeTokenizer
from recipeforge.training.trainer import evaluate_epoch, train_epoch

ARCHITECTURES = {
    "gru": GRUSeq2Seq,
    "lstm": LSTMSeq2Seq,
    "bigru": BiGRUSeq2Seq,
    "bilstm": BiLSTMGRUSeq2Seq,
    "attention": BiLSTMAttentionSeq2Seq,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RecipeForge Seq2Seq on full dataset.")
    parser.add_argument("--arch", choices=list(ARCHITECTURES.keys()), required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--allow-cpu", action="store_true", help="Override GPU requirement (not recommended).")
    args = parser.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError(
            "CUDA GPU not available. Full-dataset training (182,823 recipes x 20 epochs) "
            "is infeasible on CPU. Run on a CUDA GPU or pass --allow-cpu explicitly."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ingr_tok = RecipeTokenizer.load(PROJECT_ROOT / "artifacts/tokenizers/ingredient_tokenizer.json")
    instr_tok = RecipeTokenizer.load(PROJECT_ROOT / "artifacts/tokenizers/instruction_tokenizer.json")

    train_ds = RecipeSeq2SeqDataset(PROJECT_ROOT / "data/processed/train_encoded.npz")
    val_ds = RecipeSeq2SeqDataset(PROJECT_ROOT / "data/processed/validation_encoded.npz")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = ARCHITECTURES[args.arch](
        src_vocab_size=ingr_tok.vocab_size,
        tgt_vocab_size=instr_tok.vocab_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        pad_id=instr_tok.pad_id,
        sos_id=instr_tok.sos_id,
        eos_id=instr_tok.eos_id,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=instr_tok.pad_id, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    out_dir = PROJECT_ROOT / "artifacts" / f"{args.arch}_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = train_epoch(model, train_loader, optimizer, criterion, device, pad_id=instr_tok.pad_id)
        va = evaluate_epoch(model, val_loader, criterion, device, pad_id=instr_tok.pad_id)
        row = {"epoch": epoch, "time_sec": round(time.time() - t0, 1), **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        if va["loss"] < best_val_loss:
            best_val_loss = va["loss"]
            torch.save(model.state_dict(), out_dir / f"{args.arch}_full_best.pt")

    with (out_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
