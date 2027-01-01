"""Hardened full-dataset GPU training CLI for RecipeForge."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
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
from recipeforge.training.trainer import evaluate_epoch, seed_everything, train_epoch

ARCHITECTURES = {
    "gru": GRUSeq2Seq,
    "lstm": LSTMSeq2Seq,
    "bigru": BiGRUSeq2Seq,
    "bilstm": BiLSTMGRUSeq2Seq,
    "attention": BiLSTMAttentionSeq2Seq,
    "bigru_cross_attention": BiGRUCrossAttentionSeq2Seq,
}


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        raise ValueError("--epochs must be > 0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if not (0.0 <= args.teacher_forcing <= 1.0):
        raise ValueError("--teacher-forcing must be in [0.0, 1.0]")
    if args.lr <= 0.0:
        raise ValueError("--lr must be > 0")
    if args.clip_grad <= 0.0:
        raise ValueError("--clip-grad must be > 0")
    if args.patience <= 0 or args.lr_patience <= 0:
        raise ValueError("--patience and --lr-patience must be > 0")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0")
    if args.max_train_batches is not None and args.max_train_batches <= 0:
        raise ValueError("--max-train-batches must be > 0")
    if args.max_val_batches is not None and args.max_val_batches <= 0:
        raise ValueError("--max-val-batches must be > 0")
    is_bounded = (args.max_train_batches is not None) or (args.max_val_batches is not None)
    if is_bounded and args.resume:
        raise ValueError("--resume is not supported for bounded smoke-test runs.")


def atomic_torch_save(payload: Dict[str, Any], target_path: Path) -> None:
    tmp_path = target_path.with_suffix(".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def resolve_output_dir(
    project_root: Path,
    arch: str,
    is_bounded: bool,
    checkpoint_root: Path | None = None,
) -> Path:
    """Resolve checkpoint output directory, keeping bounded smoke tests isolated."""
    if is_bounded:
        return project_root / "artifacts" / "smoke_tests" / arch
    if checkpoint_root is not None:
        return Path(checkpoint_root) / arch
    return project_root / "artifacts" / "full_dataset" / arch


def validate_checkpoint_compat(ckpt: Dict[str, Any], args: argparse.Namespace, src_vocab: int, tgt_vocab: int) -> None:
    cfg = ckpt.get("config", {})
    checks = [
        ("arch", cfg.get("arch"), args.arch),
        ("embed_dim", cfg.get("embed_dim"), args.embed_dim),
        ("hidden_dim", cfg.get("hidden_dim"), args.hidden_dim),
        ("src_vocab_size", ckpt.get("src_vocab_size"), src_vocab),
        ("tgt_vocab_size", ckpt.get("tgt_vocab_size"), tgt_vocab),
    ]
    for name, found, expected in checks:
        if found != expected:
            raise ValueError(f"Checkpoint mismatch for {name}: found={found}, expected={expected}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RecipeForge Seq2Seq on full dataset.")
    parser.add_argument("--arch", choices=list(ARCHITECTURES.keys()), required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--teacher-forcing", type=float, default=1.0)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-invalid-batches", type=int, default=10)
    parser.add_argument("--max-train-batches", type=int, default=None, help="Optional cap on training batches per epoch.")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Optional cap on validation batches per epoch.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap on training dataset size (e.g. 10000, 25000, 50000).")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap on validation dataset size (e.g. 2000).")
    parser.add_argument("--generation-eval-samples", type=int, default=0, help="Optional number of validation samples for post-training generation eval.")
    parser.add_argument("--checkpoint-root", type=Path, default=None, help="Optional root directory for persistent full-training checkpoints.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Enable FP16 CUDA AMP.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest_checkpoint.pt.")
    parser.add_argument("--allow-cpu", action="store_true", help="Override GPU requirement (not recommended).")
    args = parser.parse_args()
    validate_args(args)

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError(
            "CUDA GPU not available. Full-dataset training (182,823 recipes x 20 epochs) "
            "is infeasible on CPU. Run on a CUDA GPU or pass --allow-cpu explicitly."
        )

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    ingr_tok = RecipeTokenizer.load(PROJECT_ROOT / "artifacts/tokenizers/ingredient_tokenizer.json")
    instr_tok = RecipeTokenizer.load(PROJECT_ROOT / "artifacts/tokenizers/instruction_tokenizer.json")

    train_ds = RecipeSeq2SeqDataset(PROJECT_ROOT / "data/processed/train_encoded.npz", max_samples=args.max_train_samples)
    val_ds = RecipeSeq2SeqDataset(PROJECT_ROOT / "data/processed/validation_encoded.npz", max_samples=args.max_val_samples)

    dl_gen = torch.Generator()
    dl_gen.manual_seed(args.seed)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "pin_memory": (device.type == "cuda"),
        "num_workers": args.num_workers,
        "persistent_workers": (args.num_workers > 0),
    }
    train_loader = DataLoader(train_ds, shuffle=True, generator=dl_gen, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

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
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.lr_factor, patience=args.lr_patience
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    is_bounded = (args.max_train_batches is not None) or (args.max_val_batches is not None)
    out_dir = resolve_output_dir(PROJECT_ROOT, args.arch, is_bounded, args.checkpoint_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt_path = out_dir / "latest_checkpoint.pt"
    best_model_path = out_dir / "best_model.pt"

    if not args.resume and not is_bounded and (latest_ckpt_path.exists() or best_model_path.exists()):
        raise FileExistsError(
            f"Existing checkpoints found in {out_dir}. Pass --resume to continue or use a new --checkpoint-root."
        )

    start_epoch = 1
    best_val_loss = float("inf")
    no_improve_epochs = 0
    history = []

    if args.resume:
        if not latest_ckpt_path.exists():
            raise FileNotFoundError(f"--resume requested but checkpoint not found: {latest_ckpt_path}")
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        validate_checkpoint_compat(ckpt, args, ingr_tok.vocab_size, instr_tok.vocab_size)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        no_improve_epochs = ckpt["no_improve_epochs"]
        history = ckpt["history"]
        random.setstate(ckpt["python_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        dl_gen.set_state(ckpt["dl_generator_state"].cpu())
        if device.type == "cuda" and ckpt.get("cuda_rng_all") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_all"]])
        print(f"Resumed {args.arch} from epoch {ckpt['epoch']} (best_val_loss={best_val_loss:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_tr0 = time.time()
        tr = train_epoch(
            model, train_loader, optimizer, criterion, device,
            teacher_forcing_ratio=args.teacher_forcing, clip_grad=args.clip_grad,
            pad_id=instr_tok.pad_id, amp_enabled=use_amp, scaler=scaler,
            max_invalid_batches=args.max_invalid_batches,
            max_batches=args.max_train_batches,
        )
        train_sec = time.time() - t_tr0

        t_va0 = time.time()
        va = evaluate_epoch(
            model, val_loader, criterion, device,
            pad_id=instr_tok.pad_id, amp_enabled=use_amp,
            max_batches=args.max_val_batches,
        )
        val_sec = time.time() - t_va0

        scheduler.step(va["loss"])
        peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0

        row = {
            "epoch": epoch,
            "is_bounded": is_bounded,
            "lr": optimizer.param_groups[0]["lr"],
            "train_sec": round(train_sec, 2),
            "val_sec": round(val_sec, 2),
            "examples_per_sec": round(tr["recipes_processed"] / max(1e-6, train_sec), 2),
            "peak_alloc_mb": round(peak_alloc_mb, 2),
            "peak_reserved_mb": round(peak_res_mb, 2),
            **{f"train_{k}": round(v, 4) for k, v in tr.items()},
            **{f"val_{k}": round(v, 4) for k, v in va.items()},
        }
        history.append(row)
        print(
            f"[{args.arch}] Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {row['train_loss']:.4f} | Val Loss: {row['val_loss']:.4f} (PPL {row['val_ppl']:.2f}) | "
            f"LR: {row['lr']:.2e} | Train: {row['train_sec']}s | Val: {row['val_sec']}s"
        )

        if va["loss"] < best_val_loss - args.min_delta:
            best_val_loss = va["loss"]
            no_improve_epochs = 0
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "config": vars(args),
                    "src_vocab_size": ingr_tok.vocab_size,
                    "tgt_vocab_size": instr_tok.vocab_size,
                },
                best_model_path,
            )
        else:
            no_improve_epochs += 1

        atomic_torch_save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_loss": best_val_loss,
                "no_improve_epochs": no_improve_epochs,
                "history": history,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "dl_generator_state": dl_gen.get_state(),
                "cuda_rng_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "src_vocab_size": ingr_tok.vocab_size,
                "tgt_vocab_size": instr_tok.vocab_size,
                "config": vars(args),
            },
            latest_ckpt_path,
        )
        with (out_dir / "training_history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if no_improve_epochs >= args.patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={args.patience}).")
            break


if __name__ == "__main__":
    main()
