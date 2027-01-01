"""Reusable training and evaluation loop utilities for Seq2Seq models."""

import math
import random
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def seed_everything(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch/CUDA seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _total_grad_norm(parameters) -> torch.Tensor:
    """Compute global L2 gradient norm without per-parameter .item() synchronization."""
    norms = [
        torch.linalg.vector_norm(p.grad.detach(), 2)
        for p in parameters
        if p.grad is not None
    ]
    if not norms:
        return torch.tensor(0.0)
    return torch.linalg.vector_norm(torch.stack(norms), 2)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    teacher_forcing_ratio: float = 0.5,
    clip_grad: float = 1.0,
    pad_id: int = 0,
    amp_enabled: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
    max_invalid_batches: int = 10,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Run one training epoch with FP32 loss, finite-gradient safety, and optional FP16 AMP."""
    if max_batches is not None and max_batches <= 0:
        raise ValueError("max_batches must be > 0")
    model.train()
    use_amp = bool(amp_enabled and device.type == "cuda")
    total_loss_sum = 0.0
    total_non_pad_tokens = 0
    total_correct_tokens = 0
    grad_norms_before = []
    grad_norms_after = []
    invalid_batches = 0
    skipped_steps = 0
    total_batches = 0
    recipes_processed = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        recipes_processed += int(batch["input_ids"].size(0))
        max_src_len = int(batch["input_lengths"].max().item())
        src_ids = batch["input_ids"][:, :max_src_len].to(device, non_blocking=True)
        src_lens = batch["input_lengths"].to(device, non_blocking=True)
        max_tgt_len = int(batch["target_lengths"].max().item())
        tgt_ids = batch["target_ids"][:, :max_tgt_len].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            logits = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=teacher_forcing_ratio)

        # Always compute cross-entropy in FP32 for numerical stability
        pred_logits = logits[:, 1:, :].reshape(-1, logits.size(-1)).float()
        gold_tokens = tgt_ids[:, 1:].reshape(-1)
        non_pad_mask = gold_tokens != pad_id
        n_tokens = int(non_pad_mask.sum().item())
        loss_sum = criterion(pred_logits, gold_tokens)
        loss = loss_sum / max(1, n_tokens)

        if not torch.isfinite(loss):
            invalid_batches += 1
            skipped_steps += 1
            total_batches += 1
            if invalid_batches > max_invalid_batches:
                raise RuntimeError(f"Exceeded max_invalid_batches ({max_invalid_batches}) due to non-finite loss.")
            continue

        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm_before = _total_grad_norm(model.parameters())
            if not torch.isfinite(norm_before):
                invalid_batches += 1
                skipped_steps += 1
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                total_batches += 1
                if invalid_batches > max_invalid_batches:
                    raise RuntimeError(f"Exceeded max_invalid_batches ({max_invalid_batches}) due to non-finite AMP grads.")
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            grad_norms_before.append(float(norm_before.item()))
            grad_norms_after.append(float(_total_grad_norm(model.parameters()).item()))
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < prev_scale:
                skipped_steps += 1
        else:
            loss.backward()
            norm_before = _total_grad_norm(model.parameters())
            if not torch.isfinite(norm_before):
                invalid_batches += 1
                skipped_steps += 1
                optimizer.zero_grad(set_to_none=True)
                total_batches += 1
                if invalid_batches > max_invalid_batches:
                    raise RuntimeError(f"Exceeded max_invalid_batches ({max_invalid_batches}) due to non-finite FP32 grads.")
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            grad_norms_before.append(float(norm_before.item()))
            grad_norms_after.append(float(_total_grad_norm(model.parameters()).item()))
            optimizer.step()

        with torch.no_grad():
            preds = pred_logits.argmax(dim=-1)
            correct = int(((preds == gold_tokens) & non_pad_mask).sum().item())

        total_loss_sum += float(loss_sum.item())
        total_non_pad_tokens += n_tokens
        total_correct_tokens += correct
        total_batches += 1

    avg_loss = total_loss_sum / max(1, total_non_pad_tokens)
    token_acc = total_correct_tokens / max(1, total_non_pad_tokens)
    return {
        "loss": avg_loss,
        "ppl": math.exp(min(avg_loss, 20.0)),
        "token_acc": token_acc,
        "grad_norm_before": sum(grad_norms_before) / max(1, len(grad_norms_before)),
        "grad_norm_after": sum(grad_norms_after) / max(1, len(grad_norms_after)),
        "invalid_batches": float(invalid_batches),
        "skipped_steps": float(skipped_steps),
        "non_finite_pct": (invalid_batches / max(1, total_batches)) * 100.0,
        "batches_processed": float(total_batches),
        "recipes_processed": float(recipes_processed),
        "tokens_processed": float(total_non_pad_tokens),
    }


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    pad_id: int = 0,
    amp_enabled: bool = False,
    max_batches: Optional[int] = None,
    teacher_forcing_ratio: float = 1.0,
) -> Dict[str, float]:
    """Evaluate model on validation/test loader using teacher-forced cross-entropy by default."""
    if max_batches is not None and max_batches <= 0:
        raise ValueError("max_batches must be > 0")
    model.eval()
    use_amp = bool(amp_enabled and device.type == "cuda")
    total_loss_sum = 0.0
    total_non_pad_tokens = 0
    total_correct_tokens = 0
    total_batches = 0
    recipes_processed = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        recipes_processed += int(batch["input_ids"].size(0))
        total_batches += 1
        max_src_len = int(batch["input_lengths"].max().item())
        src_ids = batch["input_ids"][:, :max_src_len].to(device, non_blocking=True)
        src_lens = batch["input_lengths"].to(device, non_blocking=True)
        max_tgt_len = int(batch["target_lengths"].max().item())
        tgt_ids = batch["target_ids"][:, :max_tgt_len].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            logits = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=teacher_forcing_ratio)

        pred_logits = logits[:, 1:, :].reshape(-1, logits.size(-1)).float()
        gold_tokens = tgt_ids[:, 1:].reshape(-1)
        non_pad_mask = gold_tokens != pad_id
        loss_sum = criterion(pred_logits, gold_tokens)

        preds = pred_logits.argmax(dim=-1)
        correct = int(((preds == gold_tokens) & non_pad_mask).sum().item())

        total_loss_sum += float(loss_sum.item())
        total_non_pad_tokens += int(non_pad_mask.sum().item())
        total_correct_tokens += correct

    avg_loss = total_loss_sum / max(1, total_non_pad_tokens)
    token_acc = total_correct_tokens / max(1, total_non_pad_tokens)
    return {
        "loss": avg_loss,
        "ppl": math.exp(min(avg_loss, 20.0)),
        "token_acc": token_acc,
        "batches_processed": float(total_batches),
        "recipes_processed": float(recipes_processed),
        "tokens_processed": float(total_non_pad_tokens),
    }
