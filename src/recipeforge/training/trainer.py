"""Reusable training and evaluation loop utilities for Seq2Seq models."""

import math
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _grad_norm(parameters) -> float:
    total_sq = 0.0
    for p in parameters:
        if p.grad is not None:
            param_norm = p.grad.data.norm(2).item()
            total_sq += param_norm * param_norm
    return math.sqrt(total_sq)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    teacher_forcing_ratio: float = 0.5,
    clip_grad: float = 1.0,
    pad_id: int = 0,
) -> Dict[str, float]:
    """Run one training epoch with token-normalized loss and gradient diagnostics."""
    model.train()
    total_loss_sum = 0.0
    total_non_pad_tokens = 0
    total_correct_tokens = 0
    grad_norms_before = []
    grad_norms_after = []
    non_finite_batches = 0
    total_batches = 0

    for batch in loader:
        src_ids = batch["input_ids"].to(device)
        src_lens = batch["input_lengths"].to(device)
        max_tgt_len = int(batch["target_lengths"].max().item())
        tgt_ids = batch["target_ids"][:, :max_tgt_len].to(device)

        optimizer.zero_grad()
        logits = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=teacher_forcing_ratio)

        # Shift by 1: decoder at step t predicts tgt_ids[:, t]
        pred_logits = logits[:, 1:, :].reshape(-1, logits.size(-1))
        gold_tokens = tgt_ids[:, 1:].reshape(-1)
        non_pad_mask = gold_tokens != pad_id
        n_tokens = int(non_pad_mask.sum().item())

        loss_sum = criterion(pred_logits, gold_tokens)
        loss = loss_sum / max(1, n_tokens)
        loss.backward()

        norm_before = _grad_norm(model.parameters())
        if not math.isfinite(norm_before):
            non_finite_batches += 1
        grad_norms_before.append(norm_before)

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        grad_norms_after.append(_grad_norm(model.parameters()))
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
        "non_finite_pct": (non_finite_batches / max(1, total_batches)) * 100.0,
    }


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    pad_id: int = 0,
) -> Dict[str, float]:
    """Evaluate model on validation/test loader with teacher_forcing_ratio=0.0."""
    model.eval()
    total_loss_sum = 0.0
    total_non_pad_tokens = 0
    total_correct_tokens = 0

    for batch in loader:
        src_ids = batch["input_ids"].to(device)
        src_lens = batch["input_lengths"].to(device)
        max_tgt_len = int(batch["target_lengths"].max().item())
        tgt_ids = batch["target_ids"][:, :max_tgt_len].to(device)

        logits = model(src_ids, src_lens, tgt_ids, teacher_forcing_ratio=0.0)
        pred_logits = logits[:, 1:, :].reshape(-1, logits.size(-1))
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
    }
