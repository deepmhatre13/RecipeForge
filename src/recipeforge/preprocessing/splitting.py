"""Leakage-aware duplicate grouping and deterministic dataset splitting."""

import hashlib
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def _hash_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def canonicalize_ingredients(ingr_text: str) -> str:
    """Canonicalize ingredient list by splitting, normalizing whitespace, deduplicating, and sorting."""
    items = {" ".join(part.strip().lower().split()) for part in str(ingr_text).split(",") if part.strip()}
    return " , ".join(sorted(items))


def assign_leakage_free_groups(
    df: pd.DataFrame,
    ingr_col: str = "norm_ingredients_text",
    steps_col: str = "norm_instructions_text",
    name_col: str = "norm_name",
) -> Tuple[pd.Series, Dict[str, int]]:
    """
    Assign group IDs to prevent exact and conservative near-duplicate leakage across splits.

    Strategy:
    1. Exact normalized (ingredients, instructions) pairs share a group.
    2. Conservative near-duplicate grouping: recipes with identical normalized name AND
       identical sorted normalized ingredient list also share a group (catches minor
       punctuation/phrasing edits of the same recipe without merging distinct recipes
       that merely share a common name).
    """
    canon_ingr = df[ingr_col].astype(str).map(canonicalize_ingredients)
    pair_keys = (canon_ingr + " <==> " + df[steps_col].astype(str)).map(_hash_key)
    name_ingr_keys = (df[name_col].astype(str) + " || " + canon_ingr).map(_hash_key)

    # Union-Find over row indices to merge exact-pair and conservative near-duplicate groups
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_pair: Dict[str, int] = {}
    seen_name_ingr: Dict[str, int] = {}

    for idx, (pk, nk) in enumerate(zip(pair_keys, name_ingr_keys)):
        if pk in seen_pair:
            union(idx, seen_pair[pk])
        else:
            seen_pair[pk] = idx

        if nk in seen_name_ingr:
            union(idx, seen_name_ingr[nk])
        else:
            seen_name_ingr[nk] = idx

    groups = pd.Series([find(i) for i in range(n)], index=df.index, name="group_id")
    stats = {
        "total_rows": n,
        "unique_exact_pairs": len(seen_pair),
        "unique_name_ingr_keys": len(seen_name_ingr),
        "final_groups": int(groups.nunique()),
        "multi_recipe_groups": int((groups.value_counts() > 1).sum()),
    }
    return groups, stats


def grouped_train_val_test_split(
    df: pd.DataFrame,
    group_col: str = "group_id",
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Deterministically split DataFrame by group_col into train/val/test."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    rng = np.random.default_rng(seed)
    unique_groups = np.array(sorted(df[group_col].unique()))
    rng.shuffle(unique_groups)

    n_groups = len(unique_groups)
    n_train = int(round(n_groups * train_ratio))
    n_val = int(round(n_groups * val_ratio))

    train_groups = set(unique_groups[:n_train])
    val_groups = set(unique_groups[n_train : n_train + n_val])
    test_groups = set(unique_groups[n_train + n_val :])

    train_df = df[df[group_col].isin(train_groups)].copy()
    val_df = df[df[group_col].isin(val_groups)].copy()
    test_df = df[df[group_col].isin(test_groups)].copy()

    manifest = {
        "seed": seed,
        "total_rows": len(df),
        "total_groups": n_groups,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "train_pct": round(len(train_df) / len(df) * 100, 2),
        "val_pct": round(len(val_df) / len(df) * 100, 2),
        "test_pct": round(len(test_df) / len(df) * 100, 2),
    }
    return train_df, val_df, test_df, manifest


def verify_no_cross_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "group_id",
) -> Dict[str, int]:
    """Verify zero group overlap across train, validation, and test splits."""
    tr_g = set(train_df[group_col].unique())
    va_g = set(val_df[group_col].unique())
    te_g = set(test_df[group_col].unique())
    overlaps = {
        "train_val_overlap": len(tr_g & va_g),
        "train_test_overlap": len(tr_g & te_g),
        "val_test_overlap": len(va_g & te_g),
    }
    if any(v > 0 for v in overlaps.values()):
        raise ValueError(f"Cross-split group leakage detected: {overlaps}")
    return {
        "train_groups": len(tr_g),
        "val_groups": len(va_g),
        "test_groups": len(te_g),
        **overlaps,
    }


def compute_truncation_stats(
    texts,
    tokenizer,
    max_len: int,
    add_special_tokens: bool = True,
) -> Dict[str, float]:
    """Compute independent truncation counts, percentage, tokens removed, and step-boundary vs mid-step counts."""
    total = 0
    num_truncated = 0
    tokens_removed = 0
    truncated_at_step_boundary = 0
    truncated_mid_step = 0
    step_id = tokenizer.token_to_id.get("<STEP>")

    for txt in texts:
        full_ids = tokenizer.encode(txt, add_special_tokens=add_special_tokens, max_len=None)
        trunc_ids = tokenizer.encode(txt, add_special_tokens=add_special_tokens, max_len=max_len)
        total += 1
        if len(full_ids) > len(trunc_ids):
            num_truncated += 1
            tokens_removed += len(full_ids) - len(trunc_ids)
            if step_id is not None and step_id in full_ids[1:-1]:
                # If the next token in full_ids at the cut point is <STEP>, it was a clean step-boundary cut
                cut_pos = len(trunc_ids) - 1  # position before <EOS>
                if cut_pos < len(full_ids) and full_ids[cut_pos] == step_id:
                    truncated_at_step_boundary += 1
                else:
                    truncated_mid_step += 1
    return {
        "total_examples": total,
        "num_truncated": num_truncated,
        "truncation_pct": round(num_truncated / max(1, total) * 100.0, 4),
        "tokens_removed": tokens_removed,
        "truncated_at_step_boundary": truncated_at_step_boundary,
        "truncated_mid_step": truncated_mid_step,
    }
