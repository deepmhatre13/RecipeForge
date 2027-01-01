"""Regression tests for Phase 1 Data Pipeline Integrity."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recipeforge.preprocessing.splitting import assign_leakage_free_groups, canonicalize_ingredients
from recipeforge.preprocessing.text_cleaning import (
    format_instructions_target,
    normalize_ingredient,
    normalize_instruction_step,
)
from recipeforge.preprocessing.tokenizer import RecipeTokenizer, SPECIAL_TOKENS, regex_tokenize


def test_decimal_unicode_accents_and_degrees():
    assert normalize_ingredient("1.5 cups sauté jalapeño") == "1.5 cups sauté jalapeño"
    assert normalize_ingredient("½ tsp salt") == "1/2 tsp salt"
    assert normalize_instruction_step("Bake at 350°F for ¼ hr.") == "bake at 350 degrees f for 1/4 hr."
    toks = regex_tokenize("1.5 cups sauté jalapeño 1/2 tsp <STEP>")
    assert "1.5" in toks
    assert "sauté" in toks
    assert "jalapeño" in toks
    assert "1/2" in toks
    assert "<STEP>" in toks


def test_step_boundary_preservation_and_truncation():
    target = format_instructions_target(["Mix flour.", "Add eggs.", "Bake 20 min."])
    assert target == "mix flour. <STEP> add eggs. <STEP> bake 20 min."

    tok = RecipeTokenizer(min_freq=1).fit([target])
    enc_full = tok.encode(target, add_special_tokens=True)
    assert SPECIAL_TOKENS["<STEP>"] in enc_full

    # Truncate at max_len=8 -> should cut at <STEP> boundary, not mid-step, and end with <EOS>
    enc_trunc = tok.encode(target, add_special_tokens=True, max_len=8)
    assert enc_trunc[0] == tok.sos_id
    assert enc_trunc[-1] == tok.eos_id
    assert len(enc_trunc) <= 8
    decoded = tok.decode(enc_trunc, skip_special_tokens=True)
    assert decoded == "mix flour ."


def test_reordered_ingredients_receive_same_group():
    assert canonicalize_ingredients("flour , sugar , salt") == canonicalize_ingredients("salt , flour , sugar")
    df = pd.DataFrame([
        {"id": 1, "norm_name": "cake", "norm_ingredients_text": "flour , sugar , eggs", "norm_instructions_text": "mix <STEP> bake"},
        {"id": 2, "norm_name": "cake", "norm_ingredients_text": "eggs , flour , sugar", "norm_instructions_text": "mix <STEP> bake"},
        {"id": 3, "norm_name": "soup", "norm_ingredients_text": "water , salt", "norm_instructions_text": "boil"},
    ])
    groups, _ = assign_leakage_free_groups(df)
    assert groups.iloc[0] == groups.iloc[1]
    assert groups.iloc[0] != groups.iloc[2]


import json
import pytest
from recipeforge.preprocessing.splitting import (
    compute_truncation_stats,
    grouped_train_val_test_split,
    verify_no_cross_split_leakage,
)


def test_v1_tokenizer_artifact_rejected(tmp_path: Path):
    v1_path = tmp_path / "v1_tok.json"
    with v1_path.open("w", encoding="utf-8") as f:
        json.dump({
            "min_freq": 2,
            "token_to_id": {"<PAD>": 0, "<UNK>": 1, "<SOS>": 2, "<EOS>": 3, "flour": 4},
            "total_tokens_seen": 10,
            "fitted": True,
        }, f)
    with pytest.raises(ValueError, match="Incompatible tokenizer artifact version"):
        RecipeTokenizer.load(v1_path)


def test_v2_tokenizer_roundtrip_and_invalid_max_len(tmp_path: Path):
    tok = RecipeTokenizer(min_freq=1).fit(["mix flour . <STEP> bake ."])
    p = tmp_path / "v2_tok.json"
    tok.save(p)
    loaded = RecipeTokenizer.load(p)
    assert loaded.token_to_id == tok.token_to_id

    with pytest.raises(ValueError, match="max_len must be >= 2"):
        loaded.encode("mix flour .", add_special_tokens=True, max_len=1)


def test_long_single_step_and_missing_step_delimiter():
    tok = RecipeTokenizer(min_freq=1).fit(["one two three four five six seven"])
    enc = tok.encode("one two three four five six seven", add_special_tokens=True, max_len=6)
    assert len(enc) == 6
    assert enc[0] == tok.sos_id and enc[-1] == tok.eos_id


def test_cross_split_leakage_and_truncation_stats():
    df = pd.DataFrame([
        {"id": i, "norm_name": f"r{i}", "norm_ingredients_text": f"ing{i} , salt", "norm_instructions_text": "mix <STEP> bake"}
        for i in range(20)
    ])
    groups, _ = assign_leakage_free_groups(df)
    df["group_id"] = groups
    tr, va, te, _ = grouped_train_val_test_split(df, seed=42)
    res = verify_no_cross_split_leakage(tr, va, te)
    assert res["train_val_overlap"] == 0
    assert res["train_test_overlap"] == 0
    assert res["val_test_overlap"] == 0

    tok = RecipeTokenizer(min_freq=1).fit(tr["norm_instructions_text"])
    stats = compute_truncation_stats(tr["norm_instructions_text"], tok, max_len=4)
    assert stats["total_examples"] == len(tr)
    assert stats["num_truncated"] == len(tr)
    assert stats["truncation_pct"] == 100.0
    assert stats["tokens_removed"] > 0
