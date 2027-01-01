"""Validation tests for RecipeForge Phase 2 preprocessing, tokenization, and splitting."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recipeforge.preprocessing.splitting import (
    assign_leakage_free_groups,
    grouped_train_val_test_split,
)
from recipeforge.preprocessing.text_cleaning import (
    format_ingredients_input,
    format_instructions_target,
    normalize_ingredient,
    normalize_instruction_step,
)
from recipeforge.preprocessing.tokenizer import RecipeTokenizer, SPECIAL_TOKENS


def test_special_token_ids():
    tok = RecipeTokenizer()
    assert tok.pad_id == 0
    assert tok.unk_id == 1
    assert tok.sos_id == 2
    assert tok.eos_id == 3
    assert SPECIAL_TOKENS == {"<PAD>": 0, "<UNK>": 1, "<SOS>": 2, "<EOS>": 3, "<STEP>": 4}


def test_tokenizer_fit_encode_decode_and_unk():
    texts = ["2 cups flour , 1 tsp salt", "1 cup sugar , 1 tsp salt"]
    tok = RecipeTokenizer(min_freq=1).fit(texts)
    encoded = tok.encode("2 cups cinnamon", add_special_tokens=True)
    assert encoded[0] == tok.sos_id
    assert encoded[-1] == tok.eos_id
    assert tok.unk_id in encoded  # 'cinnamon' is unseen
    decoded_clean = tok.decode(encoded, skip_special_tokens=True)
    decoded_full = tok.decode(encoded, skip_special_tokens=False)
    assert decoded_clean == "2 cups"
    assert "<SOS>" in decoded_full and "<UNK>" in decoded_full and "<EOS>" in decoded_full


def test_tokenizer_save_load_consistency(tmp_path: Path):
    texts = ["preheat oven to 350 f.", "mix flour and sugar."]
    tok = RecipeTokenizer(min_freq=1).fit(texts)
    save_path = tmp_path / "tok.json"
    tok.save(save_path)
    loaded = RecipeTokenizer.load(save_path)
    assert loaded.token_to_id == tok.token_to_id
    assert loaded.encode(texts[0]) == tok.encode(texts[0])


def test_padding_truncation_and_attention_mask():
    tok = RecipeTokenizer(min_freq=1).fit(["a b c d e"])
    seq1 = tok.encode("a b", add_special_tokens=True)        # len 4
    seq2 = tok.encode("a b c d e", add_special_tokens=True, max_len=5)  # truncated to 5
    assert len(seq2) == 5
    assert seq2[0] == tok.sos_id and seq2[-1] == tok.eos_id

    padded, mask, lengths = tok.pad_and_mask([seq1, seq2], max_len=6)
    assert padded.shape == (2, 6)
    assert mask.shape == (2, 6)
    assert list(lengths) == [4, 5]
    assert list(mask[0]) == [1, 1, 1, 1, 0, 0]
    assert padded[0, 4] == tok.pad_id and padded[0, 5] == tok.pad_id


def test_deterministic_vocabulary_construction():
    texts = ["mix butter sugar", "bake butter flour", "mix flour salt"]
    t1 = RecipeTokenizer(min_freq=1).fit(texts)
    t2 = RecipeTokenizer(min_freq=1).fit(texts)
    assert t1.token_to_id == t2.token_to_id


def test_no_val_test_leakage_into_vocab():
    train_texts = ["mix flour and sugar"]
    val_texts = ["saute cardamom and saffron"]
    tok = RecipeTokenizer(min_freq=1).fit(train_texts)
    assert "cardamom" not in tok.token_to_id
    assert "saffron" not in tok.token_to_id
    enc = tok.encode(val_texts[0], add_special_tokens=False)
    assert enc.count(tok.unk_id) >= 2


def test_deterministic_splitting_and_no_duplicate_leakage():
    rows = []
    for i in range(40):
        rows.append({
            "id": 1000 + i,
            "norm_name": f"recipe {i // 2}" if i < 6 else f"recipe {i}",
            "norm_ingredients_text": "flour , sugar" if i < 6 else f"ingr_{i} , salt",
            "norm_instructions_text": "mix and bake" if i < 4 else f"step_{i} and serve",
        })
    df = pd.DataFrame(rows)
    groups, _ = assign_leakage_free_groups(df)
    df["group_id"] = groups

    tr1, va1, te1, m1 = grouped_train_val_test_split(df, seed=42)
    tr2, va2, te2, m2 = grouped_train_val_test_split(df, seed=42)

    assert list(tr1["id"]) == list(tr2["id"])
    assert list(va1["id"]) == list(va2["id"])
    assert list(te1["id"]) == list(te2["id"])
    assert len(tr1) + len(va1) + len(te1) == len(df)
    assert set(tr1["group_id"]).isdisjoint(set(va1["group_id"]))
    assert set(tr1["group_id"]).isdisjoint(set(te1["group_id"]))
    assert set(va1["group_id"]).isdisjoint(set(te1["group_id"]))
    assert m1 == m2


def test_text_normalization_helpers():
    assert normalize_ingredient("1/2 tsp. Vanilla Extract") == "1/2 tsp vanilla extract"
    assert normalize_instruction_step("Preheat oven to 350 degrees F.") == "preheat oven to 350 degrees f."
    assert format_ingredients_input(["2 cups Flour", "1 tsp. Salt"]) == "2 cups flour , 1 tsp salt"
    assert format_instructions_target(["Mix well.", "Bake 20 min."]) == "mix well. <STEP> bake 20 min."
