"""Automated tests for RecipeForge evaluation metrics."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recipeforge.evaluation.metrics import compute_bleu, compute_generation_metrics, compute_rouge_l


def test_bleu_and_rouge_perfect_match():
    refs = [["preheat", "oven", "to", "350", "degrees", "f"]]
    hyps = [["preheat", "oven", "to", "350", "degrees", "f"]]
    bleu = compute_bleu(refs, hyps)
    assert bleu["bleu_4"] == 100.0
    assert compute_rouge_l(refs, hyps) == 100.0


def test_generation_metrics_coverage_and_repetition():
    refs = [["mix", "flour", "and", "sugar", "well"]]
    hyps = [["mix", "flour", "flour", "well"]]
    srcs = [["2", "cups", "flour", ",", "1", "cup", "sugar"]]
    m = compute_generation_metrics(refs, hyps, srcs, [True])
    assert m["eos_rate_pct"] == 100.0
    assert m["exact_match_pct"] == 0.0
    assert m["repetition_rate_pct"] > 0.0
    # Meaningful src tokens: {'flour', 'sugar'} -> 'flour' matched = 50%
    assert m["ingredient_coverage_pct"] == 50.0
