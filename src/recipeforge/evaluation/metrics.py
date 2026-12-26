"""Common quantitative evaluation metrics for RecipeForge Seq2Seq models."""

import math
from collections import Counter
from typing import Dict, List, Sequence, Set, Tuple

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "it", "of", "on", "or", "that", "the", "to", "with",
    ",", ".", "!", "?", ";", ":", "cup", "cups", "tsp", "tbsp", "oz", "lb",
    "lbs", "g", "kg", "ml", "l", "teaspoon", "teaspoons", "tablespoon",
    "tablespoons", "pound", "pounds", "ounce", "ounces", "pinch", "dash",
}


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_bleu(
    references: Sequence[Sequence[str]],
    hypotheses: Sequence[Sequence[str]],
    max_n: int = 4,
) -> Dict[str, float]:
    """Compute corpus-level BLEU-1 through BLEU-max_n with add-1 smoothing."""
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    ref_len = 0
    hyp_len = 0

    for ref, hyp in zip(references, hypotheses):
        ref_len += len(ref)
        hyp_len += len(hyp)
        for n in range(1, max_n + 1):
            hyp_ng = _ngrams(hyp, n)
            ref_ng = _ngrams(ref, n)
            total_counts[n - 1] += sum(hyp_ng.values())
            for ng, cnt in hyp_ng.items():
                clipped_counts[n - 1] += min(cnt, ref_ng.get(ng, 0))

    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / max(1, hyp_len))
    precisions = [(clipped_counts[n] + 1.0) / (total_counts[n] + 1.0) for n in range(max_n)]

    scores: Dict[str, float] = {}
    for k in range(1, max_n + 1):
        log_avg = sum(math.log(precisions[i]) for i in range(k)) / k
        scores[f"bleu_{k}"] = round(bp * math.exp(log_avg) * 100.0, 4)
    return scores


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for tok_a in a:
        prev = 0
        for j, tok_b in enumerate(b, start=1):
            temp = dp[j]
            if tok_a == tok_b:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[-1]


def compute_rouge_l(
    references: Sequence[Sequence[str]],
    hypotheses: Sequence[Sequence[str]],
) -> float:
    """Compute average sentence-level ROUGE-L F1 score (0-100)."""
    if not references:
        return 0.0
    f1_scores: List[float] = []
    for ref, hyp in zip(references, hypotheses):
        if not ref or not hyp:
            f1_scores.append(0.0)
            continue
        lcs = _lcs_length(ref, hyp)
        prec = lcs / len(hyp)
        rec = lcs / len(ref)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_scores.append(f1)
    return round(sum(f1_scores) / len(f1_scores) * 100.0, 4)


def compute_generation_metrics(
    ref_tokens_list: Sequence[Sequence[str]],
    hyp_tokens_list: Sequence[Sequence[str]],
    src_tokens_list: Sequence[Sequence[str]],
    eos_terminated_flags: Sequence[bool],
) -> Dict[str, float]:
    """Compute all free-running generation metrics under identical conventions."""
    n = len(ref_tokens_list)
    if n == 0:
        return {}

    bleu = compute_bleu(ref_tokens_list, hyp_tokens_list, max_n=4)
    rouge_l = compute_rouge_l(ref_tokens_list, hyp_tokens_list)

    exact_matches = sum(1 for r, h in zip(ref_tokens_list, hyp_tokens_list) if list(r) == list(h))
    eos_rate = sum(1 for f in eos_terminated_flags if f) / n
    avg_len = sum(len(h) for h in hyp_tokens_list) / n

    # Repeated-token ratio: fraction of adjacent duplicate tokens
    rep_ratios: List[float] = []
    cov_scores: List[float] = []
    for hyp, src in zip(hyp_tokens_list, src_tokens_list):
        if len(hyp) > 1:
            adj_dups = sum(1 for i in range(1, len(hyp)) if hyp[i] == hyp[i - 1])
            rep_ratios.append(adj_dups / (len(hyp) - 1))
        else:
            rep_ratios.append(0.0)

        meaningful_src = {t for t in src if t not in _STOPWORDS and not t.isdigit()}
        if meaningful_src:
            hyp_set = set(hyp)
            cov_scores.append(len(meaningful_src & hyp_set) / len(meaningful_src))
        else:
            cov_scores.append(0.0)

    return {
        **bleu,
        "rouge_l": rouge_l,
        "exact_match_pct": round(exact_matches / n * 100.0, 4),
        "eos_rate_pct": round(eos_rate * 100.0, 4),
        "avg_gen_len": round(avg_len, 2),
        "repetition_rate_pct": round(sum(rep_ratios) / n * 100.0, 4),
        "ingredient_coverage_pct": round(sum(cov_scores) / n * 100.0, 4),
    }
