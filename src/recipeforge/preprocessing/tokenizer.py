"""Custom frequency-based regex tokenizer for RecipeForge Seq2Seq models."""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SPECIAL_TOKENS: Dict[str, int] = {
    "<PAD>": 0,
    "<UNK>": 1,
    "<SOS>": 2,
    "<EOS>": 3,
}

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?(?:/[0-9]+)?(?:-[a-z0-9]+)*|[.,!?;:]")


def regex_tokenize(text: str) -> List[str]:
    """Tokenize normalized text into words, numbers/fractions, hyphenated terms, and punctuation."""
    if not isinstance(text, str):
        return []
    return _TOKEN_PATTERN.findall(text.lower())


class RecipeTokenizer:
    """Deterministic frequency-based tokenizer with fixed special token IDs."""

    def __init__(self, min_freq: int = 1) -> None:
        if min_freq < 1:
            raise ValueError("min_freq must be >= 1")
        self.min_freq = min_freq
        self.token_to_id: Dict[str, int] = dict(SPECIAL_TOKENS)
        self.id_to_token: Dict[int, str] = {v: k for k, v in SPECIAL_TOKENS.items()}
        self.token_freqs: Dict[str, int] = {}
        self.total_tokens_seen: int = 0
        self.fitted: bool = False

    @property
    def pad_id(self) -> int:
        return SPECIAL_TOKENS["<PAD>"]

    @property
    def unk_id(self) -> int:
        return SPECIAL_TOKENS["<UNK>"]

    @property
    def sos_id(self) -> int:
        return SPECIAL_TOKENS["<SOS>"]

    @property
    def eos_id(self) -> int:
        return SPECIAL_TOKENS["<EOS>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def fit(self, texts: Iterable[str], min_freq: Optional[int] = None) -> "RecipeTokenizer":
        """Build vocabulary deterministically from training texts only."""
        if min_freq is not None:
            if min_freq < 1:
                raise ValueError("min_freq must be >= 1")
            self.min_freq = min_freq

        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(regex_tokenize(text))

        self.total_tokens_seen = sum(counter.values())
        self.token_freqs = dict(counter)

        self.token_to_id = dict(SPECIAL_TOKENS)
        # Deterministic ordering: highest frequency first, then lexicographical
        kept_tokens = sorted(
            [(tok, freq) for tok, freq in counter.items() if freq >= self.min_freq and tok not in SPECIAL_TOKENS],
            key=lambda x: (-x[1], x[0]),
        )
        for idx, (tok, _) in enumerate(kept_tokens, start=len(SPECIAL_TOKENS)):
            self.token_to_id[tok] = idx

        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        self.fitted = True
        return self

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_len: Optional[int] = None,
    ) -> List[int]:
        """Encode text into a list of token IDs, optionally adding <SOS>/<EOS> and truncating."""
        if not self.fitted:
            raise RuntimeError("Tokenizer must be fitted before calling encode().")

        tokens = regex_tokenize(text)
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokens]

        if add_special_tokens:
            if max_len is not None:
                ids = ids[: max(0, max_len - 2)]
            ids = [self.sos_id] + ids + [self.eos_id]
        elif max_len is not None:
            ids = ids[:max_len]

        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode a sequence of token IDs back into a string."""
        special_ids = set(SPECIAL_TOKENS.values())
        tokens: List[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid in special_ids:
                continue
            tokens.append(self.id_to_token.get(int(tid), "<UNK>"))
        return " ".join(tokens)

    def pad_and_mask(
        self,
        sequences: Sequence[Sequence[int]],
        max_len: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pad batch-first sequences to max_len and return (ids, attention_mask, lengths)."""
        batch_size = len(sequences)
        padded = np.full((batch_size, max_len), self.pad_id, dtype=np.int32)
        mask = np.zeros((batch_size, max_len), dtype=np.int8)
        lengths = np.zeros(batch_size, dtype=np.int32)

        for i, seq in enumerate(sequences):
            trunc = list(seq[:max_len])
            seq_len = len(trunc)
            if seq_len > 0:
                padded[i, :seq_len] = trunc
                mask[i, :seq_len] = 1
            lengths[i] = seq_len

        return padded, mask, lengths

    def vocab_stats(self) -> Dict[str, Any]:
        """Return vocabulary size and coverage statistics."""
        kept_occ = sum(
            freq for tok, freq in self.token_freqs.items()
            if tok in self.token_to_id and tok not in SPECIAL_TOKENS
        )
        unk_occ = self.total_tokens_seen - kept_occ
        unk_rate = (unk_occ / self.total_tokens_seen * 100.0) if self.total_tokens_seen > 0 else 0.0
        return {
            "vocab_size": self.vocab_size,
            "min_freq": self.min_freq,
            "total_tokens_seen": self.total_tokens_seen,
            "kept_occurrences": kept_occ,
            "unk_occurrences": unk_occ,
            "unk_rate_pct": round(unk_rate, 4),
        }

    def save(self, path: Path | str) -> None:
        """Serialize tokenizer state to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "min_freq": self.min_freq,
            "token_to_id": self.token_to_id,
            "total_tokens_seen": self.total_tokens_seen,
            "fitted": self.fitted,
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path | str) -> "RecipeTokenizer":
        """Load tokenizer state from JSON."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {in_path}")
        with in_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls(min_freq=int(payload["min_freq"]))
        tok.token_to_id = {str(k): int(v) for k, v in payload["token_to_id"].items()}
        tok.id_to_token = {v: k for k, v in tok.token_to_id.items()}
        tok.total_tokens_seen = int(payload.get("total_tokens_seen", 0))
        tok.fitted = bool(payload.get("fitted", True))
        return tok
