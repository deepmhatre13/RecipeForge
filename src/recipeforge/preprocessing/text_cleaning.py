"""Reusable text normalization utilities for ingredients and cooking instructions."""

import html
import re
from typing import Iterable, List

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_SPACE_RE = re.compile(r"\s+([.,!?;:])")
_MULTI_PUNCT_RE = re.compile(r"([.,!?;:])\1+")
_UNIT_DOT_RE = re.compile(r"\b(tsp|tbsp|oz|lb|lbs|pt|qt|gal|pkg|approx|min|hr|hrs)\.")


def _base_clean(text: str) -> str:
    """Unescape HTML entities, normalize whitespace, and clean repeated punctuation."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = html.unescape(text)
    text = text.replace("\u00a0", " ").replace("\t", " ").replace("\r", " ").replace("\n", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _MULTI_PUNCT_RE.sub(r"\1", text)
    text = _PUNCT_SPACE_RE.sub(r"\1", text)
    return text


def normalize_ingredient(text: str) -> str:
    """Normalize a single ingredient string while preserving quantities, units, and modifiers."""
    cleaned = _base_clean(text).lower()
    cleaned = _UNIT_DOT_RE.sub(r"\1", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip(" ,;")
    return cleaned


def normalize_ingredients_list(ingredients: Iterable[str]) -> List[str]:
    """Normalize a list of ingredient strings, dropping empty entries."""
    result: List[str] = []
    for item in ingredients:
        norm = normalize_ingredient(item)
        if norm:
            result.append(norm)
    return result


def normalize_instruction_step(text: str) -> str:
    """Normalize a single cooking instruction step, preserving verbs, numbers, and durations."""
    cleaned = _base_clean(text).lower()
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_steps_list(steps: Iterable[str]) -> List[str]:
    """Normalize an ordered list of cooking steps without merging them."""
    result: List[str] = []
    for step in steps:
        norm = normalize_instruction_step(step)
        if norm:
            result.append(norm)
    return result


def format_ingredients_input(ingredients: Iterable[str]) -> str:
    """Format normalized ingredients into a single sequence preserving item boundaries."""
    return " , ".join(normalize_ingredients_list(ingredients))


def format_instructions_target(steps: Iterable[str]) -> str:
    """Format ordered normalized steps into a single target sequence preserving step order."""
    return " ".join(normalize_steps_list(steps))
