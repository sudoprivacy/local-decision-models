"""Versioned offline encoding contrast for numeric order cues in role attribution."""

from __future__ import annotations

import unicodedata

import home_base_active_roles as roles
import home_base_target_spans as spans

VERSION = "home.active.roles.decimal.v1"
_DIGITS = "零一二三四五六七八九"


def encode(room, text):
    """Keep digit position and value without changing a name or interpreting an operation.

    Emit one symbol per original codepoint. Never expand or parse multi-digit
    numbers such as a brightness percentage into a Chinese quantity.
    """
    row = roles.encode(room, text)
    seq = row.sequence
    symbols = list(seq.symbols)
    for i, (symbol, (lo, hi)) in enumerate(zip(seq.symbols, seq.offsets, strict=True)):
        if symbol == spans.DIGIT:
            symbols[i] = _DIGITS[unicodedata.decimal(text[lo:hi])]
    return roles.Input(spans.Row(tuple(symbols), seq.offsets), row.first, row.second)


def predict(model, rows):
    """Use only a frozen vocabulary with a distinct embedding for every digit in use."""
    if any(
        ch in _DIGITS and ch not in model.lookup
        for row in rows
        for ch in row.sequence.symbols
        if type(ch) is str
    ):
        raise ValueError("unrepresented_numeric_role")
    return model.predict(rows)
