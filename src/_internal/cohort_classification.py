"""Normalize the historical Sjögren classification field."""

from __future__ import annotations

import pandas as pd

SJD_CLASS_COL = "visit_summary_form__sjogrens_class"
SJD_TARGET_CLASSES = {"1", "2", "4"}
EMPTY_LIKE_LITERALS = {"", "nan", "none", "null", "na", "n/a"}

def sjogrens_class_tokens(value: object) -> list[str]:
    """Extract normalized Sjögren class tokens using the longitudinal 09b logic."""
    if pd.isna(value):
        return []
    tokens: list[str] = []
    for raw_token in str(value).split("|"):
        token = raw_token.strip()
        if token.casefold() in EMPTY_LIKE_LITERALS:
            continue
        numeric = pd.to_numeric(token, errors="coerce")
        if pd.notna(numeric) and float(numeric).is_integer():
            token = str(int(numeric))
        tokens.append(token)
    return tokens
