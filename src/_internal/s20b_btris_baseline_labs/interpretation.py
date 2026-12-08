"""Interpret laboratory evidence and compare result identities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd

from .config import LOW, NEGATIVE, NORMAL_HIGH, POSITIVE


@dataclass(frozen=True)
class Interpretation:
    """A conservative interpretation and its auditable source."""

    interpreted_status: Any
    interpretation_source: str
    interpretation_qc: str


def _norm(value: Any) -> str:
    """Normalize an explicitly reported qualitative token."""
    if pd.isna(value):
        return ""
    return re.sub(r"[\s_-]+", " ", str(value).strip().lower()).strip(" .:;")


def interpret_result(
    row: Mapping[str, Any], kind: str, prespecified_cutoff: float | None = None
) -> Interpretation:
    """Interpret one valid result without inventing clinical thresholds.

    Parameters
    ----------
    row : Mapping[str, Any]
        Laboratory record.
    kind : str
        ``positive`` for serology/cryoglobulins or ``low`` for C4/WBC.
    prespecified_cutoff : float, optional
        Explicit project cutoff. The production configuration supplies none.

    Returns
    -------
    Interpretation
        Nullable status, evidence source, and QC explanation.
    """
    reported = _norm(row.get("reported_interpretation"))
    raw_tokens = [_norm(row.get("result_text")), _norm(row.get("result_raw"))]
    numeric = pd.to_numeric(row.get("result_numeric"), errors="coerce")
    if kind == "positive":
        for token, source in [
            (reported, "reported_interpretation"),
            *[(token, "raw_qualitative_result") for token in raw_tokens],
        ]:
            if token in POSITIVE:
                return Interpretation(True, source, "interpretable")
            if token in NEGATIVE:
                return Interpretation(False, source, "interpretable")
            # ANA status is sometimes reported alongside its titer. Only the
            # explicit standalone status word is interpreted; numeric/operator
            # evidence remains untouched and assay-agnostic.
            if re.search(r"\bpositive\b", token):
                return Interpretation(True, source, "interpretable")
            if re.search(r"\bnegative\b", token):
                return Interpretation(False, source, "interpretable")
        reference = interpret_against_reference(row, kind)
        if reference is not None:
            return reference
        if pd.notna(row.get("reference_range_raw")):
            return Interpretation(
                pd.NA, "uninterpretable", "unparsed_contemporaneous_reference"
            )
        if pd.notna(numeric) and prespecified_cutoff is not None:
            return Interpretation(
                bool(numeric > prespecified_cutoff),
                "prespecified_cutoff",
                "interpretable",
            )
    elif kind == "low":
        if reported in LOW:
            return Interpretation(True, "reported_interpretation", "interpretable")
        if reported in NORMAL_HIGH:
            return Interpretation(False, "reported_interpretation", "interpretable")
        for token in raw_tokens:
            if token in LOW:
                return Interpretation(True, "raw_qualitative_result", "interpretable")
            if token in NORMAL_HIGH:
                return Interpretation(False, "raw_qualitative_result", "interpretable")
        reference = interpret_against_reference(row, kind)
        if reference is not None:
            return reference
        if pd.notna(row.get("reference_range_raw")):
            return Interpretation(
                pd.NA, "uninterpretable", "unparsed_contemporaneous_reference"
            )
        numeric = pd.to_numeric(row.get("result_numeric"), errors="coerce")
        if pd.notna(numeric) and prespecified_cutoff is not None:
            return Interpretation(
                bool(numeric < prespecified_cutoff),
                "prespecified_cutoff",
                "interpretable",
            )
    else:
        raise ValueError(f"Unknown interpretation kind: {kind}")
    return Interpretation(pd.NA, "uninterpretable", "insufficient_explicit_evidence")


def interpret_against_reference(
    row: Mapping[str, Any], kind: str
) -> Interpretation | None:
    """Interpret one row only when its result/reference relation is decisive.

    Censored results are treated as intervals. ``None`` means that the row has
    no structurally parsed range; an ambiguous parsed relation is returned as
    nullable evidence so callers cannot fall through to an unsafe cutoff.
    """
    status = row.get("reference_range_parse_status")
    numeric = pd.to_numeric(row.get("result_numeric"), errors="coerce")
    result_operator = row.get("result_operator")
    result_bound = pd.to_numeric(row.get("result_numeric_bound"), errors="coerce")
    if kind == "low" and status == "parsed_low_high":
        low = pd.to_numeric(row.get("reference_low"), errors="coerce")
        high = pd.to_numeric(row.get("reference_high"), errors="coerce")
        if pd.notna(numeric) and pd.notna(low) and pd.notna(high):
            return Interpretation(
                bool(numeric < low),
                "reference_range_exact_numeric",
                "interpretable",
            )
        if pd.notna(result_bound) and pd.notna(low):
            if result_operator in {"<", "<="} and (
                result_bound < low or (result_bound == low and result_operator == "<")
            ):
                return Interpretation(True, "reference_range_censored", "interpretable")
            if result_operator in {">", ">="} and result_bound >= low:
                return Interpretation(
                    False, "reference_range_censored", "interpretable"
                )
            return Interpretation(
                pd.NA, "reference_range_ambiguous", "interval_crosses_threshold"
            )
        return None
    if kind != "positive" or status != "parsed_one_sided":
        return None
    reference_operator = row.get("reference_operator")
    threshold = pd.to_numeric(row.get("reference_bound"), errors="coerce")
    if reference_operator not in {"<", "<=", ">", ">="} or pd.isna(threshold):
        return None

    def is_negative(value: float) -> bool:
        return {
            "<": value < threshold,
            "<=": value <= threshold,
            ">": value > threshold,
            ">=": value >= threshold,
        }[reference_operator]

    if pd.notna(numeric):
        return Interpretation(
            not is_negative(float(numeric)),
            "reference_range_exact_numeric",
            "interpretable",
        )
    if pd.isna(result_bound) or result_operator not in {"<", "<=", ">", ">="}:
        return None
    bound = float(result_bound)
    decisive_negative = False
    decisive_positive = False
    if reference_operator in {"<", "<="}:
        decisive_negative = result_operator in {"<", "<="} and (
            bound < threshold
            or (bound == threshold and result_operator == "<")
            or (
                bound == threshold
                and result_operator == "<="
                and reference_operator == "<="
            )
        )
        decisive_positive = result_operator in {">", ">="} and (
            bound > threshold
            or (bound == threshold and result_operator == ">")
            or (
                bound == threshold
                and result_operator == ">="
                and reference_operator == "<"
            )
        )
    else:
        decisive_negative = result_operator in {">", ">="} and (
            bound > threshold
            or (bound == threshold and result_operator == ">")
            or (
                bound == threshold
                and result_operator == ">="
                and reference_operator == ">="
            )
        )
        decisive_positive = result_operator in {"<", "<="} and (
            bound < threshold
            or (bound == threshold and result_operator == "<")
            or (
                bound == threshold
                and result_operator == "<="
                and reference_operator == ">"
            )
        )
    if decisive_negative or decisive_positive:
        return Interpretation(
            decisive_positive, "reference_range_censored", "interpretable"
        )
    return Interpretation(
        pd.NA, "reference_range_ambiguous", "interval_crosses_threshold"
    )


def _same_identity(left: pd.Series, right: pd.Series) -> bool:
    """Return whether two rows have strong evidence of one logical observation.

    Specimen type is deliberately excluded as identity evidence: values such as
    ``Blood`` are shared by unrelated draws and assays.
    """

    def same_nonmissing(key: str) -> bool:
        return (
            key in left.index
            and key in right.index
            and pd.notna(left[key])
            and pd.notna(right[key])
            and str(left[key]).strip() != ""
            and str(right[key]).strip() != ""
            and str(left[key]) == str(right[key])
        )

    if same_nonmissing("order_identifier"):
        return True
    if not same_nonmissing("specimen_datetime"):
        return False
    if same_nonmissing("assay"):
        return True
    return same_nonmissing("order_name_original") and same_nonmissing(
        "cluster_name_original"
    )


def _all_same_identity(records: pd.DataFrame) -> bool:
    """Return whether every row is strongly linked to the first row."""
    if len(records) < 2:
        return True
    first = records.iloc[0]
    return all(_same_identity(first, row) for _, row in records.iloc[1:].iterrows())


def _result_signature(row: pd.Series, kind: str) -> tuple[Any, ...]:
    interpreted = interpret_result(row, kind).interpreted_status
    return (
        None if pd.isna(interpreted) else bool(interpreted),
        _norm(row.get("result_raw")),
        row.get("result_numeric") if pd.notna(row.get("result_numeric")) else None,
        _norm(row.get("result_text")),
        _norm(row.get("unit")),
    )
