"""Audit evidence used to interpret core laboratory results."""

from __future__ import annotations

import pandas as pd

from .config import INTERPRETATION_EVIDENCE_ANALYTES, QUALITATIVE_QC_ANALYTES
from .normalization import normalize_normal_range, normalize_qualitative_token


def build_core_interpretation_evidence_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Summarize available interpretation evidence for core analytes.

    Parameters
    ----------
    labs : pd.DataFrame
        Normalized laboratory records with exact semantic annotations.

    Returns
    -------
    pd.DataFrame
        Completeness counts, percentages, and an informational evidence warning.
    """
    rows = []
    for analyte in INTERPRETATION_EVIDENCE_ANALYTES:
        found = labs[labs["canonical_analyte"].eq(analyte)]
        n_rows = len(found)

        def count(column: str) -> int:
            return int(found[column].notna().sum())

        def percent(n_nonmissing: int) -> float:
            return n_nonmissing / n_rows * 100 if n_rows else 0.0

        counts = {
            "result_raw": count("result_raw"),
            "result_numeric": count("result_numeric"),
            "result_operator": count("result_operator"),
            "result_numeric_bound": count("result_numeric_bound"),
            "result_text": count("result_text"),
            "unit": count("unit"),
            "reported_interpretation": count("reported_interpretation"),
            "reference_range_raw": count("reference_range_raw"),
            "reference_low": count("reference_low"),
            "reference_high": count("reference_high"),
        }
        rows.append(
            {
                "canonical_analyte": analyte,
                "n_rows": n_rows,
                "n_patients": found["patient_id"].nunique(),
                **{f"n_{name}_nonmissing": value for name, value in counts.items()},
                **{
                    f"pct_{name}_nonmissing": percent(counts[name])
                    for name in [
                        "result_numeric",
                        "result_operator",
                        "result_numeric_bound",
                        "result_text",
                        "unit",
                        "reported_interpretation",
                        "reference_range_raw",
                        "reference_low",
                        "reference_high",
                    ]
                },
                "core_reference_evidence_missing": bool(
                    counts["result_numeric"] > 0
                    and counts["reference_low"] == 0
                    and counts["reference_high"] == 0
                    and counts["reported_interpretation"] == 0
                ),
            }
        )
    return pd.DataFrame(rows)


def build_core_qualitative_token_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate normalized textual result tokens without patient-level details.

    Parameters
    ----------
    labs : pd.DataFrame
        Normalized laboratory records with exact semantic annotations.

    Returns
    -------
    pd.DataFrame
        Counts and within-analyte percentages for each normalized text token.
    """
    selected = labs[labs["canonical_analyte"].isin(QUALITATIVE_QC_ANALYTES)].copy()
    selected["normalized_result_text"] = selected["result_text"].map(
        normalize_qualitative_token
    )
    selected = selected.dropna(subset=["normalized_result_text"])
    counts = (
        selected.groupby(["canonical_analyte", "normalized_result_text"], dropna=False)
        .size()
        .rename("n_rows")
        .reset_index()
    )
    if counts.empty:
        return pd.DataFrame(
            columns=[
                "canonical_analyte",
                "normalized_result_text",
                "n_rows",
                "pct_within_analyte",
            ]
        )
    counts["pct_within_analyte"] = (
        counts["n_rows"]
        / counts.groupby("canonical_analyte")["n_rows"].transform("sum")
        * 100
    )
    return counts


def build_core_normal_range_token_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw normal-range formats without patient or result details."""
    selected = labs[
        labs["canonical_analyte"].isin(INTERPRETATION_EVIDENCE_ANALYTES[:8])
    ].copy()
    selected["normalized_normal_range"] = selected["reference_range_raw"].map(
        normalize_normal_range
    )
    selected = selected.dropna(subset=["normalized_normal_range"])
    counts = (
        selected.groupby(["canonical_analyte", "normalized_normal_range"], dropna=False)
        .size()
        .rename("n_rows")
        .reset_index()
    )
    columns = [
        "canonical_analyte",
        "normalized_normal_range",
        "n_rows",
        "pct_within_analyte",
    ]
    if counts.empty:
        return pd.DataFrame(columns=columns)
    counts["pct_within_analyte"] = (
        counts["n_rows"]
        / counts.groupby("canonical_analyte")["n_rows"].transform("sum")
        * 100
    )
    return counts[columns]


def build_core_reference_range_parse_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Count closed-vocabulary reference parse outcomes for core analytes."""
    selected = labs[
        labs["canonical_analyte"].isin(INTERPRETATION_EVIDENCE_ANALYTES[:8])
    ]
    counts = (
        selected.groupby(
            ["canonical_analyte", "reference_range_parse_status"], dropna=False
        )
        .size()
        .rename("n_rows")
        .reset_index()
    )
    counts["pct_within_analyte"] = (
        counts["n_rows"]
        / counts.groupby("canonical_analyte")["n_rows"].transform("sum")
        * 100
    )
    return counts


def build_core_result_range_relation_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate result and range forms without exposing patient identifiers."""
    selected = labs[
        labs["canonical_analyte"].isin(INTERPRETATION_EVIDENCE_ANALYTES[:8])
    ].copy()
    operator_forms = {"<": "lt", "<=": "lte", ">": "gt", ">=": "gte"}

    def result_form(row: pd.Series) -> str:
        operator = row.get("result_operator")
        if pd.notna(operator) and operator in operator_forms:
            return f"censored_{operator_forms[operator]}"
        if pd.notna(row.get("result_numeric")):
            return "exact_numeric"
        if pd.notna(row.get("result_text")) and str(row["result_text"]).strip():
            return "qualitative"
        return "missing"

    def range_form(row: pd.Series) -> str:
        status = row.get("reference_range_parse_status")
        if status == "parsed_low_high":
            return "low_high"
        if status == "parsed_one_sided":
            suffix = operator_forms.get(row.get("reference_operator"))
            return f"one_sided_{suffix}" if suffix else "missing"
        return {
            "titer_reference": "titer",
            "qualitative_reference": "qualitative",
        }.get(status, "missing")

    selected["result_form"] = selected.apply(result_form, axis=1)
    selected["range_form"] = selected.apply(range_form, axis=1)
    return (
        selected.groupby(
            ["canonical_analyte", "result_form", "range_form"], dropna=False
        )
        .size()
        .rename("n_rows")
        .reset_index()
    )
