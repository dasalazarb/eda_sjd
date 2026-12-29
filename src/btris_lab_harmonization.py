"""Reusable rule-family interpretation for longitudinal BTRIS laboratories."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd

# Reviewed source-name aliases only; do not infer equivalence by similarity.
ORDER_NAME_ALIASES = {
    "AMYLASE": "Amylase",
    "ANA HEp-2 Substrate, IgG": "ANA Hep-2 Substrate, IgG",
    "Anti-CCP Ab": "Anti-CCP AB",
    "CRYOGLOBULINS": "Cryoglobulins",
    "RHEUMATOID FACTOR": "Rheumatoid Factor",
    "URIC ACID": "Uric Acid",
    "CRP,High Sensitivity, Comprehensive": "CRP, High Sensitivity, Comprehensive",
    "Vitamin D,  25-Hydroxy Total": "Vitamin D, 25 Hydroxy, Total",
}
CLUSTER_NAME_ALIASES = {
    "Protein Total [Ord: Electroph., Serum] (Blood)":
        "Protein Total [Ord:  Electroph., Serum] (Blood)",
}

# Recovery is restricted to explicit source pairs and reviewed unit spellings.
# The target is an existing reference pair; the raw names and units remain unchanged.
RECOVERY_PAIRS = {
    ('Chem 20 Panel', 'ALT (Blood)'): ('Hepatic Panel', ('U/L',)),
    ('Chem 20 Panel', 'AST (Blood)'): ('Hepatic Panel', ('U/L',)),
    ('Chem 20 Panel', 'Albumin (Blood)'): ('Mineral Panel', ('g/dL',)),
    ('Chem 20 Panel', 'Alkaline Phosphatase (Blood)'): ('Hepatic Panel', ('U/L',)),
    ('Chem 20 Panel', 'BUN (Blood)'): ('Acute Care Panel', ('mg/dL',)),
    ('Chem 20 Panel', 'Bilirubin Direct (Blood)'): ('Hepatic Panel', ('mg/dL',)),
    ('Chem 20 Panel', 'Bilirubin Total (Blood)'): ('Hepatic Panel', ('mg/dL',)),
    ('Chem 20 Panel', 'Creatine Kinase (Blood)'): ('Creatine Kinase', ('U/L',)),
    ('Chem 20 Panel', 'Creatinine (Blood)'): ('Acute Care Panel', ('mg/dL',)),
    ('Chem 20 Panel', 'Glucose (Blood)'): ('Acute Care Panel', ('mg/dL',)),
    ('Chem 20 Panel', 'Lactate Dehydrogenase (LDH) (Blood)'): ('Lactate Dehydrogenase', ('U/L',)),
    ('Chem 20 Panel', 'Magnesium (Blood)'): ('Mineral Panel', ('mmol/L',)),
    ('Chem 20 Panel', 'Phosphorus (Blood)'): ('Mineral Panel', ('mg/dL',)),
    ('Chem 20 Panel', 'Protein Total (Blood)'): ('Protein, Total', ('g/dL',)),
    ('Chem 20 Panel', 'Uric Acid (Blood)'): ('Uric Acid', ('mg/dL',)),
    ('CBC with Differential', 'Basophil % (Blood)'): ('CBC + Diff', ('%',)),
    ('CBC with Differential', 'Basophil Abs (Blood)'): ('CBC + Diff', ('K/uL',)),
    ('CBC with Differential', 'Eosinophil % (Blood)'): ('CBC + Diff', ('%',)),
    ('CBC with Differential', 'Eosinophil Abs (Blood)'): ('CBC + Diff', ('K/uL',)),
    ('CBC with Differential', 'Hematocrit (Blood)'): ('CBC + Diff', ('%',)),
    ('CBC with Differential', 'Hemoglobin (Blood)'): ('CBC + Diff', ('g/dL',)),
    ('CBC with Differential', 'Lymphocytes % (Blood)'): ('CBC + Diff', ('%',)),
    ('CBC with Differential', 'Lymphocytes Abs (Blood)'): ('CBC + Diff', ('K/uL',)),
    ('CBC with Differential', 'MCH (Blood)'): ('CBC + Diff', ('pg',)),
    ('CBC with Differential', 'MCHC (Blood)'): ('CBC + Diff', ('g/dL',)),
    ('CBC with Differential', 'MCV (Blood)'): ('CBC + Diff', ('fL',)),
    ('CBC with Differential', 'MPV (Blood)'): ('CBC + Diff', ('fL',)),
    ('CBC with Differential', 'Monocytes % (Blood)'): ('CBC + Diff', ('%',)),
    ('CBC with Differential', 'Monocytes Abs (Blood)'): ('CBC + Diff', ('K/uL',)),
    ('CBC with Differential', 'Neutrophil % (Blood)'): ('CBC + Diff', ('%',)),
    ('CBC with Differential', 'Neutrophil Abs (Blood)'): ('CBC + Diff', ('K/uL',)),
    ('CBC with Differential', 'Platelet Count (Blood)'): ('CBC + Diff', ('K/uL',)),
    ('CBC with Differential', 'RBC (Blood)'): ('CBC + Diff', ('M/uL',)),
    ('CBC with Differential', 'RDW (Blood)'): ('CBC + Diff', ('%',)),
    ('CBC with Differential', 'WBC (Blood)'): ('CBC + Diff', ('K/uL',)),
    ('CBC', 'Hematocrit (Blood)'): ('CBC + Diff', ('%',)),
    ('CBC', 'Hemoglobin (Blood)'): ('CBC + Diff', ('g/dL',)),
    ('CBC', 'MCH (Blood)'): ('CBC + Diff', ('pg',)),
    ('CBC', 'MCHC (Blood)'): ('CBC + Diff', ('g/dL',)),
    ('CBC', 'MCV (Blood)'): ('CBC + Diff', ('fL',)),
    ('CBC', 'MPV (Blood)'): ('CBC + Diff', ('fL',)),
    ('CBC', 'Nucleated RBC % (Blood)'): ('CBC + Diff', ('/100 WBC',)),
    ('CBC', 'Nucleated RBC Abs (Blood)'): ('CBC + Diff', ('K/mcL', 'K/uL')),
    ('CBC', 'Platelet Count (Blood)'): ('CBC + Diff', ('K/mcL', 'K/uL')),
    ('CBC', 'RBC (Blood)'): ('CBC + Diff', ('M/mcL', 'M/uL')),
    ('CBC', 'RDW (Blood)'): ('CBC + Diff', ('%',)),
    ('CBC', 'WBC (Blood)'): ('CBC + Diff', ('K/mcL', 'K/uL')),
    ('Acute Care', 'BUN (Blood)'): ('Acute Care Panel', ('mg/dL',)),
    ('Acute Care', 'Creatinine (Blood)'): ('Acute Care Panel', ('mg/dL',)),
    ('Acute Care', 'Glucose (Blood)'): ('Acute Care Panel', ('mg/dL',)),
    ('Thyroid Panel', 'TSH (Blood)'): ('Thyroid Stimulating Hormone', ('mcIU/mL', 'uIU/mL')),
    ('Immunoglobulins,Quant. (IgG,IgA,IgM)', 'IgA (Blood)'): ('Immunoglobulins, Quantitative', ('mg/dL',)),
    ('Immunoglobulins,Quant. (IgG,IgA,IgM)', 'IgG (Blood)'): ('Immunoglobulins, Quantitative', ('mg/dL',)),
    ('Immunoglobulins,Quant. (IgG,IgA,IgM)', 'IgM (Blood)'): ('Immunoglobulins, Quantitative', ('mg/dL',)),
    ('Iron and Transferrin Serum', 'Iron % Saturation (Blood)'): ('Iron and Transferrin', ('%',)),
    ('Iron and Transferrin Serum', 'Iron (Blood)'): ('Iron and Transferrin', ('mcg/dL',)),
    ('Iron and Transferrin Serum', 'Transferrin (Blood)'): ('Iron and Transferrin', ('mg/dL',)),
}

def recovery_order_aliases(orders: pd.Series, clusters: pd.Series, units: pd.Series) -> pd.Series:
    """Return the existing target order only for a reviewed pair and unit."""
    lookup = {
        (order, cluster, unit): target
        for (order, cluster), (target, approved_units) in RECOVERY_PAIRS.items()
        for unit in approved_units
    }
    keys = pd.Series(
        list(zip(orders, clusters, units.astype("string").str.strip())),
        index=orders.index,
    )
    return keys.map(lookup).astype("string")


def raw_lab_units(frame: pd.DataFrame) -> pd.Series:
    """Resolve units using the same priority as the laboratory normalizer."""
    columns = {
        re.sub(r"\s+", " ", str(col).replace("\ufeff", " ").strip()).casefold(): col
        for col in frame.columns
    }
    for name in ("Unit", "Units", "Result Unit", "Unit of Measure"):
        if name.casefold() in columns:
            return frame[columns[name.casefold()]]
    return pd.Series(pd.NA, index=frame.index, dtype="string")


POSITIVE_TOKENS = {"POSITIVE", "POS", "REACTIVE", "DETECTED", "PRESENT"}
NEGATIVE_TOKENS = {
    "NEGATIVE",
    "NEG",
    "NONREACTIVE",
    "NON REACTIVE",
    "NOT DETECTED",
    "NOT DETECTABLE",
    "ABSENT",
}
INDETERMINATE_TOKENS = {"INDETERMINATE", "EQUIVOCAL", "BORDERLINE"}


@dataclass(frozen=True)
class HarmonizedResult:
    """A nullable controlled category and its evidence source."""

    category: Any
    source: str


def normalize_qualitative(value: Any) -> str:
    """Normalize case and whitespace without discarding the original evidence."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip()).upper()


def _number(value: Any) -> float | None:
    """Return a finite numeric scalar or ``None``."""
    parsed = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(parsed) else float(parsed)


def _exact_result(row: Mapping[str, Any]) -> float | None:
    """Prefer step 20's exact numeric field, with its legacy numeric fallback."""
    exact = _number(row.get("result_numeric_exact"))
    return exact if exact is not None else _number(row.get("result_numeric"))


def interpret_continuous_range(row: Mapping[str, Any]) -> HarmonizedResult:
    """Classify an exact or censored numeric result against its own range."""
    value = _exact_result(row)
    low = _number(row.get("reference_low"))
    high = _number(row.get("reference_high"))
    if value is not None and low is not None and high is not None:
        category = "LOW" if value < low else "HIGH" if value > high else "NORMAL"
        return HarmonizedResult(category, "reference_range_exact_numeric")

    operator = row.get("result_operator")
    bound = _number(row.get("result_numeric_bound"))
    if bound is None or low is None or high is None:
        return HarmonizedResult(pd.NA, "rule_family")
    if operator in {"<", "<="} and (bound < low or (bound == low and operator == "<")):
        return HarmonizedResult("LOW", "reference_range_censored")
    if operator in {">", ">="} and (
        bound > high or (bound == high and operator == ">")
    ):
        return HarmonizedResult("HIGH", "reference_range_censored")
    return HarmonizedResult(pd.NA, "rule_family")


def _matches_negative_reference(value: float, operator: str, threshold: float) -> bool:
    """Evaluate a value against a reference interval labelled negative."""
    return {
        "<": value < threshold,
        "<=": value <= threshold,
        ">": value > threshold,
        ">=": value >= threshold,
    }[operator]


def interpret_threshold_binary(row: Mapping[str, Any]) -> HarmonizedResult:
    """Classify threshold assays using the contemporaneous one-sided reference."""
    operator = row.get("reference_operator")
    threshold = _number(row.get("reference_bound"))
    if operator not in {"<", "<=", ">", ">="} or threshold is None:
        return HarmonizedResult(pd.NA, "rule_family")
    value = _exact_result(row)
    if value is not None:
        category = (
            "NEGATIVE"
            if _matches_negative_reference(value, operator, threshold)
            else "POSITIVE"
        )
        return HarmonizedResult(category, "reference_range_exact_numeric")

    result_operator = row.get("result_operator")
    bound = _number(row.get("result_numeric_bound"))
    if result_operator not in {"<", "<=", ">", ">="} or bound is None:
        return HarmonizedResult(pd.NA, "rule_family")
    if operator in {"<", "<="}:
        if result_operator in {">", ">="} and (
            bound > threshold
            or (bound == threshold and result_operator == ">")
            or (bound == threshold and result_operator == ">=" and operator == "<")
        ):
            return HarmonizedResult("POSITIVE", "reference_range_censored")
        if result_operator in {"<", "<="} and (
            bound < threshold
            or (bound == threshold and result_operator == "<")
            or (bound == threshold and result_operator == "<=" and operator == "<=")
        ):
            return HarmonizedResult("NEGATIVE", "reference_range_censored")
    else:
        if result_operator in {"<", "<="} and (
            bound < threshold
            or (bound == threshold and result_operator == "<")
            or (bound == threshold and result_operator == "<=" and operator == ">")
        ):
            return HarmonizedResult("POSITIVE", "reference_range_censored")
        if result_operator in {">", ">="} and (
            bound > threshold
            or (bound == threshold and result_operator == ">")
            or (bound == threshold and result_operator == ">=" and operator == ">=")
        ):
            return HarmonizedResult("NEGATIVE", "reference_range_censored")
    return HarmonizedResult(pd.NA, "rule_family")


def interpret_categorical_binary(row: Mapping[str, Any]) -> HarmonizedResult:
    """Map explicit binary and ambiguous qualitative tokens conservatively."""
    candidates = (
        (row.get("reported_interpretation"), "reported_interpretation"),
        (row.get("result_text"), "raw_qualitative_result"),
        (row.get("result_raw"), "raw_qualitative_result"),
    )
    for value, source in candidates:
        token = normalize_qualitative(value)
        if token in POSITIVE_TOKENS:
            return HarmonizedResult("POSITIVE", source)
        if token in NEGATIVE_TOKENS:
            return HarmonizedResult("NEGATIVE", source)
        if token in INDETERMINATE_TOKENS:
            return HarmonizedResult("INDETERMINATE", source)
    return HarmonizedResult(pd.NA, "rule_family")


def interpret_categorical_multiclass(row: Mapping[str, Any]) -> HarmonizedResult:
    """Return a normalized qualitative category without binary coercion."""
    for column in ("result_text", "result_raw"):
        token = normalize_qualitative(row.get(column))
        if token:
            return HarmonizedResult(token, "raw_qualitative_result")
    return HarmonizedResult(pd.NA, "rule_family")
