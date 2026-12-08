"""Summarize semantic coverage and audit unresolved laboratory pairs."""

from __future__ import annotations

import pandas as pd

from .config import CORE_ANALYTES, UNMAPPED_AUDIT_PRIORITIES
from .semantics import (
    CLUSTER_SEMANTICS,
    _is_likely_qualitative_serology,
    _suggest_unmapped_semantic,
)


def build_cluster_coverage(labs: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Build expected-pair coverage plus observed unexpected-pair rows."""
    order_column = (
        "order_name_canonical" if "order_name_canonical" in labs else "order_name"
    )
    cluster_column = (
        "cluster_name_canonical" if "cluster_name_canonical" in labs else "cluster_name"
    )
    stats = (
        labs.groupby([order_column, cluster_column], dropna=False)
        .agg(
            n_rows=("patient_id", "size"),
            n_patients=("patient_id", "nunique"),
            min_date=("lab_date", "min"),
            max_date=("lab_date", "max"),
        )
        .reset_index()
        .rename(columns={order_column: "order_name", cluster_column: "cluster_name"})
    )
    expected = reference.rename(
        columns={
            "order_name": "order_name_expected",
            "cluster_name": "cluster_name_expected",
        }
    )
    expected = expected.merge(
        stats,
        how="left",
        left_on=["order_name_expected", "cluster_name_expected"],
        right_on=["order_name", "cluster_name"],
    )
    expected["found_in_input"] = expected["n_rows"].fillna(0).gt(0)
    expected["expected_cluster_not_found"] = ~expected["found_in_input"]
    unexpected = stats.merge(
        reference[["order_name", "cluster_name"]],
        how="left",
        on=["order_name", "cluster_name"],
        indicator=True,
    )
    unexpected = unexpected[unexpected["_merge"].eq("left_only")].copy()
    unexpected["order_name_expected"] = unexpected["order_name"]
    unexpected["cluster_name_expected"] = unexpected["cluster_name"]
    unexpected["found_in_input"] = True
    unexpected["expected_cluster_not_found"] = False
    return pd.concat([expected, unexpected], ignore_index=True, sort=False)


def build_alias_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Summarize exact alias decisions with original-name provenance."""
    columns = [
        "order_name_original",
        "order_name_canonical",
        "cluster_name_original",
        "cluster_name_canonical",
        "mapping_status",
    ]
    return (
        labs.groupby(columns, dropna=False)
        .agg(
            n_rows=("patient_id", "size"),
            n_patients=("patient_id", "nunique"),
            min_date=("lab_date", "min"),
            max_date=("lab_date", "max"),
        )
        .reset_index()
    )


def build_semantic_mapping_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Summarize semantic completeness for each observed canonical pair."""
    columns = [
        "order_name_canonical",
        "cluster_name_canonical",
        "canonical_analyte",
        "lab_family",
        "analytic_role",
        "semantic_mapping_status",
    ]
    qc = (
        labs.groupby(columns, dropna=False)
        .agg(n_rows=("patient_id", "size"), n_patients=("patient_id", "nunique"))
        .reset_index()
    )
    used = (
        qc["canonical_analyte"].notna()
        & qc["lab_family"].ne("other")
        & qc["analytic_role"].isin({"core", "supporting", "context", "exploratory"})
    )
    deliberately_unused = qc["semantic_mapping_status"].eq("deliberately_unused") & qc[
        "lab_family"
    ].ne("other")
    qc["semantic_mapping_complete"] = used | deliberately_unused
    return qc


def build_semantic_status_summary(labs: pd.DataFrame) -> pd.DataFrame:
    """Summarize observed pairs, rows, and patients by semantic intent."""
    pair_columns = ["order_name_canonical", "cluster_name_canonical"]
    return (
        labs.groupby("semantic_mapping_status", dropna=False)
        .agg(
            n_pairs=(pair_columns[0], lambda values: 0),
            n_rows=("patient_id", "size"),
            n_patients=("patient_id", "nunique"),
        )
        .drop(columns="n_pairs")
        .join(
            labs.groupby("semantic_mapping_status", dropna=False)[pair_columns]
            .apply(lambda group: len(group.drop_duplicates()))
            .rename("n_pairs")
        )[["n_pairs", "n_rows", "n_patients"]]
        .reset_index()
    )


def build_semantic_unresolved_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Return only observed pairs whose semantic meaning remains unresolved."""
    completeness = build_semantic_mapping_qc(labs)[
        ["order_name_canonical", "cluster_name_canonical", "semantic_mapping_complete"]
    ]
    annotated = labs.merge(
        completeness,
        on=["order_name_canonical", "cluster_name_canonical"],
        how="left",
        validate="many_to_one",
    )
    columns = [
        "order_name_original",
        "order_name_canonical",
        "cluster_name_original",
        "cluster_name_canonical",
        "mapping_status",
        "canonical_analyte",
        "lab_family",
        "analytic_role",
    ]
    return (
        annotated.loc[
            ~annotated["semantic_mapping_complete"],
            columns + ["patient_id", "lab_date"],
        ]
        .groupby(columns, dropna=False)
        .agg(
            n_rows=("patient_id", "size"),
            n_patients=("patient_id", "nunique"),
            min_date=("lab_date", "min"),
            max_date=("lab_date", "max"),
        )
        .reset_index()
    )


def build_unmapped_lab_audit(
    labs: pd.DataFrame, reference: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build pair-level candidate and priority-level unmapped laboratory audits.

    Parameters
    ----------
    labs : pd.DataFrame
        Patient laboratory records after semantic annotation and clinical-context
        attachment.
    reference : pd.DataFrame
        Authoritative exact order/cluster pair inventory.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Candidate pairs and a priority summary. Suggestions are informational only
        and are never written back to the longitudinal laboratory records.
    """
    required = {
        "patient_id",
        "order_name_original",
        "cluster_name_original",
        "lab_date",
        "result_valid_for_analysis",
        "result_numeric",
        "result_operator",
        "result_text",
        "unit",
        "mapping_status",
        "semantic_mapping_status",
        "canonical_analyte",
    }
    missing = required - set(labs.columns)
    if missing:
        raise KeyError(f"Laboratory audit input missing: {sorted(missing)}")
    reference_required = {"order_name", "cluster_name"}
    reference_missing = reference_required - set(reference.columns)
    if reference_missing:
        raise KeyError(f"Laboratory reference missing: {sorted(reference_missing)}")

    unmapped = labs.loc[
        labs["canonical_analyte"].isna()
        | labs["semantic_mapping_status"].eq("unexpected_unmapped")
    ].copy()
    pair_columns = ["order_name_original", "cluster_name_original"]
    patient_pair_counts = unmapped.groupby(pair_columns + ["patient_id"], dropna=False)[
        "patient_id"
    ].transform("size")
    unmapped["patient_pair_count"] = patient_pair_counts
    unmapped["is_text_result"] = (
        unmapped["result_text"].notna() & unmapped["result_operator"].isna()
    )
    candidates = (
        unmapped.groupby(pair_columns, dropna=False)
        .agg(
            n_rows=("patient_id", "size"),
            n_patients=("patient_id", "nunique"),
            min_date=("lab_date", "min"),
            max_date=("lab_date", "max"),
            n_valid_results=("result_valid_for_analysis", "sum"),
            n_numeric_exact=("result_numeric", lambda values: values.notna().sum()),
            n_text_results=("is_text_result", "sum"),
            n_unique_units=("unit", lambda values: values.dropna().nunique()),
            units=(
                "unit",
                lambda values: " | ".join(
                    sorted({str(value) for value in values.dropna()})
                ),
            ),
            mapping_status=(
                "mapping_status",
                lambda values: " | ".join(sorted(set(values.dropna()))),
            ),
            semantic_mapping_status=(
                "semantic_mapping_status",
                lambda values: " | ".join(sorted(set(values.dropna()))),
            ),
        )
        .reset_index()
    )
    repetition = (
        unmapped[pair_columns + ["patient_id", "patient_pair_count"]]
        .drop_duplicates(pair_columns + ["patient_id"])
        .groupby(pair_columns, dropna=False)["patient_pair_count"]
        .agg(
            n_patients_ge2=lambda values: values.ge(2).sum(),
            n_patients_ge3=lambda values: values.ge(3).sum(),
        )
        .reset_index()
    )
    candidates = candidates.merge(
        repetition, on=pair_columns, how="left", validate="one_to_one"
    )
    denominator = candidates["n_rows"].where(candidates["n_rows"].ne(0))
    candidates["pct_valid_results"] = candidates["n_valid_results"] / denominator * 100
    candidates["pct_numeric_exact"] = candidates["n_numeric_exact"] / denominator * 100
    candidates["pct_text_results"] = candidates["n_text_results"] / denominator * 100

    reference_pairs = set(
        reference[["order_name", "cluster_name"]].itertuples(index=False, name=None)
    )
    candidates["present_in_reference"] = [
        pair in reference_pairs
        for pair in candidates[pair_columns].itertuples(index=False, name=None)
    ]
    suggestion_columns = [
        "suggested_canonical_analyte",
        "suggested_lab_family",
        "suggested_analytic_role",
        "suggested_mapping_source",
    ]
    suggestions = pd.DataFrame(
        [
            _suggest_unmapped_semantic(order_name, cluster_name)
            for order_name, cluster_name in candidates[pair_columns].itertuples(
                index=False, name=None
            )
        ],
        columns=suggestion_columns,
        index=candidates.index,
    )
    candidates = pd.concat([candidates, suggestions], axis=1)
    candidates["known_cluster_semantic"] = candidates["cluster_name_original"].isin(
        CLUSTER_SEMANTICS
    )
    has_suggestion = candidates["suggested_canonical_analyte"].notna()
    candidates["audit_priority"] = "LOW_COVERAGE"
    candidates.loc[candidates["n_patients"].ge(5), "audit_priority"] = (
        "AMBIGUOUS_REVIEW"
    )
    candidates.loc[
        candidates["n_patients"].ge(5) & has_suggestion, "audit_priority"
    ] = "POSSIBLE_MAP"
    candidates.loc[
        candidates["n_patients"].ge(10) & has_suggestion, "audit_priority"
    ] = "HIGH_PRIORITY_MAP"
    administrative_or_text = (
        candidates["pct_numeric_exact"].eq(0)
        & candidates["pct_text_results"].ge(90)
        & ~has_suggestion
        & ~candidates.apply(
            lambda row: _is_likely_qualitative_serology(
                row["order_name_original"], row["cluster_name_original"]
            ),
            axis=1,
        )
    )
    candidates.loc[administrative_or_text, "audit_priority"] = "ADMINISTRATIVE_OR_TEXT"

    priority_order = pd.CategoricalDtype(UNMAPPED_AUDIT_PRIORITIES, ordered=True)
    candidates["audit_priority"] = candidates["audit_priority"].astype(priority_order)
    candidates = candidates.sort_values(
        ["audit_priority", "n_patients", "n_rows"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    candidate_columns = [
        *pair_columns,
        "n_rows",
        "n_patients",
        "n_patients_ge2",
        "n_patients_ge3",
        "min_date",
        "max_date",
        "n_valid_results",
        "pct_valid_results",
        "n_numeric_exact",
        "pct_numeric_exact",
        "n_text_results",
        "pct_text_results",
        "n_unique_units",
        "units",
        "mapping_status",
        "semantic_mapping_status",
        "present_in_reference",
        "known_cluster_semantic",
        *suggestion_columns,
        "audit_priority",
    ]
    candidates = candidates[candidate_columns]

    priority_by_pair = candidates[pair_columns + ["audit_priority"]]
    summarized_rows = unmapped.merge(
        priority_by_pair, on=pair_columns, how="left", validate="many_to_one"
    )
    summary = (
        summarized_rows.groupby("audit_priority", observed=False)
        .agg(
            n_rows=("patient_id", "size"),
            n_patients_unique=("patient_id", "nunique"),
        )
        .join(
            candidates.groupby("audit_priority", observed=False)
            .size()
            .rename("n_pairs")
        )
        .reindex(UNMAPPED_AUDIT_PRIORITIES, fill_value=0)
        .reset_index()[["audit_priority", "n_pairs", "n_rows", "n_patients_unique"]]
    )
    return candidates, summary


def build_core_mapping_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Report whether every required core analyte is present and complete."""
    rows = []
    for analyte in CORE_ANALYTES:
        found = labs[labs["canonical_analyte"].eq(analyte)]
        rows.append(
            {
                "canonical_analyte": analyte,
                "found_in_input": not found.empty,
                "n_rows": len(found),
                "n_patients": found["patient_id"].nunique(),
                "min_date": found["lab_date"].min(),
                "max_date": found["lab_date"].max(),
                "n_unexpected_alias_rows": int(
                    found["mapping_status"].eq("unexpected_unmapped").sum()
                ),
                "semantic_mapping_complete": bool(
                    found.empty
                    or found[["canonical_analyte", "lab_family", "analytic_role"]]
                    .notna()
                    .all(axis=None)
                ),
            }
        )
    return pd.DataFrame(rows)
