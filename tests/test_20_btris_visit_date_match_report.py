"""Synthetic tests for the step-20 longitudinal BTRIS laboratory table."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
MODULE_PATH = REPO_ROOT / "src" / "20_btris_visit_date_match_report.py"
spec = importlib.util.spec_from_file_location("btris_lab_records", MODULE_PATH)
btris = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = btris
assert spec.loader is not None
spec.loader.exec_module(btris)


def _reference(*pairs: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame(pairs, columns=["order_name", "cluster_name"]).assign(
        canonical_analyte=pd.NA, lab_family="other", analytic_role="currently_unused"
    )


def _raw(
    dates: list[str],
    order: str = "C3/C4",
    cluster: str = "Complement C4 (Blood)",
    values: list[str] | None = None,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "MRN": ["001-23"] * len(dates),
            "Order Name": [order] * len(dates),
            "Cluster Name": [cluster] * len(dates),
            "Collected Date Time": dates,
            "Observation Value": values or ["7.4"] * len(dates),
            "Result Status": ["Final"] * len(dates),
        }
    )


def _spine() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": ["123", "123"],
            "clinical_episode_id": ["e1", "e2"],
            "episode_start_date": ["2019-12-28", "2020-12-28"],
            "clinical_anchor_date": ["2020-01-01", "2021-01-01"],
            "episode_end_date": ["2020-01-05", "2021-01-05"],
            "clinical_baseline_episode_id": ["e1", "e1"],
            "clinical_baseline_date": ["2020-01-01", "2020-01-01"],
        }
    )


def test_source_schema_qc_is_structural_and_has_one_row_per_column() -> None:
    raw = pd.DataFrame({"Foo": ["secret"], "Bar": ["2020-01-01"], "UnitX": ["mg/dL"]})

    qc = btris.build_source_schema_qc(raw, "Lab.csv")

    assert qc["raw_column_name"].tolist() == ["Foo", "Bar", "UnitX"]
    assert list(qc.columns) == [
        "source_file",
        "raw_column_name",
        "dtype",
        "n_rows",
        "n_nonmissing",
        "pct_nonmissing",
    ]
    assert not qc.astype("string").eq("secret").any(axis=None)


def test_field_resolution_uses_only_confirmed_aliases_and_exposes_no_values() -> None:
    raw = pd.DataFrame({"UnitX": ["secret-unit"], "Result": ["secret-result"]})

    unresolved = btris.build_field_resolution_qc(raw, "Lab.csv")
    confirmed = btris.build_field_resolution_qc(
        raw, "Lab.csv", column_aliases={"unit": ["UnitX"]}
    )

    unresolved_unit = unresolved[unresolved["target_field"].eq("unit")].iloc[0]
    confirmed_unit = confirmed[confirmed["target_field"].eq("unit")].iloc[0]
    assert not bool(unresolved_unit["resolved"])
    assert pd.isna(unresolved_unit["resolved_raw_column"])
    assert bool(confirmed_unit["resolved"])
    assert confirmed_unit["resolved_raw_column"] == "UnitX"
    assert (
        not confirmed.astype("string")
        .isin(["secret-unit", "secret-result"])
        .any(axis=None)
    )


def test_qualitative_token_qc_normalizes_but_does_not_classify() -> None:
    labs = pd.DataFrame(
        {
            "canonical_analyte": ["anti_ro_ssa"] * 3,
            "result_text": ["Positive", " positive ", "<1.0"],
        }
    )

    qc = btris.build_core_qualitative_token_qc(labs)

    assert qc.set_index("normalized_result_text")["n_rows"].to_dict() == {
        "positive": 2,
        "<1.0": 1,
    }


@pytest.mark.parametrize(
    "date,expected",
    [
        ("2020-01-01", 0),
        ("2019-03-07", -300),
        ("2017-01-01", -1095),
        ("2020-01-16", 15),
        ("2025-01-01", 1827),
    ],
)
def test_all_temporal_histories_are_preserved(date: str, expected: int) -> None:
    labs = btris.normalize_lab_records(_raw([date]))
    output, _ = btris.attach_clinical_context(labs, _spine())
    assert len(output) == 1
    assert output.loc[0, "days_from_clinical_baseline"] == expected


def test_episode_matching_priorities_and_unmatched_retention() -> None:
    labs = btris.normalize_lab_records(_raw(["2020-01-03", "2021-01-10", "2022-06-01"]))
    output, _ = btris.attach_clinical_context(labs, _spine())
    assert output["episode_match_method"].tolist() == [
        "inside_episode_window",
        "closest_anchor_le10d",
        "no_episode_match",
    ]
    assert pd.isna(output.iloc[2]["matched_clinical_episode_id"])


def test_inside_episode_with_missing_anchor_is_retained() -> None:
    spine = _spine().iloc[[0]].copy()
    spine.loc[:, "clinical_anchor_date"] = pd.NaT
    labs = btris.normalize_lab_records(_raw(["2020-01-03"]))

    output, ambiguous = btris.attach_clinical_context(labs, spine)

    assert len(output) == 1
    assert output.loc[0, "matched_clinical_episode_id"] == "e1"
    assert output.loc[0, "episode_match_method"] == "inside_episode_window"
    assert pd.isna(output.loc[0, "matched_clinical_anchor_date"])
    assert pd.isna(output.loc[0, "days_from_clinical_anchor"])
    assert not bool(output.loc[0, "episode_match_ambiguous"])
    assert ambiguous.empty


def test_overlapping_episodes_with_missing_anchors_are_ambiguous() -> None:
    spine = _spine().iloc[[0]].copy()
    second = spine.copy()
    second.loc[:, "clinical_episode_id"] = "e2"
    spine.loc[:, "clinical_anchor_date"] = pd.NaT
    second.loc[:, "clinical_anchor_date"] = pd.NaT
    episodes = pd.concat([spine, second], ignore_index=True)
    labs = btris.normalize_lab_records(_raw(["2020-01-03"]))

    output, ambiguous = btris.attach_clinical_context(labs, episodes)

    assert len(output) == 1
    assert output.loc[0, "episode_match_method"] == "ambiguous"
    assert bool(output.loc[0, "episode_match_ambiguous"])
    assert pd.isna(output.loc[0, "matched_clinical_episode_id"])
    assert pd.isna(output.loc[0, "matched_clinical_anchor_date"])
    assert pd.isna(output.loc[0, "days_from_clinical_anchor"])
    assert len(ambiguous) == 1
    assert {
        ambiguous.loc[0, "candidate_episode_id_1"],
        ambiguous.loc[0, "candidate_episode_id_2"],
    } == {"e1", "e2"}


def test_exact_tie_is_ambiguous_and_not_assigned() -> None:
    spine = _spine().iloc[[0]].copy()
    second = spine.copy()
    spine.loc[:, "clinical_episode_id"] = "left"
    spine.loc[:, ["episode_start_date", "episode_end_date", "clinical_anchor_date"]] = [
        "2019-12-01",
        "2019-12-02",
        "2020-01-01",
    ]
    second.loc[:, "clinical_episode_id"] = "right"
    second.loc[
        :, ["episode_start_date", "episode_end_date", "clinical_anchor_date"]
    ] = ["2020-01-20", "2020-01-21", "2020-01-03"]
    output, ambiguous = btris.attach_clinical_context(
        btris.normalize_lab_records(_raw(["2020-01-02"])), pd.concat([spine, second])
    )
    assert bool(output.loc[0, "episode_match_ambiguous"])
    assert pd.isna(output.loc[0, "matched_clinical_episode_id"])
    assert {
        ambiguous.loc[0, "candidate_episode_id_1"],
        ambiguous.loc[0, "candidate_episode_id_2"],
    } == {"left", "right"}


def test_expected_missing_and_unexpected_cluster_qc() -> None:
    reference = _reference(
        ("C3/C4", "Complement C4 (Blood)"), ("CBC + Diff", "WBC (Blood)")
    )
    annotated = btris.annotate_expected_pairs(
        btris.normalize_lab_records(
            pd.concat(
                [_raw(["2020-01-01"]), _raw(["2020-01-02"], "Novel", "Novel cluster")]
            )
        ),
        reference,
    )
    coverage = btris.build_cluster_coverage(annotated, reference)
    assert annotated["unexpected_cluster_name"].tolist() == [False, True]
    expected = coverage.iloc[:2]
    assert expected["found_in_input"].tolist() == [True, False]
    assert expected["expected_cluster_not_found"].tolist() == [False, True]


def test_raw_result_is_preserved_and_not_reported_is_not_negative() -> None:
    labs = btris.normalize_lab_records(
        _raw(["2020-01-01", "2020-01-02"], values=["7.4", "Not Reported"])
    )
    assert labs["result_raw"].tolist() == ["7.4", "Not Reported"]
    assert labs.loc[0, "result_numeric"] == 7.4
    assert pd.isna(labs.loc[1, "result_numeric"])
    assert labs.loc[1, "result_text"] == "Not Reported"


@pytest.mark.parametrize(
    ("raw_value", "exact", "operator", "bound"),
    [
        ("7.4", 7.4, None, None),
        (">8.0", None, ">", 8.0),
        ("<15", None, "<", 15.0),
        ("> 8.0", None, ">", 8.0),
        ("Positive 1:320", None, None, None),
    ],
)
def test_numeric_result_parser_separates_exact_and_censored_evidence(
    raw_value: str,
    exact: float | None,
    operator: str | None,
    bound: float | None,
) -> None:
    parsed = btris.parse_numeric_result(raw_value)

    assert parsed.exact == exact
    assert parsed.operator == operator
    assert parsed.bound == bound
    normalized = btris.normalize_lab_records(_raw(["2020-01-01"], values=[raw_value]))
    assert normalized.loc[0, "result_operator"] == operator or (
        operator is None and pd.isna(normalized.loc[0, "result_operator"])
    )
    if exact is None:
        assert pd.isna(normalized.loc[0, "result_numeric"])
        assert pd.isna(normalized.loc[0, "result_numeric_exact"])
    else:
        assert normalized.loc[0, "result_numeric"] == exact
        assert normalized.loc[0, "result_numeric_exact"] == exact
    if bound is None:
        assert pd.isna(normalized.loc[0, "result_numeric_bound"])
    else:
        assert normalized.loc[0, "result_numeric_bound"] == bound


def test_btris_evidence_aliases_and_normal_range_qc() -> None:
    raw = (
        _raw(["2020-01-01"])
        .drop(columns="Result Status")
        .assign(
            **{
                "Unit of Measure": " mg/dL ",
                "Normal Range": " 4.0   -  10.0 ",
                "Observation Comment": "assay documentation",
                "Observation Note": "source note",
                "Status": "Final",
                "Order ID": "ORDER-1",
            }
        )
    )
    normalized = btris.normalize_lab_records(raw)
    annotated = normalized.assign(canonical_analyte="complement_c4")

    assert normalized.loc[0, "unit"] == " mg/dL "
    assert normalized.loc[0, "reference_range_raw"] == " 4.0   -  10.0 "
    assert normalized.loc[0, "reference_range_parse_status"] == "parsed_low_high"
    assert normalized.loc[0, "reference_low"] == 4.0
    assert normalized.loc[0, "reference_high"] == 10.0
    assert normalized.loc[0, "observation_comment"] == "assay documentation"
    assert normalized.loc[0, "observation_note"] == "source note"
    assert normalized.loc[0, "result_status"] == "Final"
    assert normalized.loc[0, "order_identifier"] == "ORDER-1"
    qc = btris.build_core_normal_range_token_qc(annotated)
    assert qc.loc[0, "normalized_normal_range"] == "4.0 - 10.0"
    assert qc.loc[0, "n_rows"] == 1
    assert qc.loc[0, "pct_within_analyte"] == 100.0


@pytest.mark.parametrize(
    ("raw", "low", "high", "operator", "bound", "status"),
    [
        ("15-57", 15.0, 57.0, None, None, "parsed_low_high"),
        ("3.98-10.04", 3.98, 10.04, None, None, "parsed_low_high"),
        ("<15", None, None, "<", 15.0, "parsed_one_sided"),
        ("<1.0 (negative)", None, None, "<", 1.0, "parsed_one_sided"),
        ("<1:80 (negative)", None, None, None, None, "titer_reference"),
        ("negative", None, None, None, None, "qualitative_reference"),
    ],
)
def test_parse_reference_range_structurally(
    raw: str,
    low: float | None,
    high: float | None,
    operator: str | None,
    bound: float | None,
    status: str,
) -> None:
    """Confirmed core formats retain exact structure without interpretation."""
    parsed = btris.parse_reference_range(raw)
    assert parsed.low == low
    assert parsed.high == high
    assert parsed.operator == operator
    assert parsed.bound == bound
    assert parsed.status == status


def test_unmapped_lab_audit_counts_repetition_and_suggests_known_cluster() -> None:
    raw = pd.DataFrame(
        {
            "MRN": ["1", "1", "1", "2", "2", "3", "4", "5", "6", "7"],
            "Order Name": ["Novel order"] * 10,
            "Cluster Name": ["Creatinine (Blood)"] * 10,
            "Collected Date Time": pd.date_range("2020-01-01", periods=10),
            "Observation Value": ["1.0", "<1.1", "text"] + ["2.0"] * 7,
            "Unit": ["mg/dL"] * 9 + ["g/L"],
            "Result Status": ["Final"] * 10,
        }
    )
    reference = _reference(("Expected", "Expected cluster"))
    labs = btris.annotate_expected_pairs(btris.normalize_lab_records(raw), reference)

    candidates, summary = btris.build_unmapped_lab_audit(labs, reference)

    candidate = candidates.iloc[0]
    assert candidate["n_rows"] == 10
    assert candidate["n_patients"] == 7
    assert candidate["n_patients_ge2"] == 2
    assert candidate["n_patients_ge3"] == 1
    assert candidate["n_numeric_exact"] == 8
    assert candidate["pct_numeric_exact"] == 80.0
    assert candidate["units"] == "g/L | mg/dL"
    assert not bool(candidate["present_in_reference"])
    assert bool(candidate["known_cluster_semantic"])
    assert candidate["suggested_canonical_analyte"] == "creatinine"
    assert candidate["suggested_mapping_source"] == "cluster_semantic_fallback"
    assert candidate["audit_priority"] == "POSSIBLE_MAP"
    possible = summary.set_index("audit_priority").loc["POSSIBLE_MAP"]
    assert possible[["n_pairs", "n_rows", "n_patients_unique"]].tolist() == [
        1,
        10,
        7,
    ]


def test_unmapped_qualitative_serology_is_not_labeled_administrative() -> None:
    labs = btris.annotate_expected_pairs(
        btris.normalize_lab_records(
            _raw(
                ["2020-01-01"],
                order="Novel Antibody",
                cluster="Novel Antibody (Blood)",
                values=["Positive"],
            )
        ),
        _reference(("Expected", "Expected cluster")),
    )

    candidates, _ = btris.build_unmapped_lab_audit(
        labs, _reference(("Expected", "Expected cluster"))
    )

    assert candidates.loc[0, "audit_priority"] == "LOW_COVERAGE"


def test_unmapped_lab_audit_rejects_missing_required_columns() -> None:
    with pytest.raises(KeyError, match="Laboratory audit input missing"):
        btris.build_unmapped_lab_audit(
            pd.DataFrame({"patient_id": ["1"]}),
            _reference(("Expected", "Expected cluster")),
        )


def test_ro52_ro60_and_ssa_remain_distinct() -> None:
    pairs = [
        ("ENA Evaluation", "SS-A/Ro Ab, IgG (Blood)"),
        ("Ro52 & Ro60 Antibodies, IgG", "SS-Ro52 Ab, IgG (Blood)"),
        ("Ro52 & Ro60 Antibodies, IgG", "SS-Ro60 Ab, IgG (Blood)"),
    ]
    reference = _reference(*pairs)
    for index, pair in enumerate(pairs):
        reference.loc[index, ["canonical_analyte", "lab_family", "analytic_role"]] = (
            btris.SEMANTIC_OVERRIDES[pair]
        )
    rows = pd.concat([_raw(["2020-01-01"], *pair) for pair in pairs], ignore_index=True)
    output = btris.annotate_expected_pairs(btris.normalize_lab_records(rows), reference)
    assert output["canonical_analyte"].tolist() == [
        "anti_ro_ssa",
        "anti_ro52",
        "anti_ro60",
    ]


def test_ana_components_are_not_collapsed() -> None:
    clusters = [
        "Antinuclear Antibody (ANA) HEp-2 Substrate (Blood)",
        "Antinuclear Antibody (ANA) HEp-2 Substrate Titer (Blood)",
        "Antinuclear Antibody (ANA) HEp-2 Substrate Pattern (Blood)",
    ]
    pairs = [("ANA", cluster) for cluster in clusters]
    rows = pd.concat([_raw(["2020-01-01"], *pair) for pair in pairs])
    output = btris.annotate_expected_pairs(
        btris.normalize_lab_records(rows), _reference(*pairs)
    )
    assert len(output) == 3
    assert output["cluster_name"].tolist() == clusters


def test_reference_requires_all_256_exact_pairs(tmp_path: Path) -> None:
    path = tmp_path / "reference.csv"
    _reference(("only", "one")).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Expected 256 exact pairs"):
        btris.load_reference(path)


def test_patient_without_baseline_is_retained() -> None:
    spine = _spine().copy()
    spine[["clinical_baseline_episode_id", "clinical_baseline_date"]] = pd.NA
    output, _ = btris.attach_clinical_context(
        btris.normalize_lab_records(_raw(["2020-01-01"])), spine
    )
    assert len(output) == 1
    assert not bool(output.loc[0, "has_clinical_baseline"])
    assert pd.isna(output.loc[0, "days_from_clinical_baseline"])


@pytest.mark.parametrize(
    "original,canonical,cluster,analyte",
    [
        (
            "RHEUMATOID FACTOR",
            "Rheumatoid Factor",
            "Rheumatoid Factor (Blood)",
            "rheumatoid_factor",
        ),
        ("CRYOGLOBULINS", "Cryoglobulins", "Cryoglobulins (Blood)", "cryoglobulins"),
    ],
)
def test_explicit_historical_aliases_preserve_original(
    original: str, canonical: str, cluster: str, analyte: str
) -> None:
    output = btris.annotate_expected_pairs(
        btris.normalize_lab_records(_raw(["2020-01-01"], original, cluster)),
        _reference((canonical, cluster)),
    )
    assert output.loc[0, "order_name_original"] == original
    assert output.loc[0, "order_name_canonical"] == canonical
    assert output.loc[0, "mapping_status"] == "explicit_alias"
    assert output.loc[0, "canonical_analyte"] == analyte


def test_similar_unapproved_order_is_not_aliased() -> None:
    output = btris.annotate_expected_pairs(
        btris.normalize_lab_records(
            _raw(["2020-01-01"], "RHEUMATOID FACTOR TEST", "Rheumatoid Factor (Blood)")
        ),
        _reference(("Rheumatoid Factor", "Rheumatoid Factor (Blood)")),
    )
    assert output.loc[0, "order_name_canonical"] == "RHEUMATOID FACTOR TEST"
    assert output.loc[0, "mapping_status"] == "unexpected_unmapped"
    assert pd.isna(output.loc[0, "canonical_analyte"])


def test_missing_cluster_is_unexpected_and_not_inferred() -> None:
    raw = _raw(["2020-01-01"], "C3/C4", "placeholder")
    raw.loc[0, "Cluster Name"] = pd.NA
    output = btris.annotate_expected_pairs(
        btris.normalize_lab_records(raw),
        _reference(("C3/C4", "Complement C4 (Blood)")),
    )
    assert output.loc[0, "mapping_status"] == "unexpected_unmapped"
    assert bool(output.loc[0, "unexpected_cluster_name"])
    assert pd.isna(output.loc[0, "canonical_analyte"])


def test_required_semantic_components_remain_distinct() -> None:
    pairs = [
        ("Anti-Nuclear Antibody", "Antinuclear Antibody (ANA) (Blood)"),
        (
            "ANA Hep-2 Substrate, IgG",
            "Antinuclear Antibody (ANA) HEp-2 Substrate (Blood)",
        ),
        (
            "ANA Hep-2 Substrate, IgG",
            "Antinuclear Antibody (ANA) HEp-2 Substrate Titer (Blood)",
        ),
        (
            "ANA Hep-2 Substrate, IgG",
            "Antinuclear Antibody (ANA) HEp-2 Substrate Pattern (Blood)",
        ),
        (
            "ANA Hep-2 Substrate, IgG",
            "Antinuclear Antibody (ANA) HEp-2 Cytoplasmic Pattern (Blood)",
        ),
        ("C3/C4", "Complement C3 (Blood)"),
        ("C3/C4", "Complement C4 (Blood)"),
        ("CBC + Diff", "WBC (Blood)"),
        ("CBC + Diff", "Neutrophil Abs (Blood)"),
        ("CBC + Diff", "Lymphocytes Abs (Blood)"),
        ("CBC + Diff", "Hemoglobin (Blood)"),
        ("CBC + Diff", "Platelet Count (Blood)"),
    ]
    rows = pd.concat([_raw(["2020-01-01"], *pair) for pair in pairs])
    output = btris.annotate_expected_pairs(
        btris.normalize_lab_records(rows), _reference(*pairs)
    )
    assert output["canonical_analyte"].tolist() == [
        "ana_status",
        "ana_hep2_status",
        "ana_hep2_titer",
        "ana_hep2_pattern",
        "ana_hep2_cytoplasmic_pattern",
        "complement_c3",
        "complement_c4",
        "wbc",
        "anc",
        "lymphocyte_count",
        "hemoglobin",
        "platelet_count",
    ]
    assert output["canonical_analyte"].is_unique


@pytest.mark.parametrize(
    "order,cluster,analyte,family,role",
    [
        ("ESR", "ESR (Blood)", "esr", "dynamic_inflammatory", "exploratory"),
        (
            "CRP, High Sensitivity, Comprehensive",
            "C-Reactive Protein, High Sensitivity (Blood)",
            "crp_high_sensitivity",
            "dynamic_inflammatory",
            "exploratory",
        ),
        ("Hepatic Panel", "ALT (Blood)", "alt", "dynamic_hepatic", "supporting"),
        ("Hepatic Panel", "AST (Blood)", "ast", "dynamic_hepatic", "supporting"),
        (
            "Hemoglobin A1C",
            "Hemoglobin A1C (Blood)",
            "hemoglobin_a1c",
            "chronic_metabolic",
            "context",
        ),
        (
            "Hemoglobin A1C",
            "Est. Avg. Glucose (Blood)",
            "estimated_average_glucose",
            "chronic_metabolic",
            "supporting",
        ),
        (
            "Lipid Panel",
            "LDL Cholesterol Calculated (Blood)",
            "ldl_cholesterol_calculated",
            "chronic_metabolic",
            "context",
        ),
        (
            "Lipid Panel",
            "LDL Cholesterol Direct (Blood)",
            "ldl_cholesterol_direct",
            "chronic_metabolic",
            "context",
        ),
        (
            "Thyroid Stimulating Hormone",
            "TSH (Blood)",
            "tsh",
            "chronic_endocrine",
            "context",
        ),
        ("HLA", "HLA-A* (Blood)", "hla_a", "fixed_genetic", "exploratory"),
        (
            "Screening",
            "HCV (HepC) Ab (Blood)",
            "hepatitis_c_antibody",
            "infection_screening",
            "context",
        ),
        (
            "PT/PTT",
            "PTT (Blood)",
            "partial_thromboplastin_time",
            "procedural",
            "context",
        ),
        (
            "Pregnancy",
            "Pregnancy Test (Urine)",
            "urine_pregnancy_test",
            "pregnancy_time_specific",
            "context",
        ),
    ],
)
def test_extended_clinical_semantics(order, cluster, analyte, family, role) -> None:
    output = btris.annotate_expected_pairs(
        btris.normalize_lab_records(_raw(["2020-01-01"], order, cluster)),
        _reference((order, cluster)),
    )
    assert output.loc[
        0, ["canonical_analyte", "lab_family", "analytic_role"]
    ].tolist() == [analyte, family, role]


def test_semantic_intent_distinguishes_reviewed_unused_from_unexpected() -> None:
    reference = _reference(("CBC + Diff", "Schistocytes (Blood)"))
    rows = pd.concat(
        [
            _raw(["2020-01-01"], "CBC + Diff", "Schistocytes (Blood)"),
            _raw(["2020-01-02"], "Acute Care Panel", pd.NA),
            _raw(["2020-01-03"], "Anti-N SARS-CoV-2 Antibodies", pd.NA),
        ]
    )
    output = btris.annotate_expected_pairs(btris.normalize_lab_records(rows), reference)
    qc = btris.build_semantic_mapping_qc(output)
    assert output["semantic_mapping_status"].tolist() == [
        "deliberately_unused",
        "unexpected_unmapped",
        "unexpected_unmapped",
    ]
    assert qc.set_index("order_name_canonical")["semantic_mapping_complete"].to_dict() == {
        "CBC + Diff": True,
        "Acute Care Panel": False,
        "Anti-N SARS-CoV-2 Antibodies": False,
    }
    assert len(btris.build_semantic_unresolved_qc(output)) == 2


def test_semantic_annotation_does_not_change_episode_matching_counts() -> None:
    normalized = btris.normalize_lab_records(_raw(["2020-01-03", "2021-01-10"]))
    before, _ = btris.attach_clinical_context(normalized, _spine())
    annotated = btris.annotate_expected_pairs(
        normalized, _reference(("C3/C4", "Complement C4 (Blood)"))
    )
    after, _ = btris.attach_clinical_context(annotated, _spine())
    assert (
        before["episode_match_method"].value_counts().to_dict()
        == after["episode_match_method"].value_counts().to_dict()
    )


def test_lab_dates_resolve_per_record_with_provenance():
    raw = _raw(["2020-01-01 12:00", None, "invalid", None, None, None])
    raw["Collected Date"] = [None, "01/02/2020", None, None, None, None]
    raw["Specimen Date Time"] = [None, None, "2020-01-03", None, None, None]
    raw["Result Date"] = ["2020-01-02", None, None, "2020-01-04", None, None]
    raw["Reported Date Time"] = [None, None, None, None, "2020-01-05", None]
    out = btris.normalize_lab_records(raw)
    assert out["lab_date"].iloc[:5].tolist() == list(pd.date_range("2020-01-01", periods=5))
    assert pd.isna(out["lab_date"].iloc[5])
    assert out["lab_date_source"].iloc[:5].tolist() == [
        "Collected Date Time", "Collected Date", "Specimen Date Time",
        "Result Date", "Reported Date Time",
    ]
    assert out["lab_date_is_fallback"].tolist() == [False, True, True, True, True, False]
    assert out["lab_date_primary_valid"].tolist() == [True, False, False, False, False, False]
    assert out["lab_date_candidates_disagree"].tolist() == [True, False, False, False, False, False]


def test_lab_dates_retain_undated_records_and_flag_chronology():
    raw = _raw([None, "2020-01-03"])
    raw["Result Date"] = [None, "2020-01-02"]
    out = btris.normalize_lab_records(raw)
    assert len(out) == 2
    assert pd.isna(out.loc[0, "lab_date"])
    assert bool(out.loc[1, "lab_result_before_collection"])
    assert out.loc[1, "lab_date"] == pd.Timestamp("2020-01-03")
    missing = btris.normalize_lab_records(_raw([None, "invalid"]))
    assert missing["lab_date"].isna().all()


def test_repeated_dates_keep_every_record_and_ambiguity_evidence():
    spine = _spine().iloc[[0]].copy()
    other = spine.assign(clinical_episode_id="e2")
    spine = pd.concat([spine, other], ignore_index=True)
    labs = btris.normalize_lab_records(_raw(["2020-01-02"] * 4 + [None]))
    labs["order_name"] = ["A", "B", "C", "D", "E"]
    labs["cluster_name"] = ["a", "b", "c", "d", "e"]
    result, audit = btris.attach_clinical_context(labs, spine)
    assert result["order_name"].tolist() == labs["order_name"].tolist()
    assert result["episode_match_method"].tolist() == ["ambiguous"] * 4 + ["no_episode_match"]
    assert audit["order_name"].tolist() == ["A", "B", "C", "D"]
    assert audit["cluster_name"].tolist() == ["a", "b", "c", "d"]
    assert audit["candidate_episode_id_1"].tolist() == ["e1"] * 4
    assert audit["candidate_episode_id_2"].tolist() == ["e2"] * 4


def test_optional_recovery_repeated_records_preserves_strict_occupancy():
    labs = btris.normalize_lab_records(_raw(["2020-01-01", "2020-02-01",
                                             "2020-02-01", "2020-02-01",
                                             "2020-02-01"]))
    labs["canonical_analyte"] = ["occupied", "occupied", "missing", "missing", pd.NA]
    labs["order_name_original"] = " C3/C4 "
    labs["cluster_name_original"] = "Complement C4 (Blood)"
    matched, _ = btris.attach_clinical_context(labs, _spine())
    result = btris.recover_optional_episode_labs(matched, _spine())
    assert result["episode_match_method"].tolist() == [
        "inside_episode_window", "no_episode_match", "extended_180d",
        "extended_180d", "extended_180d",
    ]
    assert result.loc[[2, 3, 4], "matched_clinical_episode_id"].tolist() == ["e1"] * 3
    assert result.loc[[2, 3, 4], "days_from_clinical_anchor"].tolist() == [31] * 3
    assert matched["episode_match_method"].tolist() == [
        "inside_episode_window", "no_episode_match", "no_episode_match",
        "no_episode_match", "no_episode_match",
    ]



@pytest.mark.parametrize(("source", "target", "cluster", "analyte"), [
    ("CRP,High Sensitivity, Comprehensive", "CRP, High Sensitivity, Comprehensive",
     "C-Reactive Protein, High Sensitivity (Blood)", "crp_high_sensitivity"),
    ("Vitamin D,  25-Hydroxy Total", "Vitamin D, 25 Hydroxy, Total",
     "Vitamin D 25-Hydroxy Total (Blood)", "vitamin_d_25oh_total"),
])
def test_reviewed_catalog_alternative_maps_to_existing_reference(source, target, cluster, analyte):
    output = btris.annotate_expected_pairs(
        btris.normalize_lab_records(_raw(["2020-01-01"], source, cluster)),
        _reference((target, cluster)),
    )
    assert output.loc[0, "order_name_original"] == source
    assert output.loc[0, "order_name_canonical"] == target
    assert output.loc[0, "canonical_analyte"] == analyte
    assert output.loc[0, "mapping_status"] == "explicit_alias"


def test_reviewed_cluster_alias_keeps_original_spelling():
    order = "Immunofixation Electrophoresis, Serum"
    source = "Protein Total [Ord: Electroph., Serum] (Blood)"
    target = "Protein Total [Ord:  Electroph., Serum] (Blood)"
    output = btris.annotate_expected_pairs(
        btris.normalize_lab_records(_raw(["2020-01-01"], order, source)),
        _reference((order, target)),
    )
    assert output.loc[0, "cluster_name_original"] == source
    assert output.loc[0, "cluster_name_canonical"] == target
    assert output.loc[0, "canonical_analyte"] == "protein_total_electrophoresis"
    assert output.loc[0, "mapping_status"] == "explicit_alias"


def test_lab_reader_isolates_population_and_preserves_text_ids(tmp_path):
    for root, value in ((tmp_path, "7.4"), (tmp_path / "comparators", "9.1")):
        for protocol in ("11D", "15D"):
            directory = root / protocol
            directory.mkdir(parents=True)
            _raw(["2020-01-01"], values=[value]).assign(MRN="00123").to_csv(
                directory / "lab.csv", index=False
            )
    labs, _, _ = btris._read_lab_files(tmp_path)
    assert labs["result_numeric"].tolist() == [7.4, 7.4]
    assert labs["source_protocol"].tolist() == ["11D", "15D"]
    assert labs["patient_id"].tolist() == ["123", "123"]
    comparators, _, _ = btris._read_lab_files(
        tmp_path / "comparators", published_root=tmp_path / "published"
    )
    assert comparators["result_numeric"].tolist() == [9.1, 9.1]
    assert comparators["source_file"].str.contains("published", regex=False).all()


@pytest.mark.parametrize("bad_id", ["999", pd.NA])
def test_cohort_validation_rejects_external_or_missing_ids(bad_id):
    labs = pd.DataFrame({"patient_id": pd.Series(["123", bad_id], dtype="string")})
    with pytest.raises(ValueError, match="Laboratory cohort mismatch"):
        btris._validate_cohort(labs, _spine())


def test_cohort_validation_accepts_patient_without_baseline():
    spine = _spine().assign(clinical_baseline_episode_id=pd.NA, clinical_baseline_date=pd.NaT)
    labs = btris.normalize_lab_records(_raw(["2020-01-01"]))
    btris._validate_cohort(labs, spine)


def test_row_count_validation_rejects_loss_and_multiplication():
    before = pd.DataFrame({"x": [1, 2]})
    for after in (before.iloc[:1], pd.concat([before, before])):
        with pytest.raises(ValueError, match="Laboratory row count changed"):
            btris._validate_row_count(before, after, "test")
    btris._validate_row_count(before, before.copy(), "test")


def test_recovered_pair_preserves_raw_and_existing_analyte():
    raw = _raw(["2020-01-01"], "Chem 20 Panel", "Creatinine (Blood)")
    raw["Unit of Measure"] = "mg/dL"
    ref = _reference(("Acute Care Panel", "Creatinine (Blood)"))
    result = btris.annotate_expected_pairs(btris.normalize_lab_records(raw), ref).iloc[0]
    assert result["order_name_original"] == "Chem 20 Panel"
    assert result["order_name_canonical"] == "Acute Care Panel"
    assert result["canonical_analyte"] == "creatinine"
    assert result["mapping_status"] == "explicit_alias"
    assert result["unit"] == "mg/dL"
    raw["Unit of Measure"] = "unreviewed"
    result = btris.annotate_expected_pairs(btris.normalize_lab_records(raw), ref).iloc[0]
    assert result["mapping_status"] == "unexpected_unmapped"


def test_phase2b_qualitative_mapping_preserves_provenance_without_numeric_unit():
    raw = _raw(["2020-01-01", "2020-01-02", "2020-01-03"],
               "ANTI-SSA", "Anti-SS-A Ab (Blood)", ["POSITIVE", "20", "NEGATIVE"])
    raw["Observation Name"] = ["ANTI-SSA", "ANTI-SSA", "other"]
    raw["Observation Value Original"] = ["Reactive", "20", "Negative"]
    raw["Unit of Measure"] = "TODD U"
    reference = _reference(("ENA Evaluation", "SS-A/Ro Ab, IgG (Blood)"))
    output = btris.annotate_expected_pairs(btris.normalize_lab_records(raw), reference)
    accepted = output.iloc[0]
    assert accepted["mapping_status"] == "explicit_alias"
    assert accepted["canonical_analyte"] == "anti_ro_ssa"
    assert accepted["cluster_name_original"] == "Anti-SS-A Ab (Blood)"
    assert accepted["result_raw_original"] == "Reactive"
    assert accepted["observation_name_original"] == "ANTI-SSA"
    assert accepted["unit_original"] == "TODD U"
    assert pd.isna(accepted["unit"])
    assert pd.isna(accepted["result_numeric_exact"])
    assert accepted["result_raw"] == "POSITIVE"
    assert output.iloc[1:]["mapping_status"].eq("unexpected_unmapped").all()


def test_phase2b_complement_preserves_numeric_and_source_unit():
    raw = _raw(["2020-01-01"], "COMPLEMENT C4", "Complement C4 (Blood)", ["18"])
    raw["Observation Name"] = "COMPLEMENT C4"
    raw["Unit of Measure"] = "MG/DL"
    result = btris.annotate_expected_pairs(
        btris.normalize_lab_records(raw), _reference(("C3/C4", "Complement C4 (Blood)"))
    ).iloc[0]
    assert result["canonical_analyte"] == "complement_c4"
    assert result["result_numeric_exact"] == 18
    assert result["unit"] == "mg/dL"
    assert result["unit_original"] == "MG/DL"
    assert pd.isna(result["reference_low"])


def test_phase2b_electrophoresis_preserves_distinct_component_and_units():
    raw = _raw(["2020-01-01"], "Electrophoresis, Protein, Serum",
               "Protein Total [Ord:  Electroph., Serum] (Blood)", ["7.5"])
    raw["Observation Name"] = "Protein, Total"
    raw["Unit of Measure"] = "g/dL"
    ref = _reference((
        "Immunofixation Electrophoresis, Serum",
        "Protein Total [Ord:  Electroph., Serum] (Blood)",
    ))
    result = btris.annotate_expected_pairs(btris.normalize_lab_records(raw), ref).iloc[0]
    assert result["canonical_analyte"] == "protein_total_electrophoresis"
    assert result["result_numeric_exact"] == 7.5
    assert result["unit"] == "g/dL"


@pytest.mark.parametrize(("observation", "cluster", "target", "analyte"), [
    ('Anti-Sjogren"s sy.A', "Anti-SS-A Ab (Blood)", "SS-A/Ro Ab, IgG (Blood)", "anti_ro_ssa"),
    ('Anti-Sjogren"s sy.B', "Anti-SS-B Ab (Blood)", "SS-B/La Ab, IgG (Blood)", "anti_la_ssb"),
    ("Anti-Smith(SM) AB", "Anti-Sm Ab (Blood)", "Sm Ab, IgG (Blood)", "anti_sm"),
])
def test_phase2b2_eu_category_retains_original_without_mixing_units(observation, cluster, target, analyte):
    raw = _raw(["2020-01-01", "2020-01-02"], "Anti-RNP,SM,SSA,SSB", cluster,
               ["POSITIVE", "INDETERMINATE"])
    raw["Observation Name"] = observation
    raw["Observation Value Original"] = [">25", ">19"]
    raw["Unit of Measure"] = "EU"
    raw["Normal Range"] = "0-19"
    out = btris.annotate_expected_pairs(btris.normalize_lab_records(raw), _reference(("ENA Evaluation", target)))
    assert out["canonical_analyte"].eq(analyte).all()
    assert out["phase2b_recovery_rule"].eq("HISTORICAL_ENA_EU").all()
    assert out["result_raw"].tolist() == ["POSITIVE", "INDETERMINATE"]
    assert out["result_raw_original"].tolist() == [">25", ">19"]
    assert out["unit_original"].eq("EU").all()
    assert out["unit"].isna().all()
    assert out["result_numeric_exact"].isna().all()
    assert out["result_numeric_bound"].isna().all()


def test_phase2b2_jo1_retains_censored_bound():
    raw = _raw(["2020-01-01"], "Anti-JO-1 Antibody", "Jo 1 Ab, IgG (Blood)", ["<1"])
    raw["Observation Name"] = "Jo 1 Ab, IgG"
    raw["Unit of Measure"] = "U"
    raw["Normal Range"] = "<1 NEGATIVE"
    out = btris.annotate_expected_pairs(
        btris.normalize_lab_records(raw), _reference(("ENA Evaluation", "Jo 1 Ab, IgG (Blood)"))
    ).iloc[0]
    assert out["canonical_analyte"] == "anti_jo1"
    assert out["result_operator"] == "<"
    assert out["result_numeric_bound"] == 1
    assert pd.isna(out["result_numeric_exact"])


def _identity_raw(n=1):
    return _raw(["2020-01-01 08:30:00"] * n).assign(**{
        "Order ID": "0071",
        "Observation Name": "C4",
        "Observation Value Original": "7.4",
        "Observation Comment": "synthetic",
        "Observation Note": "",
        "Unit of Measure": "mg/dL",
        "Normal Range": "10-40",
    })


def _reconcile(tmp_path, left, right):
    for protocol, frame in (("11D", left), ("15D", right)):
        directory = tmp_path / protocol
        directory.mkdir(parents=True)
        frame.to_csv(directory / "Lab.csv", index=False)
    labs, _, _ = btris._read_lab_files(tmp_path)
    return btris.deduplicate_protocol_records(labs)


def test_cross_protocol_reconciliation_preserves_multiplicity(tmp_path):
    out, qc = _reconcile(tmp_path, _identity_raw(3), _identity_raw(2))
    assert len(out) == 3
    assert out["source_record_count"].tolist() == [2, 2, 1]
    assert out["source_protocols"].tolist() == ["11D|15D", "11D|15D", "11D"]
    assert out.loc[:1, "duplicate_source_file"].str.contains("15D").all()
    assert out.loc[2:, "duplicate_source_file"].isna().all()
    assert qc.loc[0, "n_confirmed_pairs"] == 2
    assert qc.loc[0, "n_source_records_represented"] == 5


@pytest.mark.parametrize("field,value", [
    ("MRN", "00234"),
    ("Order ID", "0072"),
    ("Collected Date Time", "2020-01-01 08:31:00"),
    ("Observation Name", "Alternate C4"),
    ("Observation Value Original", "7.5"),
    ("Observation Value", "7.5"),
    ("Unit of Measure", "g/L"),
    ("Normal Range", "5-20"),
    ("Observation Comment", "different"),
    ("Observation Note", "different"),
    ("Result Status", "Cancelled"),
])
def test_cross_protocol_reconciliation_keeps_different_evidence(tmp_path, field, value):
    out, qc = _reconcile(tmp_path, _identity_raw(), _identity_raw().assign(**{field: value}))
    assert len(out) == 2
    assert qc.loc[0, "n_confirmed_pairs"] == 0


@pytest.mark.parametrize("field", ["Order ID", "Observation Name", "Observation Value Original", "Observation Note"])
def test_cross_protocol_reconciliation_requires_matching_schema(tmp_path, field):
    out, qc = _reconcile(tmp_path, _identity_raw(), _identity_raw().drop(columns=field))
    assert len(out) == 2
    assert qc.loc[0, "n_confirmed_pairs"] == 0


def test_cross_protocol_reconciliation_does_not_match_date_only(tmp_path):
    frame = _identity_raw().assign(**{"Collected Date Time": "2020-01-01"})
    out, qc = _reconcile(tmp_path, frame, frame)
    assert len(out) == 2
    assert qc.loc[0, "n_confirmed_pairs"] == 0


def test_cross_protocol_normalized_disagreement_preserves_both_rows(tmp_path):
    for protocol in ("11D", "15D"):
        directory = tmp_path / protocol
        directory.mkdir()
        _identity_raw().to_csv(directory / "Lab.csv", index=False)
    labs, _, _ = btris._read_lab_files(tmp_path)
    labs.loc[1, "result_numeric"] = 8.4
    out, qc = btris.deduplicate_protocol_records(labs)
    assert len(out) == 2
    assert qc.loc[0, "n_exact_raw_pairs"] == 1
    assert qc.loc[0, "n_pairs_normalized_disagreement"] == 1


def test_cross_protocol_reconciliation_provenance_survives_episode_link(tmp_path):
    out, _ = _reconcile(tmp_path, _identity_raw(), _identity_raw())
    annotated = btris.annotate_expected_pairs(out, _reference(("C3/C4", "Complement C4 (Blood)")))
    linked, _ = btris.attach_clinical_context(annotated, _spine())
    assert len(linked) == 1
    assert linked.loc[0, "source_protocols"] == "11D|15D"
    assert linked.loc[0, "source_record_count"] == 2
    assert linked.loc[0, "matched_clinical_episode_id"] == "e1"
