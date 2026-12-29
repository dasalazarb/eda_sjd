"""Synthetic tests for exact-pair BTRIS laboratory harmonization."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).parents[1] / "src"
sys.path.insert(0, str(SRC))
SPEC = importlib.util.spec_from_file_location(
    "harmonization_20c", SRC / "20c_btris_lab_rule_harmonization.py"
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def row(family: str, **updates: object) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one synthetic step-20 row and its exact-pair rule."""
    record = {
        "Order Name": "Order A",
        "Cluster Name": "Cluster A",
        "Observation Value": pd.NA,
        "order_name_original": "Order A",
        "cluster_name_original": "Cluster A",
        "result_valid_for_analysis": True,
        "result_raw": pd.NA,
        "result_text": pd.NA,
        "result_numeric": pd.NA,
        "result_numeric_exact": pd.NA,
        "result_operator": pd.NA,
        "result_numeric_bound": pd.NA,
        "reference_low": pd.NA,
        "reference_high": pd.NA,
        "reference_operator": pd.NA,
        "reference_bound": pd.NA,
        "reported_interpretation": pd.NA,
    }
    record.update(updates)
    if pd.isna(record["Observation Value"]):
        record["Observation Value"] = record["result_raw"]
    rules = pd.DataFrame(
        {
            "Order Name": ["Order A"],
            "Cluster Name": ["Cluster A"],
            "rule_family": [family],
        }
    )
    return pd.DataFrame([record]), rules


@pytest.mark.parametrize(
    ("value", "expected"), [(8, "LOW"), (20, "NORMAL"), (45, "HIGH")]
)
def test_continuous_range_exact(value: float, expected: str) -> None:
    """Exact values use the contemporaneous bilateral reference."""
    labs, rules = row(
        "CONTINUOUS_RANGE",
        **{"Observation Value": str(value)},
        result_numeric_exact=value,
        reference_low=10,
        reference_high=40,
    )
    result = MODULE.harmonize_labs(labs, rules).iloc[0]
    assert result["result_category"] == expected
    assert result["Observation Value"] == result["Observation Value Original"]
    assert result["harmonization_status"] == "HARMONIZED"


def test_threshold_binary_censored_positive() -> None:
    """A censored result decisively above a negative threshold is positive."""
    labs, rules = row(
        "THRESHOLD_BINARY",
        result_raw=">8.0",
        result_operator=">",
        result_numeric_bound=8.0,
        reference_operator="<",
        reference_bound=1.0,
    )
    result = MODULE.harmonize_labs(labs, rules).iloc[0]
    assert result["result_category"] == "POSITIVE"
    assert result["Observation Value"] == "POSITIVE"
    assert result["Observation Value Original"] == ">8.0"
    assert result["harmonization_source"] == "reference_range_censored"


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("present", "POSITIVE"),
        ("non reactive", "NEGATIVE"),
        ("borderline", "INDETERMINATE"),
    ],
)
def test_categorical_binary(token: str, expected: str) -> None:
    """Allowed qualitative tokens map without coercing ambiguity to positive."""
    labs, rules = row("CATEGORICAL_BINARY", result_text=token)
    assert MODULE.harmonize_labs(labs, rules).iloc[0]["result_category"] == expected


def test_multiclass_normalizes_only_case_and_spaces() -> None:
    """Multiclass values retain their meaning in a controlled representation."""
    labs, rules = row("CATEGORICAL_MULTICLASS", result_raw="  Few   ")
    result = MODULE.harmonize_labs(labs, rules).iloc[0]
    assert result["result_category"] == "Few"
    assert result["Observation Value"] == "Few"
    assert result["result_raw"] == "  Few   "


@pytest.mark.parametrize(
    ("family", "status"), [("SPECIAL", "SKIPPED_SPECIAL"), ("EXCLUDE", "EXCLUDED")]
)
def test_non_feature_families_are_retained(family: str, status: str) -> None:
    """SPECIAL and EXCLUDE rows remain present with no derived category."""
    labs, rules = row(family, result_raw="evidence")
    result = MODULE.harmonize_labs(labs, rules).iloc[0]
    assert result["harmonization_status"] == status
    assert pd.isna(result["result_category"])


def test_continuous_only_preserves_numeric_without_category() -> None:
    """Continuous-only records preserve numeric evidence and invent no class."""
    labs, rules = row("CONTINUOUS_ONLY", result_numeric=85)
    result = MODULE.harmonize_labs(labs, rules).iloc[0]
    assert result["result_numeric"] == 85
    assert pd.isna(result["result_category"])
    assert result["harmonization_status"] == "PRESERVED_CONTINUOUS"


def test_unmatched_exact_pair_is_no_rule_and_appears_in_qc() -> None:
    """Absent exact pairs are nonfatal and reported for rule-map maintenance."""
    labs, rules = row("CONTINUOUS_ONLY")
    rules.loc[0, "Cluster Name"] = "Different cluster"
    harmonized = MODULE.harmonize_labs(labs, rules)
    assert harmonized.iloc[0]["harmonization_status"] == "NO_RULE"
    unmatched = MODULE.build_qc(harmonized)["20c_unmatched_rule_pairs.csv"]
    assert unmatched.iloc[0].to_dict() == {
        "Order Name": "Order A",
        "Cluster Name": "Cluster A",
        "n_records": 1,
    }


def test_invalid_result_precedes_interpretation() -> None:
    """Invalid step-20 evidence never produces a clinical category."""
    labs, rules = row(
        "CATEGORICAL_BINARY", result_text="positive", result_valid_for_analysis=False
    )
    result = MODULE.harmonize_labs(labs, rules).iloc[0]
    assert result["harmonization_status"] == "INVALID_RESULT"
    assert pd.isna(result["result_category"])


def test_loader_rejects_duplicate_exact_pairs(tmp_path: Path) -> None:
    """Duplicate rule keys fail before a many-to-one merge can occur."""
    pytest.importorskip("openpyxl")
    path = tmp_path / "rules.xlsx"
    duplicate = pd.DataFrame(
        {
            "Order Name": ["A", "A"],
            "Cluster Name": ["B", "B"],
            "Suggested Rule Family": ["EXCLUDE", "SPECIAL"],
        }
    )
    duplicate.to_excel(path, sheet_name="Lab rule map", index=False)
    with pytest.raises(ValueError, match="duplicate join keys"):
        MODULE.load_rule_map(path)


def test_run_updates_each_protocol_file_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protocol files keep their paths and downstream-facing column names."""
    labs, rules = row("CATEGORICAL_BINARY", result_raw="reactive")
    for protocol in MODULE.PROTOCOLS:
        directory = tmp_path / protocol
        directory.mkdir()
        labs.to_csv(directory / "Lab Results.csv", index=False)
    monkeypatch.setattr(MODULE, "load_rule_map", lambda path: rules)

    MODULE.run(
        tmp_path,
        tmp_path / "rules.xlsx",
        tmp_path / "qc",
    )

    for protocol in MODULE.PROTOCOLS:
        result = pd.read_csv(tmp_path / protocol / "Lab Results.csv")
        assert result.loc[0, "Observation Value Original"] == "reactive"
        assert result.loc[0, "Observation Value"] == "POSITIVE"


def test_run_requires_filtered_protocol_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing step-19 output explains the required pipeline order."""
    monkeypatch.setattr(
        MODULE,
        "load_rule_map",
        lambda path: pytest.fail("rules loaded before input validation"),
    )

    with pytest.raises(
        FileNotFoundError,
        match=r"Run 19_filter_btris_patients\.py before 20c_btris_lab_rule_harmonization\.py",
    ):
        MODULE.run(tmp_path, tmp_path / "rules.xlsx", tmp_path / "qc")


def test_rerun_preserves_the_raw_observation_value() -> None:
    """A second execution derives output from the first execution's raw trace."""
    labs, rules = row("CATEGORICAL_BINARY", result_raw="reactive")
    first = MODULE.harmonize_labs(labs, rules)
    second = MODULE.harmonize_labs(first, rules)
    assert second.loc[0, "Observation Value Original"] == "reactive"
    assert second.loc[0, "Observation Value"] == "POSITIVE"


def test_run_preserves_both_protocols_if_second_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labs, rules = row("CATEGORICAL_BINARY", result_raw="reactive")
    paths = [tmp_path / protocol / "Lab Results.csv" for protocol in MODULE.PROTOCOLS]
    for path in paths:
        path.parent.mkdir()
        labs.to_csv(path, index=False)
    originals = {path: path.read_bytes() for path in paths}
    monkeypatch.setattr(MODULE, "load_rule_map", lambda path: rules)
    to_csv = pd.DataFrame.to_csv

    def fail_second(frame, path, *args, **kwargs):
        if path.parent == paths[1].parent:
            raise OSError("simulated write failure in second protocol")
        return to_csv(frame, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_second)
    with pytest.raises(OSError, match="simulated write failure in second protocol"):
        MODULE.run(tmp_path, tmp_path / "rules.xlsx", tmp_path / "qc")

    assert {path: path.read_bytes() for path in paths} == originals
    assert sorted(tmp_path.rglob("*.csv")) == paths
    assert not list(tmp_path.rglob(".*.tmp*"))


def test_run_rejects_raw_inputs_through_a_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    labs, rules = row("CATEGORICAL_BINARY")
    raw = tmp_path / "data_raw"
    raw.mkdir()
    source = raw / "Lab Results.csv"
    labs.to_csv(source, index=False)
    original = source.read_bytes()
    intermediate = tmp_path / "data_intermediate"
    for protocol in MODULE.PROTOCOLS:
        directory = intermediate / protocol
        directory.mkdir(parents=True)
        (directory / source.name).symlink_to(source)
    monkeypatch.setattr(MODULE, "RAW_DIR", raw)
    monkeypatch.setattr(MODULE, "load_rule_map", lambda path: rules)
    with pytest.raises(ValueError, match="requires a filtered lab file from step 19"):
        MODULE.run(intermediate, tmp_path / "rules.xlsx", tmp_path / "qc")
    assert source.read_bytes() == original
    assert all(path.is_symlink() for path in intermediate.glob("*/Lab*.csv"))



def test_reviewed_order_alias_fallback_does_not_override_exact_rule():
    labs = pd.DataFrame({
        "Order Name": ["AMYLASE", "Anti-CCP Ab", "Anti-CCP AB", "AMYLASE TEST"],
        "Cluster Name": ["Amylase (Blood)", "Anti-CCP Ab (Blood)",
                         "Anti-CCP Ab (Blood)", "Amylase (Blood)"],
        "Observation Value": ["15", "15", "15", "15"],
    })
    rules = pd.DataFrame({
        "Order Name": ["Amylase", "Anti-CCP Ab", "Anti-CCP AB"],
        "Cluster Name": ["Amylase (Blood)", "Anti-CCP Ab (Blood)", "Anti-CCP Ab (Blood)"],
        "rule_family": ["CONTINUOUS_RANGE", "CONTINUOUS_RANGE", "THRESHOLD_BINARY"],
    })
    result = MODULE.harmonize_labs(labs, rules)
    assert result["rule_family"].iloc[:3].tolist() == [
        "CONTINUOUS_RANGE", "CONTINUOUS_RANGE", "THRESHOLD_BINARY",
    ]
    assert result["harmonization_status"].iloc[3] == "NO_RULE"
    assert result["Order Name"].tolist() == labs["Order Name"].tolist()
    assert result["Observation Value Original"].tolist() == labs["Observation Value"].tolist()
    assert len(result) == len(labs)


def test_reviewed_cluster_spelling_preserves_raw_name_and_rejects_collision():
    original = "Protein Total [Ord:  Electroph., Serum] (Blood)"
    alternate = "Protein Total [Ord: Electroph., Serum] (Blood)"
    labs, rules = row("CONTINUOUS_ONLY", **{"Cluster Name": original, "Observation Value": "7"})
    rules["Cluster Name"] = alternate
    result = MODULE.harmonize_labs(labs, rules)
    assert result.loc[0, "rule_family"] == "CONTINUOUS_ONLY"
    assert result.loc[0, "Cluster Name"] == original
    duplicate = rules.assign(**{"Cluster Name": original})
    with pytest.raises(ValueError, match="duplicate join keys"):
        MODULE.harmonize_labs(labs, pd.concat([rules, duplicate]))


def test_recovery_uses_continuous_rule_and_source_range_only():
    labs, rules = row(
        "CONTINUOUS_RANGE",
        **{"Order Name": "Chem 20 Panel", "Cluster Name": "Creatinine (Blood)",
           "Observation Value": "1.4", "Unit of Measure": "mg/dL"},
        result_numeric_exact=1.4, reference_low=0.5, reference_high=1.1,
    )
    rules["Order Name"] = "Acute Care Panel"
    rules["Cluster Name"] = "Creatinine (Blood)"
    output = MODULE.harmonize_labs(labs, rules).iloc[0]
    assert output["Order Name"] == "Chem 20 Panel"
    assert output["Observation Value"] == "1.4"
    assert output["result_category"] == "HIGH"
    assert MODULE.harmonize_labs(
        labs.assign(**{"Unit of Measure": "unreviewed"}), rules
    ).iloc[0]["harmonization_status"] == "NO_RULE"
    assert MODULE.harmonize_labs(
        labs, rules.assign(rule_family="THRESHOLD_BINARY")
    ).iloc[0]["harmonization_status"] == "NO_RULE"


def test_phase2b_qualitative_ignores_numeric_cutoff_and_is_idempotent():
    labs, rules = row(
        "THRESHOLD_BINARY",
        **{"Order Name": "ANTI-SSA", "Observation Name": "ANTI-SSA",
           "Cluster Name": "Anti-SS-A Ab (Blood)", "Unit of Measure": "TODD U",
           "Observation Value": "Reactive", "Interpretation": "Negative"},
    )
    rules["Order Name"] = "ENA Evaluation"
    rules["Cluster Name"] = "SS-A/Ro Ab, IgG (Blood)"
    result = MODULE.harmonize_labs(labs, rules)
    assert result.loc[0, "result_category"] == "POSITIVE"
    assert result.loc[0, "rule_family"] == "CATEGORICAL_BINARY"
    assert result.loc[0, "Observation Value Original"] == "Reactive"
    assert result.loc[0, "Observation Value"] == "POSITIVE"
    pd.testing.assert_frame_equal(result, MODULE.harmonize_labs(result, rules))
    numeric = labs.assign(**{"Observation Value": "20"})
    assert MODULE.harmonize_labs(numeric, rules).loc[0, "harmonization_status"] == "NO_RULE"


def test_phase2b_complement_without_reference_keeps_quantitative_value():
    labs, rules = row(
        "CONTINUOUS_RANGE",
        **{"Order Name": "COMPLEMENT C4", "Observation Name": "COMPLEMENT C4",
           "Cluster Name": "Complement C4 (Blood)", "Unit of Measure": "MG/DL",
           "Observation Value": "18", "Normal Range": ""},
    )
    rules["Order Name"] = "C3/C4"
    rules["Cluster Name"] = "Complement C4 (Blood)"
    result = MODULE.harmonize_labs(labs, rules).iloc[0]
    assert result["Observation Value"] == "18"
    assert result["harmonization_status"] == "UNINTERPRETABLE"
    assert pd.isna(result["result_category"])


@pytest.mark.parametrize(("value", "expected"), [
    ("19", "NEGATIVE"), ("19.9", "NEGATIVE"), ("20", "INDETERMINATE"),
    ("25", "INDETERMINATE"), ("25.01", "POSITIVE"),
    (">25", "POSITIVE"), (">=25", "INDETERMINATE"), (">19", "INDETERMINATE"),
    ("<20", "NEGATIVE"), ("<=20", "INDETERMINATE"), ("<25", "INDETERMINATE"),
])
def test_phase2b2_eu_threshold_and_censored_intervals(value, expected):
    labs, rules = row("THRESHOLD_BINARY", **{
        "Order Name": "Anti-RNP,SM,SSA,SSB", "Observation Name": 'Anti-Sjogren"s sy.A',
        "Cluster Name": "Anti-SS-A Ab (Blood)", "Unit of Measure": "EU",
        "Normal Range": "0 - 19", "Observation Value": value,
    })
    rules["Order Name"] = "ENA Evaluation"
    rules["Cluster Name"] = "SS-A/Ro Ab, IgG (Blood)"
    result = MODULE.harmonize_labs(labs, rules)
    assert result.loc[0, "result_category"] == expected
    assert result.loc[0, "harmonization_source"] == "literature_inferred_historical_eu"
    assert result.loc[0, "Observation Value Original"] == value
    pd.testing.assert_frame_equal(result, MODULE.harmonize_labs(result, rules))
    for override in ({"Unit of Measure": "U"}, {"Normal Range": "0-20"},
                     {"Observation Name": "Anti-SmRNP Aby"}, {"Normal Range": ""},
                     {"Observation Value": "inf"}, {"Observation Value": "-1"}):
        assert MODULE.harmonize_labs(labs.assign(**override), rules).loc[0, "harmonization_status"] == "NO_RULE"


@pytest.mark.parametrize(("order", "observation", "cluster", "unit", "reference", "value", "target", "expected"), [
    ("Anti-nuclear abs Screen", "Anti-nuclear abs Screen", "Antinuclear Antibody (ANA) (Blood)",
     "EU", "0-0.9", "1.1", "Anti-Nuclear Antibody", None),
    ("Anti-JO-1 Antibody", "Jo 1 Ab, IgG", "Jo 1 Ab, IgG (Blood)", "U", "<1 NEGATIVE",
     "<1", "ENA Evaluation", "NEGATIVE"),
])
def test_phase2b2_numeric_alias_preserves_source(order, observation, cluster, unit, reference, value, target, expected):
    labs, rules = row("THRESHOLD_BINARY", **{
        "Order Name": order, "Observation Name": observation, "Cluster Name": cluster,
        "Unit of Measure": unit, "Normal Range": reference, "Observation Value": value,
    })
    rules["Order Name"] = target
    rules["Cluster Name"] = cluster
    result = MODULE.harmonize_labs(labs, rules).iloc[0]
    assert result["Observation Value"] == value
    assert result["Observation Value Original"] == value
    assert pd.isna(result["result_category"]) if expected is None else result["result_category"] == expected
