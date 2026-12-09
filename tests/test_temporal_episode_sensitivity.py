"""Regression tests for the bounded, source-preserving sensitivity experiment."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _internal.s08c_clinical_episode_map.assignment import assign_episodes, propagate_episode_assignments
from _internal.s08c_clinical_episode_map.manifest import build_manifest
from _internal.s08c_clinical_episode_map.preparation import (
    add_presence_flags, build_atomic_activity_units, prepare_visits,
)
from _internal.temporal_episode_sensitivity.metrics import (
    SOURCE_COMPONENTS, _analysis_timing, coverage, esspri_provenance,
)

NATURAL = "Natural History Protocol 478 Interval"
INITIAL = "Phase 1: Initial Full Evaluation"
SECOND = "Phase 1: Second Full Evaluation"


def row(key: int, day: int | None, interval: str, patient: str = "synthetic-1", **fields) -> dict:
    date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=day) if day is not None else pd.NaT
    return dict(row_id_raw=key, collection_date=date, interval_name=interval, patient_id=patient, **fields)


def assign(rows: list[dict], window: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw, provenance = prepare_visits(pd.DataFrame(rows))
    flags = add_presence_flags(raw)
    units = build_atomic_activity_units(flags, provenance)
    result = propagate_episode_assignments(flags, assign_episodes(units, max_episode_span_days=window))
    return result.set_index("row_id_raw"), build_manifest(result)


def test_windows_include_boundary_and_leave_canonical_grouping_intact() -> None:
    rows = [
        row(1, 0, NATURAL, essdai__essdai_total_score=6),
        row(2, 14, NATURAL, eye_examination__finding=1),
        row(3, 15, NATURAL, salivary_flow__volume=1),
        row(4, 900, NATURAL, essdai__essdai_total_score=2),
        row(5, 905, "15D Optional Evaluation 1", eye_examination__finding=1),
    ]
    current, _ = assign(rows, None)
    bounded, manifest = assign(rows, 14)
    assert current["clinical_episode_id"].nunique() == 1
    assert bounded.at[1, "clinical_episode_id"] == bounded.at[2, "clinical_episode_id"]
    assert bounded.at[1, "clinical_episode_id"] != bounded.at[3, "clinical_episode_id"]
    assert bounded.at[5, "clinical_episode_id"] == bounded.at[4, "clinical_episode_id"]
    assert bounded.at[5, "merge_stage"] == "bounded_15d_reintegration"
    assert manifest["episode_span_days"].max() == 14
    pd.testing.assert_series_equal(assign(rows, None)[0]["clinical_episode_id"], current["clinical_episode_id"])


def test_complete_link_does_not_bridge_successive_optional_groups() -> None:
    rows = [
        row(1, 0, "Optional Evaluation A", esspri_questionnaire__fatigue=2),
        row(2, 100, "Optional Evaluation B", eye_examination__finding=1),
        row(3, 200, "Optional Evaluation C", essdai__essdai_total_score=8),
        row(4, 300, "Optional Evaluation D", salivary_flow__volume=1),
    ]
    assigned, manifest = assign(rows, 180)
    assert assigned["clinical_episode_id"].nunique() >= 2
    assert manifest["episode_span_days"].le(180).all()
    reversed_assignment, _ = assign(rows[::-1], 180)
    pd.testing.assert_series_equal(assigned["clinical_episode_id"].sort_index(),
                                   reversed_assignment["clinical_episode_id"].sort_index())


def test_same_day_compatibility_partial_principals_and_undated_samples() -> None:
    rows = [
        row(1, 0, INITIAL, evaluation_id="E1", essdai__essdai_total_score=4),
        row(2, 0, NATURAL, evaluation_id="E1", eye_examination__finding=1),
        row(3, 0, SECOND, evaluation_id="E3", essdai__essdai_total_score=9),
        row(4, 0, INITIAL, patient="synthetic-2", essdai__essdai_total_score=5),
        row(5, None, INITIAL, essdai__essdai_total_score=8),
        row(6, 2, "CCGO Samples", cris_lab_form__labs_done=1),
    ]
    assigned, _ = assign(rows, 14)
    assert assigned.at[1, "clinical_episode_id"] == assigned.at[2, "clinical_episode_id"]
    assert assigned.loc[[1, 3, 4, 5, 6], "clinical_episode_id"].nunique() == 5
    assert assigned.loc[[1, 3, 4], "clinical_visit"].all()
    assert not assigned.loc[[5, 6], "clinical_visit"].any()
    assert pd.isna(assigned.at[5, "representative_date"])
    assert assigned.loc[[5, 6], "manual_review_required"].all()


def test_optional_tie_is_retained_for_review() -> None:
    rows = [
        row(1, 0, INITIAL, essdai__essdai_total_score=4),
        row(2, 10, SECOND, essdai__essdai_total_score=9),
        row(3, 5, "Optional Evaluation A", esspri_questionnaire__pain=4),
    ]
    assigned, _ = assign(rows, 14)
    assert assigned["clinical_episode_id"].nunique() == 3
    assert assigned.at[3, "manual_review_reason"] == "ambiguous principal candidates"
    assert not assigned.at[3, "clinical_visit"]


def test_esspri_form_provenance_and_lab_coobservation_are_independent() -> None:
    dates = pd.to_datetime(["2020-01-01", "2020-01-31", "2020-01-31"])
    source = pd.DataFrame({
        "row_id_raw": [1, 2, 3], "collection_date": dates,
        SOURCE_COMPONENTS[0]: [4, None, None],
        SOURCE_COMPONENTS[1]: [None, 5, None],
        SOURCE_COMPONENTS[2]: [None, None, 6],
    })
    selected = pd.Series(dict(zip(SOURCE_COMPONENTS, [4, 5, 6]), esspri_total_observed=5))
    status, component_dates, _ = esspri_provenance(source, selected)
    assert status == "mixed_rows"
    visit = pd.DataFrame({
        "esspri_dates": [component_dates], "essdai_date": [dates[0]],
        "essdai_total": [6], "esspri_total_observed": [5],
        "patient_id": ["p1"], "is_clinical_baseline": [True],
    })
    labs = pd.DataFrame({"episode_index": [0, 0], "measurement_date": pd.to_datetime(["2020-01-11", "2020-03-15"])})
    masks, aligned = _analysis_timing(visit, labs)
    assert not masks["ESSDAI + ESSPRI ≤14 d"].iat[0]
    assert masks["ESSDAI + ESSPRI ≤30 d"].iat[0]
    assert masks["ESSDAI + labs ≤14 d"].iat[0]
    assert aligned["essdai_span"].tolist() == [10, 74]
    records = coverage(visit, pd.Index(["p1", "no-baseline"]), {"selected": masks["ESSDAI + labs ≤14 d"]}, "measure")
    baseline = next(row for row in records if row["scope"] == "baseline")
    assert (baseline["n"], baseline["N"], baseline["pct"]) == (1, 2, 50)


def test_obj1_diagnostic_excludes_exception_message() -> None:
    import runpy

    bridge = Path(__file__).resolve().parents[1] / "src" / "_internal" / "temporal_episode_sensitivity" / "obj1.py"
    safe_diagnostic = runpy.run_path(str(bridge))["safe_diagnostic"]
    try:
        raise ValueError("synthetic-private-value")
    except ValueError as error:
        diagnostic = safe_diagnostic(error)
    assert "ValueError" in diagnostic
    assert "test_obj1_diagnostic_excludes_exception_message" in diagnostic
    assert "synthetic-private-value" not in diagnostic
    assert str(bridge.parent) not in diagnostic
