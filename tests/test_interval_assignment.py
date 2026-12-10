"""Synthetic regressions for the production interval policy."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _internal.s08c_clinical_episode_map.interval_assignment import assign_by_interval
from _internal.s08c_clinical_episode_map.preparation import prepare_visits, add_presence_flags, build_atomic_activity_units
from _internal.s08c_clinical_episode_map.qc import validate_final_assignments
from _internal.s08c_clinical_episode_map.manifest import build_manifest
from _internal.manual_episode_adjudications import apply_episode_adjudications
from _internal.visit_review import private_json, sha256


def fixture():
    rows = pd.DataFrame({
        "patient_id": ["A","A","A","A","A","A","B","A","A"],
        "row_id_raw": ["r1","r2","r3","r4","r5","r6","r7","r8","r9"],
        "interval_name": ["Initial"," initial ","Natural History Protocol 478 Interval",
                          "15D Optional Evaluation 1","Optional Evaluation 2",
                          "Optional Evaluation 2","Initial",None,None],
        "collection_date": pd.to_datetime(["2015-01-01","2018-01-01","2018-01-02",
                                           "2018-01-02","2018-01-03","2020-01-03",
                                           "2015-01-01","2019-01-01","2019-01-01"]),
        "source_file": "synthetic.xlsx", "source_protocol": "11D",
        "ids__patient_record_number": ["A","A","A","A","A","A","B","A","A"],
        "essdai__score": [1,2,3,None,2,None,1,None,None],
        "esspri__score": [None,None,None,None,None,2,None,None,None],
        "physical_examination__value": [None,None,None,None,None,1,None,None,None],
    })
    source, provenance = prepare_visits(rows)
    return source, build_atomic_activity_units(add_presence_flags(source), provenance)


def test_interval_grouping_ignores_temporal_distance_and_preserves_rows():
    source, units = fixture()
    assigned = assign_by_interval(units)
    assert validate_final_assignments(source, assigned) == (0,0)
    by = assigned.set_index("row_id_raw")
    assert by.loc["r1","clinical_episode_id"] == by.loc["r2","clinical_episode_id"]
    assert by.loc["r1","representative_date"] == pd.Timestamp("2015-01-01")
    assert by.loc["r3","clinical_episode_id"] == by.loc["r4","clinical_episode_id"]
    assert by.loc["r4","optional_adjudication"] == "attached_to_natural_15d"
    assert by.loc["r5","clinical_episode_id"] == by.loc["r6","clinical_episode_id"]
    assert bool(by.loc["r5","clinical_visit"])
    assert bool(by.loc["r4","clinical_visit"])
    assert by.loc["r1","clinical_episode_id"] != by.loc["r7","clinical_episode_id"]
    assert by.loc["r8","clinical_episode_id"] != by.loc["r9","clinical_episode_id"]
    manifest = build_manifest(assigned)
    assert manifest.long_interval_span_warning.any()
    shuffled = assign_by_interval(units.sample(frac=1, random_state=10))
    assert by.clinical_episode_id.sort_index().equals(shuffled.set_index("row_id_raw").clinical_episode_id.sort_index())


def test_manual_exclusion_merge_and_independent_groups_take_priority(tmp_path):
    source, units = fixture()
    workbook = tmp_path / "synthetic.xlsx"
    workbook.write_bytes(b"synthetic")
    corrections = tmp_path / "manual_corrections.local.json"
    private_json(corrections, {"corrections": []})
    plan = tmp_path / "manual_episode_adjudications.local.json"
    lookup = units.set_index("row_id_raw")
    def record(key):
        row = lookup.loc[key]
        return dict(raw_id=key, patient_id=row.patient_id, original_patient=row.ids__patient_record_number,
                    source_protocol=row.source_protocol, source_file=row.source_file,
                    expected_date=row.collection_date.strftime("%Y-%m-%d"))
    def group(action, keys, anchor, clinical):
        return dict(action=action, rows=[record(k) for k in keys], anchor_raw_id=anchor,
                    clinical=clinical, reason="synthetic reviewed decision")
    def apply(groups, rows=units):
        private_json(plan, dict(schema=1, workbooks={workbook.name:sha256(workbook)},
                                corrections_sha256=sha256(corrections), groups=groups))
        return apply_episode_adjudications(rows, assign_by_interval, plan, tmp_path)
    result = apply([group("merge", ["r2","r4"], "r2", True),
                    group("exclude_from_clinical", ["r3"], "r3", False),
                    group("keep_separate", ["r5"], "r5", True)])
    assert validate_final_assignments(source, result) == (0,0)
    by = result.set_index("row_id_raw")
    assert by.loc["r2","clinical_episode_id"] == by.loc["r4","clinical_episode_id"]
    assert by.loc["r2","representative_date"] == pd.Timestamp("2018-01-01")
    assert by.loc["r1","clinical_episode_id"] != by.loc["r2","clinical_episode_id"]
    assert not bool(by.loc["r3","clinical_visit"])
    assert by.loc["r5","clinical_episode_id"] != by.loc["r6","clinical_episode_id"]
    assert result.attrs["performance_metrics"]["manual_residual_interval_warnings"] == 2
    # All rows manually adjudicated is also valid.
    only = units.loc[units.row_id_raw.isin(["r1","r2"])]
    all_manual = apply([group("merge", ["r1","r2"], "r2", True)], only)
    assert len(all_manual) == 2 and all_manual.clinical_episode_id.nunique() == 1


def test_15d_labels_share_natural_history_without_date_limit():
    _, units = fixture()
    part = units.loc[units.row_id_raw.isin(["r3","r4"])].copy()
    extra = part.loc[part.row_id_raw.eq("r4")].copy()
    extra["row_id_raw"] = "r10"
    extra["interval_name"] = "15D Optional Evaluation 2"
    extra["interval_normalized"] = "15d optional evaluation 2"
    extra["collection_date"] = pd.Timestamp("2010-01-01")
    assigned = assign_by_interval(pd.concat([part,extra],ignore_index=True))
    assert assigned.clinical_episode_id.nunique() == 1
    assert assigned.representative_date.eq(pd.Timestamp("2018-01-02")).all()
    assert assigned.clinical_visit.all()
    assert assigned.optional_adjudication.eq("attached_to_natural_15d").sum() == 2
    only = assign_by_interval(extra)
    assert only.representative_interval.eq("Natural History Protocol 478 Interval").all()
    assert only.clinical_visit.all()
