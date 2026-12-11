"""Exercise isolated comparator publication using frozen synthetic inputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from _internal.comparators import cohort_registry, continuation, ehr_labs, pipeline
from _internal.visit_review import fingerprint
from test_comparator_cohort_registry import fixture_paths, run_entrypoint


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    # These tests focus on the EDA publishers and the handoff to OBJ1.
    monkeypatch.setattr(continuation, "run_phase",
                        lambda *args: {"status": "EXECUTED", "counts": {}})
    monkeypatch.setattr(continuation, "coverage_payload", lambda *args: [])
    eda, obj1, criteria = fixture_paths(tmp_path)
    paths = [
        eda / "data_analytic/clinical_episode_spine_all.parquet",
        eda / "data_analytic/clinical_episode_spine_sjd.parquet",
    ]
    for path in paths:
        frame = pd.read_parquet(path)
        frame["episode_end_date"] = frame["episode_start_date"]
        identifiers = {"PRIVATE-hv": "00-142", "PRIVATE-sjd": "00111", "PRIVATE-rssa": "00143"}
        frame["ids__patient_record_number"] = frame["patient_id"].map(identifiers)
        frame.to_parquet(path, index=False)
    phase_one = run_entrypoint(eda, obj1, criteria)
    assert phase_one.returncode == 0, phase_one.stderr

    raw = eda / "data_raw"
    raw.mkdir()
    catalog = "C3/C4"
    cluster = "Complement C4 (Blood)"
    reference = [("C3/C4", cluster), *((f"Order {n}", f"Cluster {n}") for n in range(255))]
    (eda / "data_intermediate/BTRIS").mkdir(exist_ok=True)
    pd.DataFrame(reference, columns=["order_name", "cluster_name"]).to_csv(
        eda / "data_intermediate/BTRIS/20_lab_order_cluster_reference.csv", index=False
    )
    pd.DataFrame({"Order Name": [catalog]}).to_csv(raw / "unique_OrderSets.csv", index=False)
    pd.DataFrame({
        "Order Name": [catalog], "Cluster Name": [cluster], "Suggested Rule Family": ["CONTINUOUS_RANGE"],
    }).to_excel(eda / "btris_lab_rule_families.xlsx", sheet_name="Lab rule map", index=False)
    for proto, mrns, dates in (
        ("11D", ["00142", "00111"], ["2020-01-01", "2020-01-01"]),
        ("15D", ["00142", "00143"], ["2030-01-01", "2020-01-01"]),
    ):
        target = raw / "BTRIS" / proto
        target.mkdir(parents=True)
        pd.DataFrame({
            "MRN": mrns, "Order Name": catalog, "Cluster Name": cluster,
            "Collected Date Time": dates, "Observation Value": "7.4", "Normal Range": "10-30",
            "Units": "mg/dL", "Result Status": "Final",
        }).to_csv(target / "Lab.csv", index=False)
        pd.DataFrame({"MRN": mrns, "Drug Ingredient": "Synthetic"}).to_csv(
            target / "Medication.csv", index=False
        )
    return eda, obj1


def _status(obj1: Path) -> dict:
    return json.loads((obj1 / "outputs/qc/build_comparators/validation.json").read_text())


def _run(eda: Path, obj1: Path) -> int:
    old = os.umask(0o077)
    try:
        return pipeline.run(eda, obj1)
    finally:
        os.umask(old)


def test_execute_reuse_invalidate_and_rollback(snapshot):
    eda, obj1 = snapshot
    fingerprint_paths = {
        "sjd": eda / "data_analytic/clinical_episode_spine_sjd.parquet",
        "reference": eda / "data_intermediate/BTRIS/20_lab_order_cluster_reference.csv",
        "raw_lab": eda / "data_raw/BTRIS/11D/Lab.csv",
        "obj1_spine": obj1 / "data/intermediate/00_episode_spine_all.parquet",
    }
    frozen = fingerprint(fingerprint_paths)
    registry_path = cohort_registry.destinations(eda)["validation"]
    registry = registry_path.read_bytes()
    assert _run(eda, obj1) == 0
    assert fingerprint(fingerprint_paths) == frozen
    assert registry_path.read_bytes() == registry
    status = _status(obj1)
    assert status["status"] == "WARNING"
    assert status["phases"]["cohort_registry"]["status"] == "REUSED"
    assert status["phases"]["ehr_labs"]["status"] == "EXECUTED"
    assert status["phases"]["integration"]["status"] == "EXECUTED"
    assert status["ehr_quality"]["mapping"]["records_without_episode_id"] == 1
    counts = status["phases"]["ehr_labs"]["counts"]
    assert (counts["admitted_patients"], counts["with_ehr_records"], counts["lab_records"]) == (7, 2, 3)
    assert counts["lab_records_without_episode"] == 1
    lab_root = eda / "data_analytic/BTRIS/comparators"
    lab = pd.read_parquet(lab_root / ehr_labs.LAB_OUTPUTS[0])
    assert set(lab["patient_id"]) == {"PRIVATE-rssa", "PRIVATE-hv"}
    assert not lab["source_file"].str.contains(".comparator-ehr-", regex=False).any()
    assert len(pd.read_parquet(lab_root / ehr_labs.LAB_OUTPUTS[2])) == 7
    report = (obj1 / "outputs/reports/build_comparators/comparator_inventory.html").read_text()
    assert "EHR and laboratory availability" in report
    assert not any(value in report for value in ("PRIVATE-", "00142", "<script src="))

    assert _run(eda, obj1) == 0
    assert _status(obj1)["phases"]["ehr_labs"]["status"] == "REUSED"

    source = eda / "data_raw/BTRIS/15D/Medication.csv"
    source.unlink()  # The next successful batch must retire its previous filtered counterpart.
    assert _run(eda, obj1) == 0
    assert _status(obj1)["phases"]["ehr_labs"]["status"] == "EXECUTED"
    assert not (eda / "data_intermediate/BTRIS/comparators/15D/Medication.csv").exists()

    product = lab_root / ehr_labs.LAB_OUTPUTS[0]
    previous = product.read_bytes()
    (eda / "data_intermediate/BTRIS/20_lab_order_cluster_reference.csv").write_text(
        "order_name,cluster_name\nx,y\n"
    )
    assert _run(eda, obj1) == 2
    assert _status(obj1)["phases"]["ehr_labs"]["status"] == "FAILED"
    assert product.read_bytes() == previous


def test_zero_ehr_retains_admitted_patients(snapshot):
    eda, obj1 = snapshot
    for path in (eda / "data_raw/BTRIS").glob("*/*.csv"):
        frame = pd.read_csv(path).assign(MRN="99999999")
        frame.to_csv(path, index=False)
    assert _run(eda, obj1) == 0
    counts = _status(obj1)["phases"]["ehr_labs"]["counts"]
    assert counts["with_ehr_records"] == counts["lab_records"] == 0
    assert counts["admitted_patients"] == 7
    wide = pd.read_parquet(eda / "data_analytic/BTRIS/comparators" / ehr_labs.LAB_OUTPUTS[2])
    assert len(wide) == 7
    assert not wide["has_any_btris_lab"].any()


def test_missing_extracts_blocks_and_registry_hash_invalidation(snapshot):
    eda, obj1 = snapshot
    path = cohort_registry.destinations(eda)["inventory"]
    with path.open("a") as handle:
        handle.write("\n")
    (eda / "data_raw/BTRIS/11D/Lab.csv").unlink()
    assert _run(eda, obj1) == 2
    phases = _status(obj1)["phases"]
    assert phases["cohort_registry"]["status"] == "EXECUTED"
    assert phases["ehr_labs"]["status"] == "BLOCKED"
    assert not (eda / "data_analytic/BTRIS/comparators").exists()


def test_symlink_destination_cannot_touch_sjd(snapshot):
    eda, obj1 = snapshot
    protected = eda / "data_analytic/BTRIS"
    protected.mkdir()
    sentinel = protected / ehr_labs.LAB_OUTPUTS[0]
    sentinel.write_text("Protected SjD output")
    (protected / "comparators").symlink_to(protected, target_is_directory=True)
    assert _run(eda, obj1) == 2
    assert _status(obj1)["phases"]["ehr_labs"]["status"] == "FAILED"
    assert sentinel.read_text() == "Protected SjD output"


def test_blocked_obj1_keeps_eda_and_prior_integration(snapshot, monkeypatch):
    eda, obj1 = snapshot
    assert _run(eda, obj1) == 0
    lab = eda / "data_analytic/BTRIS/comparators" / ehr_labs.LAB_OUTPUTS[0]
    previous = obj1 / continuation.PHASES["integration"] / continuation.MASTER
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"prior publication")
    hashes = fingerprint({"laboratories": lab, "prior integration": previous})
    calls = []

    def block(eda, obj1, phase, before, logger):
        calls.append(phase)
        if phase == "integration":
            return {"status": "BLOCKED", "reason": "Synthetic missing integration dependency"}
        return {"status": "REUSED"}

    monkeypatch.setattr(continuation, "run_phase", block)
    assert _run(eda, obj1) == 2
    assert calls == ["clinical_features", "integration"]
    assert _status(obj1)["phases"]["downstream_validation"]["status"] == "BLOCKED"
    assert fingerprint({"laboratories": lab, "prior integration": previous}) == hashes
