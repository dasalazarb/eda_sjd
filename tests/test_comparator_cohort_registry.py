"""Validate comparator publication using only synthetic frozen inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import pandas as pd
import pyarrow.parquet as pq
import pytest

from _internal.cohort_classification import SJD_CLASS_COL

SCRIPT = Path(__file__).resolve().parents[1] / "src/12_build_comparator_cohort_registry.py"
STEM = SCRIPT.stem
DAY = pd.Timestamp("2020-01-01")


def fixture_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write complete synthetic EDA and downstream roster snapshots."""
    eda = tmp_path / "eda"
    obj1 = tmp_path / "obj1"
    analytic = eda / "data_analytic"
    intermediate = eda / "data_intermediate"
    for path in (analytic, intermediate, obj1 / "data/raw", obj1 / "data/intermediate"):
        path.mkdir(parents=True)

    definitions = [
        ("sjd", "6", 0, True, "11D"), ("sjd", "1", 5, True, "11D"),
        ("excluded", "3", 0, True, "11D"), ("hv", "05.0", 0, True, "15D"),
        ("hv", None, -10, False, "15D"), ("hv", None, 20, False, "11D"),
        ("rssa", "6", 0, True, "11D"), ("rssa", "6", 60, True, "11D"),
        ("rssu", "7", 0, False, "15D"), ("other", "8", 0, True, "15D"),
        ("mixed", "5 | 8", 0, True, "11D"), ("unknown", "PRIVATEUNKNOWN<id>", 0, True, "11D"),
        ("blank", None, 0, True, "15D"), ("positive", "5", 0, True, "11D"),
        ("outside", "4 | 5", 0, True, "11D"), ("future", "5", 0, True, "11D"),
        ("future", "5", 3, True, "11D"), ("partial", "7", 0, True, "15D"),
        ("unknown_mixed", "8 | PRIVATEUNKNOWN<id>", 0, True, "11D"),
    ]
    spine = []
    visits = []
    row_map = []
    for index, (patient, code, offset, clinical, protocol) in enumerate(definitions):
        pid = f"PRIVATE-{patient}"
        episode = f"PRIVATE-EPISODE-{index:03}"
        row_id = f"PRIVATE-ROW-{index:03}"
        date = DAY + pd.Timedelta(days=offset)
        canonical = patient == "sjd"
        target = canonical or patient == "outside"
        spine.append({
            "patient_id": pid, "clinical_episode_id": episode, "episode_start_date": date,
            "clinical_anchor_date": date, "clinical_visit": clinical,
            SJD_CLASS_COL: code, "sjd_ever_1_2_4": target,
            "clinical_baseline_episode_id": "PRIVATE-EPISODE-001" if canonical else None,
            "clinical_baseline_date": DAY + pd.Timedelta(days=5) if canonical else None,
            "is_clinical_baseline": index == 1,
            "essdai__essdai_total_score": 7.0 if canonical else None,
            "pop": "Pop1" if canonical else None, "ids__patient_record_number": "MRN-PRIVATE-0000",
        })
        visits.append({"row_id_raw": row_id, SJD_CLASS_COL: code, "source_protocol": protocol})
        row_map.append({"row_id_raw": row_id, "patient_id": pid, "clinical_episode_id": episode,
                        "collection_date": date + pd.Timedelta(days=1) if patient == "future" and offset == 0 else date})
    # A second protocol contributes to the same episode, without another episode.
    visits.append({"row_id_raw": "PRIVATE-SHARED", SJD_CLASS_COL: "6", "source_protocol": "15D"})
    row_map.append({**row_map[6], "row_id_raw": "PRIVATE-SHARED"})
    all_episodes = pd.DataFrame(spine)
    original = all_episodes.loc[all_episodes["clinical_visit"]].sort_values(
        ["episode_start_date", "clinical_episode_id"]
    ).drop_duplicates("patient_id").set_index("patient_id")
    all_episodes["original_clinical_baseline_episode_id"] = all_episodes["patient_id"].map(original["clinical_episode_id"])
    all_episodes["original_clinical_baseline_date"] = all_episodes["patient_id"].map(original["clinical_anchor_date"])
    all_episodes.to_parquet(analytic / "clinical_episode_spine_all.parquet", index=False)
    all_episodes.loc[all_episodes["sjd_ever_1_2_4"]].to_parquet(
        analytic / "clinical_episode_spine_sjd.parquet", index=False
    )
    all_episodes.loc[all_episodes["patient_id"].eq("PRIVATE-sjd")].to_parquet(
        obj1 / "data/intermediate/00_episode_spine_all.parquet", index=False
    )
    pd.DataFrame(visits).to_parquet(analytic / "visits_long.parquet", index=False)
    pd.DataFrame(row_map).to_parquet(intermediate / "clinical_episode_row_map.parquet", index=False)
    (obj1 / "data/raw/list_ids_longitudinal.csv").write_text("patient_id\nPRIVATE-sjd\n")
    criteria = tmp_path / "criteria.csv"
    criteria.write_text("patient_id,meets_2002,meets_2016\nPRIVATE-positive,true,\nPRIVATE-partial,,false\n")
    return eda, obj1, criteria


def run_entrypoint(eda: Path, obj1: Path, criteria: Path) -> subprocess.CompletedProcess[str]:
    """Execute the publisher against the isolated fixture paths."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--eda-root", str(eda), "--obj1-root", str(obj1),
         "--criteria", str(criteria)], check=False, capture_output=True, text=True,
    )


def test_registry_publication_preserves_frozen_inputs(tmp_path: Path) -> None:
    eda, obj1, criteria = fixture_paths(tmp_path)
    inputs = [*eda.rglob("*.parquet"), *obj1.rglob("*.parquet"), *obj1.rglob("*.csv"), criteria]
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    attempt = run_entrypoint(eda, obj1, criteria)
    assert attempt.returncode == 0, attempt.stderr
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs} == hashes

    output = eda / "data_intermediate" / STEM
    qc = eda / "outputs/qc" / STEM
    report = eda / "outputs/reports" / STEM / "cohort_inventory.html"
    registry = pd.read_parquet(output / "cohort_membership.parquet").set_index("patient_id")
    history = pd.read_parquet(output / "classification_history.parquet")
    expected = {
        "sjd": ("SjD", "sjd"), "excluded": ("EA Excluded", "comparator"),
        "hv": ("HV", "comparator"), "rssa": ("RSSA", "comparator"),
        "rssu": ("RSSU", "comparator"), "other": ("Other", "comparator"),
        "mixed": ("Indeterminate", "review"), "unknown": ("Indeterminate", "review"),
        "blank": ("Indeterminate", "no_classification"), "positive": ("HV", "review"),
        "outside": ("Indeterminate", "review"), "future": ("HV", "comparator"),
        "partial": ("RSSU", "comparator"), "unknown_mixed": ("Other", "review"),
    }
    assert len(registry) == len(expected)
    for patient, selection in expected.items():
        assert tuple(registry.loc[f"PRIVATE-{patient}", ["cohort_group", "selection_status"]]) == selection
    assert registry.loc["PRIVATE-sjd", "classification_changed"]
    assert registry.loc["PRIVATE-sjd", "has_comparator_history"]
    assert registry.loc["PRIVATE-sjd", "reference_baseline_date"] == DAY
    assert registry.loc["PRIVATE-hv", "reference_baseline_date"] == DAY
    assert registry.loc["PRIVATE-hv", "n_clinical_visits"] == 1
    assert pd.isna(registry.loc["PRIVATE-rssu", "reference_baseline_episode_id"])
    assert pd.isna(registry.loc["PRIVATE-future", "reference_baseline_classification"])
    assert registry.loc["PRIVATE-rssa", "follow_up_days"] == 60
    assert registry.loc["PRIVATE-positive", "criteria_discordance"]
    assert registry.loc["PRIVATE-partial", "criteria_availability"] == "partial"
    assert pd.isna(registry.loc["PRIVATE-partial", "criteria_discordance"])
    assert history.loc[history["patient_id"].eq("PRIVATE-mixed"), "classification_status"].item() == "conflict"

    source_path = eda / "data_analytic/clinical_episode_spine_all.parquet"
    comparator_path = output / "comparator_episode_spine.parquet"
    all_spine = pd.read_parquet(source_path)
    comparator = pd.read_parquet(comparator_path)
    admitted = registry.index[registry["selection_status"].eq("comparator")]
    expected_rows = all_spine.loc[all_spine["patient_id"].isin(admitted)].reset_index(drop=True)
    pd.testing.assert_frame_equal(comparator[list(all_spine)], expected_rows)
    schema = pq.read_schema(comparator_path)
    assert all(schema.field(field.name) == field for field in pq.read_schema(source_path))
    counts = pd.read_csv(qc / "cohort_inventory.csv")
    totals = counts.loc[counts["protocol"].eq("All")]
    assert totals["patients"].sum() == len(registry)
    assert totals["episodes"].sum() == len(history)
    assert counts.loc[counts["protocol"].eq("15D") & counts["cohort_group"].eq("RSSA"), "episodes"].item() == 1

    validation = json.loads((qc / "validation.json").read_text())
    assert validation["checks"]["published_step_00_keys_and_baselines_match"]
    assert validation["counts"]["candidates"] == 11
    html = report.read_text()
    payload = json.loads(re.search(r'<script id="payload" type="application/json">(.*?)</script>', html).group(1))
    assert payload["inventory"] == counts.to_dict("records")
    assert len(payload["patients"]) == len(registry)
    assert not any(text in html for text in ("PRIVATE-", "PRIVATEUNKNOWN", "2020-01-01"))
    assert "<script src=" not in html
    assert report.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("bad_input", ["duplicate_key", "roster_mismatch", "published_snapshot_mismatch"])
def test_validation_failures_keep_previous_products(tmp_path: Path, bad_input: str) -> None:
    eda, obj1, criteria = fixture_paths(tmp_path)
    first = run_entrypoint(eda, obj1, criteria)
    assert first.returncode == 0, first.stderr
    previous = {
        path: path.read_bytes()
        for path in [*eda.glob(f"data_intermediate/{STEM}/*"), *eda.glob(f"outputs/*/{STEM}/*")]
        if path.name != "execution.log"
    }
    if bad_input == "roster_mismatch":
        (obj1 / "data/raw/list_ids_longitudinal.csv").write_text("patient_id\nno-match\n")
    elif bad_input == "published_snapshot_mismatch":
        path = obj1 / "data/intermediate/00_episode_spine_all.parquet"
        source = pd.read_parquet(path)
        source.assign(is_clinical_baseline=False).to_parquet(path, index=False)
    else:
        path = eda / "data_analytic/clinical_episode_spine_all.parquet"
        source = pd.read_parquet(path)
        pd.concat([source, source.iloc[:1]]).to_parquet(path, index=False)
    attempt = run_entrypoint(eda, obj1, criteria)
    assert attempt.returncode != 0
    assert {path: path.read_bytes() for path in previous} == previous

def test_empty_comparator_keeps_source_schema(tmp_path: Path) -> None:
    eda, obj1, criteria = fixture_paths(tmp_path)
    source = eda / "data_analytic/clinical_episode_spine_all.parquet"
    ids = pd.read_parquet(source, columns=["patient_id"])["patient_id"].unique()
    pd.DataFrame({"patient_id": ids, "meets_2016": True}).to_csv(criteria, index=False)
    attempt = run_entrypoint(eda, obj1, criteria)
    assert attempt.returncode == 0, attempt.stderr
    result = eda / "data_intermediate" / STEM / "comparator_episode_spine.parquet"
    assert pq.read_metadata(result).num_rows == 0
    output_schema = pq.read_schema(result)
    assert all(output_schema.field(field.name) == field for field in pq.read_schema(source))
