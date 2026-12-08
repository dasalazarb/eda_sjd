"""Synthetic tests for the definitive clinical-episode spine step."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pandas as pd
import pytest

MODULE_PATH = Path(__file__).parents[1] / "src" / "11_build_clinical_episode_spine.py"
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location("clinical_episode_spine_11", MODULE_PATH)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(module)


def episodes() -> pd.DataFrame:
    """Return a small frozen episode table with all visit categories."""
    return pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p2", "p3"],
            "clinical_episode_id": ["p1_e1", "p1_e2", "p2_e1", "p3_e1"],
            "episode_start_date": pd.to_datetime(
                ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"]
            ),
            "clinical_anchor_date": pd.to_datetime(
                [None, "2024-02-01", None, "2024-04-01"]
            ),
            "episode_end_date": pd.to_datetime(
                ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"]
            ),
            "visit_type": [
                "research_or_procedure_only_candidate",
                "clinical_candidate",
                "ambiguous",
                "clinical_candidate",
            ],
            "clinical_visit": [False, True, False, True],
            "clinical_measure": [10, 11, 20, 30],
        }
    )


def baselines() -> pd.DataFrame:
    """Return one synthetic step-10 row per patient."""
    return pd.DataFrame(
        {
            "patient_id": ["p1", "p2", "p3"],
            "sjd_ever_1_2_4": [True, "true", False],
            "sjogrens_class_patient_values": ["1", "2 | 3", "3"],
            "clinical_baseline_episode_id": ["p1_e2", pd.NA, "p3_e1"],
            "clinical_baseline_date": ["2024-02-01", pd.NA, "2024-04-01"],
        }
    )


def test_build_spines_preserves_every_episode_for_sjd_patients() -> None:
    spine_all, spine_sjd = module.build_spines(episodes(), baselines())

    assert (
        spine_all["clinical_episode_id"].tolist()
        == episodes()["clinical_episode_id"].tolist()
    )
    assert spine_all["clinical_measure"].tolist() == [10, 11, 20, 30]
    assert set(spine_sjd["clinical_episode_id"]) == {"p1_e1", "p1_e2", "p2_e1"}
    assert spine_all.set_index("clinical_episode_id").loc[
        "p1_e2", "is_clinical_baseline"
    ]


def test_missing_baseline_produces_no_baseline_episode() -> None:
    _, spine_sjd = module.build_spines(episodes(), baselines())
    qc = module.build_qc(episodes(), *module.build_spines(episodes(), baselines()))

    assert not spine_sjd.loc[
        spine_sjd["patient_id"].eq("p2"), "is_clinical_baseline"
    ].any()
    assert qc.loc[0, "patients_sjd_without_clinical_baseline"] == 1
    assert qc.loc[0, "episodes_sjd_research_or_procedure_only"] == 1


def test_duplicate_patient_episode_pair_is_rejected() -> None:
    duplicated = pd.concat([episodes(), episodes().iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate patient/episode"):
        module.build_spines(duplicated, baselines())


def test_multiple_baseline_matches_are_rejected() -> None:
    spine = episodes().copy()
    spine["is_clinical_baseline"] = [True, True, False, False]

    with pytest.raises(ValueError, match="more than one clinical baseline"):
        module.hard_qc(spine)


def test_write_outputs_creates_csv_and_parquet_pairs(tmp_path: Path) -> None:
    spine_all, spine_sjd = module.build_spines(episodes(), baselines())
    qc = module.build_qc(episodes(), spine_all, spine_sjd)
    paths = {
        "output_all_path": tmp_path / "analytic" / "all.parquet",
        "output_all_csv_path": tmp_path / "analytic" / "all.csv",
        "output_sjd_path": tmp_path / "analytic" / "sjd.parquet",
        "output_sjd_csv_path": tmp_path / "analytic" / "sjd.csv",
        "qc_path": tmp_path / "reports" / "qc.csv",
        "qc_parquet_path": tmp_path / "reports" / "qc.parquet",
    }

    module.write_outputs(spine_all, spine_sjd, qc, **paths)

    assert all(path.is_file() for path in paths.values())
    assert len(pd.read_parquet(paths["output_all_path"])) == len(spine_all)
    assert len(pd.read_csv(paths["output_all_csv_path"])) == len(spine_all)
    assert len(pd.read_parquet(paths["output_sjd_path"])) == len(spine_sjd)
    assert len(pd.read_csv(paths["output_sjd_csv_path"])) == len(spine_sjd)
    assert pd.read_parquet(paths["qc_parquet_path"]).equals(qc)
    assert pd.read_csv(paths["qc_path"]).columns.tolist() == qc.columns.tolist()



def test_cli_preserves_numeric_looking_patient_ids(tmp_path: Path, monkeypatch) -> None:
    """Step 10 CSV IDs retain their raw spelling when joined to 09d."""
    patient_ids = {"p1": "0001", "p2": "1", "p3": "003"}
    source, comparison = episodes(), baselines()
    for frame in (source, comparison):
        frame["patient_id"] = frame["patient_id"].map(patient_ids)
    input_path = tmp_path / "episodes.parquet"
    baseline_path = tmp_path / "baseline.csv"
    output_path = tmp_path / "sjd.parquet"
    source.to_parquet(input_path, index=False)
    comparison.to_csv(baseline_path, index=False)
    monkeypatch.setitem(module.execution.__globals__, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(sys, "argv", [
        str(MODULE_PATH),
        "--input-path", str(input_path),
        "--baseline-path", str(baseline_path),
        "--output-all-path", str(tmp_path / "all.parquet"),
        "--output-all-csv-path", str(tmp_path / "all.csv"),
        "--output-sjd-path", str(output_path),
        "--output-sjd-csv-path", str(tmp_path / "sjd.csv"),
        "--qc-path", str(tmp_path / "qc.csv"),
        "--qc-parquet-path", str(tmp_path / "qc.parquet"),
    ])
    module.main()

    restored = pd.read_parquet(output_path)
    assert restored["patient_id"].tolist() == ["0001", "0001", "1"]
    assert restored["is_clinical_baseline"].tolist() == [False, True, False]



def test_spine_propagates_baseline_provenance_and_keeps_prior_episode():
    comparison = baselines()
    comparison["original_clinical_baseline_episode_id"] = ["p1_e1", pd.NA, "p3_e1"]
    comparison["original_clinical_baseline_date"] = ["2024-01-01", pd.NA, "2024-04-01"]
    comparison["clinical_baseline_selection_reason"] = [
        "first_eligible_after_original", "no_eligible_clinical_evaluation", "original_eligible",
    ]
    source = episodes()
    spine, _ = module.build_spines(source, comparison)
    pd.testing.assert_frame_equal(spine[source.columns], source)
    prior, selected = [spine.set_index("clinical_episode_id").loc[key] for key in ("p1_e1", "p1_e2")]
    assert prior["is_pre_clinical_baseline"]
    assert not prior["is_clinical_baseline"]
    assert selected["is_clinical_baseline"]
    assert not selected["is_pre_clinical_baseline"]
    assert selected["original_clinical_baseline_episode_id"] == "p1_e1"
    assert selected["clinical_baseline_selection_reason"] == "first_eligible_after_original"
    assert not spine.loc[spine["patient_id"].eq("p2"), "is_pre_clinical_baseline"].any()
