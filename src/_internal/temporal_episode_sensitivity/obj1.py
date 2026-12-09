"""Run the experiment's OBJ1 consumers in their own Python process."""

from __future__ import annotations

import importlib
import json
import os
import secrets
import sys
import traceback
from pathlib import Path

import pandas as pd

import common

KEY = ["patient_id", "clinical_episode_id"]


def safe_diagnostic(error: Exception) -> str:
    """Report exception type and stack locations only, never values or messages."""
    locations = [
        f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"
        for frame in traceback.extract_tb(error.__traceback__)
    ]
    return " > ".join([type(error).__name__, *locations])


def describe(root: Path) -> None:
    """Resolve OBJ1's canonical dependency paths without reading patient data."""
    paths = {
        "longitudinal_ids": common.LONGITUDINAL_ID_LIST,
        "obj1_spine": common.CLINICAL_VISIT_SPINE_PARQUET,
        "obj1_pop": common.POP_LONGITUDINAL_PARQUET,
        "obj1_codebook": common.DEFAULT_CODEBOOK,
        "obj1_serology": common.SEROLOGY_EPISODE_PARQUET,
        "obj1_labs_wide": common.LABS_EPISODE_WIDE_PARQUET,
    }
    (root / "obj1_paths.json").write_text(json.dumps({key: str(path) for key, path in paths.items()}))


def setup(root: Path) -> None:
    """Resolve the fixed population and private audit tokens through OBJ1."""
    from src._internal.block_A._08_build_medications.documentation import pseudonym

    step00 = importlib.import_module("src.00_build_visit_spine")
    roster = pd.read_csv(common.LONGITUDINAL_ID_LIST)
    reference = pd.read_parquet(root / "reference.parquet")
    selected, metrics = step00.filter_longitudinal_patients(reference, roster)
    all_episodes, clinical, _, _ = step00.build_episode_spines(selected)
    all_episodes[KEY].to_parquet(root / "population.parquet", index=False)
    clinical.to_parquet(root / "reference_clinical.parquet", index=False)
    (root / "roster_qc.json").write_text(json.dumps(metrics))
    roster[["patient_id"]].dropna().drop_duplicates().to_parquet(root / "roster.parquet", index=False)

    # Use run-local HMAC tokens. The key is never serialized, and the crosswalk
    # exists only in a private temporary directory until publication completes.
    configured_key = os.environ.get("TEMPORAL_EPISODE_PSEUDONYM_KEY")
    secret = Path(configured_key).read_bytes() if configured_key else secrets.token_bytes(32)
    if len(secret) < 32:
        raise ValueError("The QC HMAC key must contain at least 32 bytes")
    rows = pd.read_parquet(root / "identifiers.parquet")
    rows["patient_token"] = rows["patient_id"].map(
        lambda value: pseudonym(secret, "episode_sensitivity_patient", str(value))
    )
    rows["row_token"] = rows["row_id_raw"].map(
        lambda value: pseudonym(secret, "episode_sensitivity_row", str(value))
    )
    rows.to_parquet(root / "tokens.parquet", index=False)


def selected_lab_dates(selected: pd.DataFrame, usable: pd.DataFrame) -> pd.DataFrame:
    """Recover the selected sample day without substituting a result/report day.

    The published selection gives a matching day and assay provenance. Multiple
    eligible source rows can match them, so only retain a date when all plausible
    rows agree. Result and report dates are retained independently.
    """
    identity = KEY + ["lab_id", "order_name_original", "cluster_name_original", "source_protocol"]
    dates = ["lab_collection_date", "lab_specimen_date", "lab_result_date", "lab_reported_date"]
    result = selected.copy()
    if result.empty:
        return result.assign(measurement_date=pd.NaT, result_date=pd.NaT, report_date=pd.NaT)
    fields = identity + ["lab_date", *dates]
    evidence = usable[fields].rename(columns={"lab_date": "selected_lab_date"})
    evidence = evidence.merge(
        result[identity + ["selected_lab_date"]].assign(_selection=result.index),
        on=identity + ["selected_lab_date"], how="inner", validate="many_to_one",
    )
    evidence["measurement_date"] = evidence["lab_collection_date"].combine_first(evidence["lab_specimen_date"])
    evidence = evidence.rename(columns={"lab_result_date": "result_date", "lab_reported_date": "report_date"})
    for column in ("measurement_date", "result_date", "report_date"):
        groups = evidence.groupby("_selection")[column].agg(["min", "max", "size", "count"])
        result[column] = groups["min"].where(groups["min"].eq(groups["max"]) & groups["size"].eq(groups["count"]))
    return result


def select_labs(
    directory: Path, episodes: pd.DataFrame, clinical: pd.DataFrame,
) -> dict[str, int]:
    """Select and harmonize analytically valid canonical analytes."""
    serology = importlib.import_module("src.block_A.01_serological_profile")
    labs = serology._add_lab_id(pd.read_parquet(directory / "matched_labs.parquet"))
    labs["_lab_record_id"] = pd.RangeIndex(len(labs))
    labs["_patient_id_match"] = serology._normalize_patient_id(labs["patient_id"])
    identity = episodes[["patient_id"]].drop_duplicates().copy()
    identity["_patient_id_match"] = serology._normalize_patient_id(identity["patient_id"])
    if identity["_patient_id_match"].isna().any() or identity["_patient_id_match"].duplicated().any():
        raise ValueError("OBJ1 laboratory normalization is not one-to-one for the scenario spine")
    usable = labs.loc[serology.eligible_matched_labs(labs)].copy()
    usable = usable.rename(columns={"matched_clinical_episode_id": "clinical_episode_id"})
    usable["patient_id"] = usable["_patient_id_match"].map(identity.set_index("_patient_id_match").patient_id)
    episode_keys = pd.MultiIndex.from_frame(episodes[KEY])
    if not pd.MultiIndex.from_frame(usable[KEY]).isin(episode_keys).all():
        raise ValueError("Selected lab refers to an episode outside the experimental spine")
    context_fields = [
        "clinical_visit", "visit_type", "clinical_anchor_date", "episode_start_date",
        "episode_end_date", "clinical_baseline_episode_id", "clinical_baseline_date", "is_clinical_baseline",
    ]
    usable = usable.drop(columns=context_fields, errors="ignore").merge(
        episodes[KEY + context_fields], on=KEY, validate="many_to_one",
    )
    usable = usable.loc[usable["lab_id"].notna()]
    selected, _ = serology.select_episode_analytes(usable, episodes)
    selected = serology.harmonize_selected_units(selected)
    clinical_index = pd.MultiIndex.from_frame(clinical[KEY])
    if not selected.empty:
        selected = selected.loc[pd.MultiIndex.from_frame(selected[KEY]).isin(clinical_index)]
    wide, violations = serology.build_wide(clinical, selected, usable)
    wide = serology.merge_baseline(wide, pd.read_parquet(directory / "baseline_labs.parquet"))
    if violations or not pd.MultiIndex.from_frame(wide[KEY]).equals(clinical_index):
        raise AssertionError("OBJ1 laboratory wide QC failed")
    if "selected_unit_harmonized" in selected:
        selected["selected_unit"] = selected["selected_unit_harmonized"]
    selected = selected_lab_dates(selected, usable)
    fields = KEY + ["lab_id", "canonical_analyte", "measurement_date", "result_date", "report_date",
                    "selected_unit", "selection_status"]
    accepted = {"selected_single", "selected_repeated_numeric_median", "selected_qualitative", "selected_censored"}
    if selected.empty:
        valid = selected.reindex(columns=fields)
    else:
        valid = selected.loc[
            selected["canonical_analyte"].notna()
            & selected["selection_status"].isin(accepted)
            & ~selected["result_conflict"], fields
        ]
    valid.to_parquet(directory / "selected_labs.parquet", index=False)
    baseline_fields = [name for name in serology.BASELINE_FEATURES if name in wide]
    wide.loc[wide["is_clinical_baseline"], KEY + baseline_fields].to_parquet(
        directory / "baseline_features.parquet", index=False,
    )
    return {
        "lab_records_eligible": len(usable),
        "lab_analytes_selected_valid": len(valid),
    }


def scenario(directory: Path) -> None:
    """Build the clinical view, POP, PRO scores and analytical lab coverage inputs."""
    from src._internal.block_A._01_pop_distribution.datasets import build_longitudinal_pop_dataset
    from src.derivations.pro_scoring import score_sf36_visit, score_profad_visit, score_mdafs_visit

    step00 = importlib.import_module("src.00_build_visit_spine")
    source = pd.read_parquet(directory / "fixed_spine.parquet")
    all_episodes, clinical, assertions, _ = step00.build_episode_spines(source)
    valid_anchors = clinical["clinical_anchor_date"].notna().all()
    zero_baseline = clinical.loc[clinical["is_clinical_baseline"], "time_since_clinical_baseline_days"].eq(0).all()
    if not all(assertions.values()) or not valid_anchors or not zero_baseline:
        raise AssertionError("Clinical spine anchors or signed baseline times failed QC")
    codebook_path = common.DEFAULT_CODEBOOK
    if codebook_path.is_file():
        from src._internal.block_A._01_pop_distribution.datasets import load_codebook
        codebook = load_codebook(codebook_path)
    else:
        codebook = None
    pop, qc, warnings = build_longitudinal_pop_dataset(clinical, codebook)
    for scorer in (score_sf36_visit, score_profad_visit, score_mdafs_visit):
        pop = scorer(pop)
    fields = KEY + [
        "essdai_total", "esspri_total_observed", "pop_status", "pop_status_detailed",
        "is_pop_baseline", "pop_baseline_episode_id", "pop_baseline_date",
        "pop_baseline_status", "clinical_visit_number", "time_since_clinical_baseline_days",
        "sf36_scoring_valid", "profad_scoring_valid", "mdafs_scoring_valid",
    ]
    pop[fields].to_parquet(directory / "pop.parquet", index=False)
    metrics = {key: int(value) for key, value in qc.items() if key.startswith("n_")}
    metrics["n_pop_warnings"] = len(warnings)
    if (directory / "matched_labs.parquet").is_file():
        try:
            metrics.update(select_labs(directory, all_episodes, clinical))
        except Exception as exc:
            metrics["lab_selection_error"] = type(exc).__name__
            metrics["lab_selection_trace"] = safe_diagnostic(exc)
    (directory / "obj1_qc.json").write_text(json.dumps(metrics))


if __name__ == "__main__":
    try:
        job = {"describe": describe, "setup": setup, "scenario": scenario}[sys.argv[1]]
        job(Path(sys.argv[2]))
    except Exception as error:
        # Canonical exception values can contain patient identifiers.
        sys.exit(f"OBJ1_DIAGNOSTIC: {safe_diagnostic(error)}")
