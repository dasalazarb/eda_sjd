"""Coordinate the private OBJ1 worker and publish its verified stage batches."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

from common import OutputBatch
from _internal.visit_review import fingerprint
from . import cohort_registry, ehr_labs
from .artifacts import Blocked, checked_output, hashes_match, read_manifest, write_manifest

QC = Path("outputs/qc/build_comparators")
STEP10 = Path("data/analytic/10_build_integrated_longitudinal_dataset")
EFFECTIVE = Path("data/analytic/semantic_harmonization")
PHASES = {
    "clinical_features": Path("data/intermediate/build_comparators/clinical_features"),
    "integration": STEP10 / "comparators",
    "semantic_harmonization": EFFECTIVE / "comparators",
    "downstream_validation": None,
}
MASTER = "10_integrated_longitudinal_clinical_episode.parquet"
CONTEXT = "10_integrated_longitudinal_context.parquet"
FINAL = "10_integrated_longitudinal_clinical_episode_effective.parquet"


def input_paths(eda: Path, obj1: Path) -> dict[str, Path]:
    """Resolve inputs under the existing producer names."""
    reg = cohort_registry.destinations(eda)
    filtered, labs, _ = ehr_labs._paths(eda)
    long, base_long, base_wide = ehr_labs.LAB_OUTPUTS
    return {
        **{name: reg[name] for name in ("membership", "history", "comparator")},
        "labs": labs / long, "baseline_long": labs / base_long, "baseline_wide": labs / base_wide,
        "ctdb": eda / "data_analytic/visits_long.parquet",
        "row_map": eda / "data_intermediate/clinical_episode_row_map.parquet",
        "medications:11D": filtered / "11D/Medication288444-1.csv",
        "medications:15D": filtered / "15D/Medication288476-1.csv",
        "sjd_spine": obj1 / "data/intermediate/00_clinical_visit_spine.parquet",
        "sjd_master": obj1 / STEP10 / MASTER, "sjd_context": obj1 / STEP10 / CONTEXT,
        "sjd_effective": obj1 / EFFECTIVE / FINAL, "sjd_share": obj1 / EFFECTIVE / "to_share.csv",
    }


def protected_paths(eda: Path, obj1: Path) -> dict[str, Path]:
    """Snapshot protected canonical SjD outputs around the full attempt."""
    paths = {path for name, path in input_paths(eda, obj1).items() if name.startswith("sjd_")}
    paths.update(obj1 / name for name in (
        "data/intermediate/00_episode_spine_all.parquet",
        "data/intermediate/01_pop_distribution/01_visit_level_classification.parquet",
        "data/intermediate/08_medication_episode_features.parquet",
        STEP10 / "10_variable_registry.csv", STEP10 / "10_variable_name_mapping.csv",
        STEP10 / "to_share.csv", STEP10 / Path(MASTER).with_suffix(".csv"), EFFECTIVE / Path(FINAL).with_suffix(".csv"),
    ))
    paths.update(eda / name for name in (
        "data_analytic/clinical_episode_spine_sjd.parquet",
        "data_analytic/clinical_episode_spine_all.parquet",
        *(Path("data_analytic/BTRIS") / name for name in ehr_labs.LAB_OUTPUTS),
    ))
    return {str(path): path for path in paths}


def verified_eda(eda: Path, registry: dict, ehr: dict) -> dict:
    """Reconcile Phase 2 QC and check its binding to the exact Step 12 release."""
    reg = cohort_registry.destinations(eda)
    registry_hashes = fingerprint({f"registry_{name}": reg[name] for name in
                                   ("membership", "history", "comparator", "validation")})
    if any(ehr["inputs_sha256"].get(name) != value or not value for name, value in registry_hashes.items()):
        raise ValueError("The EHR publication uses a different Step 12 selection")
    registry_outputs = {name: path for name, path in reg.items() if name != "validation"}
    if not hashes_match(registry_outputs, registry["outputs_sha256"]):
        raise ValueError("Step 12 publication no longer matches its manifest")
    if not hashes_match({name: eda / name for name in ehr["outputs_sha256"]}, ehr["outputs_sha256"]):
        raise ValueError("The EHR publication no longer matches its manifest")

    _, labs, qc = ehr_labs._paths(eda)
    totals = ehr["counts"]
    coverage = pd.read_csv(qc / "cohort_coverage.csv", keep_default_na=False, na_values=[""])
    if json.loads(coverage.to_json(orient="records")) != ehr["coverage"]:
        raise ValueError("Published EHR coverage differs from its manifest")
    if totals["admitted_patients"] != registry["counts"]["selection_status"].get("comparator"):
        raise ValueError("EHR coverage and Step 12 disagree on the admitted denominator")

    episode = pd.read_csv(qc / "20_lab_episode_match_summary.csv")
    semantic = pd.read_csv(qc / "20_lab_semantic_mapping_status_summary.csv")
    baseline = pd.read_csv(qc / "20b_baseline_lab_selection_summary.csv")
    pair_columns = ["order_name_original", "cluster_name_original"]
    records = pd.read_parquet(labs / ehr_labs.LAB_OUTPUTS[0], columns=[*pair_columns,
        "canonical_analyte", "mapping_status", "semantic_mapping_status",
        "matched_clinical_episode_id", "episode_match_method",
    ])
    candidates = pd.read_csv(qc / "20_btris_unmapped_pairs.csv")
    unmapped = records["canonical_analyte"].isna() | records["semantic_mapping_status"].eq("unexpected_unmapped")
    unexpected = int(records.mapping_status.eq("unexpected_unmapped").sum())
    unlinked = int(records.matched_clinical_episode_id.isna().sum())
    if (len(records) != totals["lab_records"] or unexpected != totals["lab_records_unmapped"]
            or unlinked != totals["lab_records_without_episode"]
            or episode["n"].sum() != len(records) or semantic["n_rows"].sum() != len(records)
            or candidates["n_rows"].sum() != unmapped.sum()
            or len(candidates) != len(records.loc[unmapped, pair_columns].drop_duplicates())
            or not baseline.n_patients_total.eq(totals["admitted_patients"]).all()):
        raise ValueError("Published Step 20/20b QC denominators do not reconcile")

    priority = pd.read_csv(qc / "20_btris_unmapped_lab_summary.csv")
    return {
        "coverage": ehr["coverage"],
        "mapping": {
            "total_lab_records": len(records),
            "observed_original_order_cluster_pairs": len(records[pair_columns].drop_duplicates()),
            "records_in_unmapped_candidate_pairs": int(unmapped.sum()),
            "unmapped_candidate_pairs": len(candidates),
            "records_mapping_status_unexpected_unmapped": unexpected,
            "records_without_episode_id": unlinked,
            "records_with_episode_id": len(records) - unlinked,
            "candidate_rule": "Missing canonical analyte or semantic_mapping_status = unexpected_unmapped",
            "mapping_status_rule": "mapping_status = unexpected_unmapped",
        },
        "episode_match": episode.to_dict("records"),
        "semantic_mapping": semantic.to_dict("records"),
        "unmapped_priority": json.loads(priority.to_json(orient="records")),
        "baseline_selection": baseline[[
            "baseline_feature", "n_patients_total", "n_patients_eligible", "n_with_any_measurement",
            "n_with_primary_status", "n_postbaseline_rescue", "n_same_day_conflicts", "n_longitudinal_discordance",
        ]].to_dict("records"),
    }


def run_phase(eda: Path, obj1: Path, phase: str, protected: dict, log) -> dict:
    """Run one OBJ1 phase and commit its files using the shared rollback batch."""
    worker = obj1 / "src/_internal/comparators/pipeline.py"
    if not worker.is_file():
        raise Blocked(f"OBJ1 comparator modules are missing: {worker}")
    scratch = checked_output(obj1, obj1 / QC / ".staging")
    # mkdtemp places private preparation beside the QC tree; it is removed after
    # the subprocess returns, including on a blocked run.
    scratch.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch.parent, prefix=".comparator-") as temporary:
        work = Path(temporary)
        paths = input_paths(eda, obj1)
        if phase == "clinical_features":
            reg = pd.read_parquet(paths["membership"])
            spine = pd.read_parquet(paths["comparator"])
            _, _, qc = ehr_labs._paths(eda)
            ehr = read_manifest(qc / ehr_labs.MANIFEST)
            crosswalk, _, _ = ehr_labs._linkage(spine, reg, Path(ehr["inputs"]["spine_all"]))
            link = work / "mrn_linkage.json"
            write_manifest(link, dict(sorted(crosswalk.items())))
            paths["mrn_linkage"] = link

        request, response = work / "request.json", work / "result.json"
        write_manifest(request, dict(eda=str(eda), obj1=str(obj1), phase=phase, protected=protected,
                                     inputs={name: str(path) for name, path in paths.items()}))
        log.info("Starting %s", phase)
        child = subprocess.run([sys.executable, "-m", "src._internal.comparators.pipeline",
                                str(request), str(response)], cwd=obj1, check=False)
        if child.returncode or not response.is_file():
            raise RuntimeError(f"OBJ1 phase {phase} did not return a status (exit {child.returncode})")
        payload = read_manifest(response)
        if payload.get("status") not in {"EXECUTED", "REUSED", "BLOCKED", "FAILED"}:
            raise ValueError("Invalid comparator worker status")
        products = payload.pop("publish", {})
        if products:
            allowed = [root for root in (PHASES[phase], QC / phase) if root is not None]
            with OutputBatch() as batch:
                for name, digest in products.items():
                    path = Path(name)
                    if path.is_absolute() or ".." in path.parts or not any(path.is_relative_to(root) for root in allowed):
                        raise ValueError("Comparator worker selected a destination outside its phase")
                    source = work / path
                    if source.is_symlink() or fingerprint({"file": source})["file"] != digest or not digest:
                        raise ValueError("Staged comparator artifact failed its hash check")
                    output = checked_output(obj1, obj1 / path)
                    batch.stage(output, "QC" if path.is_relative_to(QC) else "datasets",
                                lambda temp, source=source: copyfile(source, temp))
                if fingerprint({path: Path(path) for path in protected}) != protected:
                    raise ValueError("Protected SjD files changed before comparator publication")
                batch.publish()
        log.info("%s %s | counts=%s | resources=%s", phase, payload["status"],
                 payload.get("counts", {}), payload.get("resources", {}))
        return payload


def coverage_payload(obj1: Path, stages: dict) -> list[dict]:
    """Load only aggregates produced or verified by this attempt."""
    products = {
        "clinical_features": "clinical_feature_coverage.csv",
        "integration": "10_integrated_longitudinal_coverage.csv",
        "semantic_harmonization": "effective_changes_by_group_protocol.csv",
    }
    rows = []
    for phase, name in products.items():
        if stages[phase]["status"] in {"EXECUTED", "REUSED"}:
            path = obj1 / QC / phase / name
            rows.extend(json.loads(pd.read_csv(path, keep_default_na=False, na_values=[""]).to_json(orient="records")))
    return rows
