"""Run the established EDA EHR/laboratory sequence for admitted comparators."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Iterator

import pandas as pd

from common import ANALYTIC_DIR, INTERMEDIATE_DIR, QC_DIR, RAW_DIR, ROOT, ExecutionSummary, OutputBatch
from _internal.comparator_cohorts import KEYS, PROTOCOLS, validate_keys
from _internal.s20_btris_visit_date_match.normalization import _normalize_patient_id
from _internal.visit_review import fingerprint
from .artifacts import Blocked, checked_output, hashes_match, read_manifest, runtime_versions, write_manifest
from .cohort_registry import destinations

FILTER = import_module("19_filter_btris_patients")
RULES = import_module("20c_btris_lab_rule_harmonization")
LABS = import_module("20_btris_visit_date_match_report")
BASELINE = import_module("20b_btris_baseline_labs")
MANIFEST = "validation.json"
LAB_OUTPUTS = (
    "20_btris_lab_records_long.parquet",
    BASELINE.LONG_OUTPUT.name,
    BASELINE.WIDE_OUTPUT.name,
)
# Individual diagnostics stay in the private staging directory. Keep the
# aggregate producer QC needed to understand completeness and semantics.
AGGREGATE_QC = (
    "20_lab_record_summary.csv", "20_lab_episode_match_summary.csv",
    "20_lab_semantic_mapping_status_summary.csv",
    "20_core_lab_mapping_qc.csv", "20b_baseline_lab_selection_summary.csv",
    "20_btris_unmapped_lab_summary.csv",
    *(f"20c_{protocol}_{table}.csv" for protocol in PROTOCOLS
      for table in ("harmonization_status_summary", "unmatched_rule_pairs")),
)
QC_PRODUCTS = (
    "19_btris_patient_filter_report.csv", "cohort_coverage.csv",
    "20_btris_unmapped_pairs.csv", *AGGREGATE_QC,
)


def _code() -> dict[str, str | None]:
    src = ROOT / "src"
    paths = [ROOT / "requirements.txt", src / "common.py", src / "btris_lab_harmonization.py",
             Path(__file__), Path(__file__).with_name("artifacts.py")]
    paths.extend(Path(module.__file__) for module in (FILTER, RULES, LABS, BASELINE))
    for name in ("s20_btris_visit_date_match", "s20b_btris_baseline_labs"):
        paths.extend((src / "_internal" / name).glob("*.py"))
    return fingerprint({str(path.relative_to(ROOT)): path for path in paths})


def _paths(root: Path) -> tuple[Path, Path, Path]:
    return (
        root / INTERMEDIATE_DIR.relative_to(ROOT) / "BTRIS/comparators",
        root / ANALYTIC_DIR.relative_to(ROOT) / "BTRIS/comparators",
        root / QC_DIR.relative_to(ROOT) / "build_comparators/ehr_labs",
    )


def _sources(root: Path) -> tuple[list[Path], list[Path], dict[str, Path]]:
    raw = root / RAW_DIR.relative_to(ROOT)
    intermediate = root / INTERMEDIATE_DIR.relative_to(ROOT)
    raw_dirs = [raw / "BTRIS" / protocol for protocol in PROTOCOLS]
    extracts = FILTER._iter_csv_files(raw_dirs)
    for directory in raw_dirs:
        files = [path for path in extracts if path.is_relative_to(directory) and FILTER._is_lab_file(path)]
        if not files:
            raise Blocked(f"Required original BTRIS Lab CSV extracts are missing in {directory}")
        if any(path.parent != directory or not path.name.startswith(("Lab", "lab")) for path in files):
            raise Blocked(f"Step 20c requires Lab*.csv or lab*.csv directly under {directory}")
    inputs = {
        "order_catalog": raw / "unique_OrderSets.csv",
        "lab_rules": root / RULES.RULE_INPUT.name,
        "lab_reference": intermediate / "BTRIS/20_lab_order_cluster_reference.csv",
        "spine_all": root / ANALYTIC_DIR.relative_to(ROOT) / "clinical_episode_spine_all.parquet",
    }
    inputs.update({f"registry_{key}": path for key, path in destinations(root).items() if key in {
        "comparator", "membership", "history", "validation",
    }})
    inputs.update({f"extract:{path.relative_to(raw)}": path for path in extracts})
    for path in inputs.values():
        if not path.is_file():
            raise Blocked(f"Required EHR input is missing: {path}")
    return raw_dirs, extracts, inputs


def _linkage(
    spine: pd.DataFrame, membership: pd.DataFrame, all_path: Path,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Resolve existing MRN links and preserve the analytical ID namespace."""
    validate_keys(spine, KEYS, "Comparator spine")
    selected = set(membership.loc[membership["selection_status"].eq("comparator"), "patient_id"])
    if set(spine["patient_id"]) != selected:
        raise ValueError("Step 12 comparator membership and episode IDs disagree")
    analytical = pd.Series(sorted(selected), dtype="string")
    normal = _normalize_patient_id(analytical)
    if normal.isna().any() or normal.duplicated().any():
        raise ValueError("Comparator patient IDs collide after the canonical lab normalization")
    restore = dict(zip(normal, analytical))
    if FILTER.MRN_COLUMN not in spine:
        raise Blocked(f"Comparator spine lacks the authorized {FILTER.MRN_COLUMN} linkage")
    pairs = spine[["patient_id", FILTER.MRN_COLUMN]].copy()
    pairs["mrn"] = pairs[FILTER.MRN_COLUMN].map(FILTER._canonical_patient_record_number)
    pairs = pairs.loc[pairs["mrn"].ne(""), ["patient_id", "mrn"]].drop_duplicates()
    if pairs["mrn"].duplicated().any() or pairs["patient_id"].duplicated().any():
        raise Blocked("Comparator patient and MRN linkage is not one-to-one")
    if not pairs.empty:
        other = pd.read_parquet(all_path, columns=["patient_id", FILTER.MRN_COLUMN])
        outside = other.loc[~other["patient_id"].isin(selected), FILTER.MRN_COLUMN]
        if outside.map(FILTER._canonical_patient_record_number).isin(pairs["mrn"]).any():
            raise Blocked("A comparator MRN also belongs to a patient outside the admitted population")
    lookup = dict(zip(pairs["mrn"], pairs["patient_id"]))
    ehr_to_lab = dict(zip(_normalize_patient_id(pairs["mrn"]), _normalize_patient_id(pairs["patient_id"])))
    if any(pd.isna(key) for key in ehr_to_lab):
        raise Blocked("A comparator MRN is not representable under Step 20 normalization")
    return lookup, ehr_to_lab, restore


def _baseline_spine(spine: pd.DataFrame) -> pd.DataFrame:
    """Prepare a private episode view for the Step 20/20b baseline contract."""
    view = spine.assign(
        clinical_baseline_episode_id=spine["reference_baseline_episode_id"],
        clinical_baseline_date=spine["reference_baseline_date"],
        is_clinical_baseline=spine["is_reference_baseline"],
    )
    ordered = view.sort_values(["patient_id", "episode_start_date", "clinical_episode_id"])
    reached = ordered.groupby("patient_id")["is_clinical_baseline"].cummax()
    view["is_pre_clinical_baseline"] = (~reached & ordered["clinical_baseline_episode_id"].notna())
    return view


def _filter(
    raw_dirs: list[Path], extracts: list[Path], orders: Path, output: Path,
    published: Path, lookup: dict[str, str], qc: Path,
) -> tuple[dict[str, set[str]], int]:
    allowed = FILTER._load_allowed_order_names(orders)
    discovered = {protocol: set() for protocol in PROTOCOLS}
    totals = []
    for path in extracts:
        protocol = FILTER._protocol_for(path, raw_dirs)
        frame, metrics, rows = FILTER._filter_single_csv(path, set(lookup), allowed, preserve_mrn_text=True)
        target = FILTER._output_path_for(path, raw_dirs, output)
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target, index=False)
        discovered[protocol].update(lookup[key] for key in rows)
        totals.append({**metrics, "protocol": protocol, "output_path": str(published / target.relative_to(output))})
    report = pd.DataFrame(totals)
    report.to_csv(qc / "19_btris_patient_filter_report.csv", index=False)
    return discovered, int(report["rows_output"].sum())


def _validated_products(
    analytic: Path, restore: dict[str, str], spine: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify patient/episode ownership and restore the original analytical IDs."""
    lab, selected, wide = (pd.read_parquet(analytic / name) for name in LAB_OUTPUTS)
    episode_keys = set(map(tuple, spine[KEYS].itertuples(index=False, name=None)))
    for table in (lab, selected, wide):
        ids = table["patient_id"].map(restore)
        if ids.isna().any():
            raise ValueError("An EHR-derived patient is outside the admitted population")
        table["patient_id"] = ids.astype("string")
    validate_keys(wide, ["patient_id"], "Wide baseline laboratories")
    validate_keys(selected, ["patient_id", "baseline_feature"], "Long baseline laboratories")
    if set(wide["patient_id"]) != set(restore.values()) or set(selected["patient_id"]) != set(restore.values()):
        raise ValueError("Baseline labs lost an admitted patient with missing data")
    associated = lab.dropna(subset=["matched_clinical_episode_id"])
    if not set(associated[["patient_id", "matched_clinical_episode_id"]].itertuples(index=False, name=None)).issubset(episode_keys):
        raise ValueError("A lab is linked to an episode outside its comparator patient")
    for name, table in zip(LAB_OUTPUTS, (lab, selected, wide)):
        table.to_parquet(analytic / name, index=False)
    return lab, selected


def _coverage(
    membership: pd.DataFrame, linked: set[str], discovered: dict[str, set[str]],
    labs: pd.DataFrame, selected: pd.DataFrame, history: pd.DataFrame,
) -> list[dict]:
    admitted = membership.loc[membership["selection_status"].eq("comparator")]
    names = ("All", *PROTOCOLS, "Unknown")
    by_protocol = {
        value: set(history.loc[history["protocols"].fillna("Unknown").str.split(" | ", regex=False)
                               .map(lambda values: value in values), "patient_id"])
        for value in names[1:]
    }
    rows = []
    for protocol in names:
        scoped = admitted if protocol == "All" else admitted.loc[admitted["patient_id"].isin(by_protocol[protocol])]
        found = set().union(*discovered.values()) if protocol == "All" else discovered.get(protocol, set())
        evidence = labs if protocol == "All" else labs.loc[labs["source_protocol"].eq(protocol)]
        for group, part in scoped.groupby("cohort_group", sort=True):
            ids = set(part["patient_id"])
            records = evidence.loc[evidence["patient_id"].isin(ids)]
            base = selected.loc[selected["patient_id"].isin(ids)]
            baseline = base.loc[base["selected_lab_date"].notna()]
            row = {"group": group, "protocol": protocol, "patients": len(ids)}
            rows.append({
                **row, "modality": "EHR", "variable": "All", "linked": len(ids & linked),
                "observed": len(ids & found), "records": None, "unlinked_episodes": None, "unmapped": None,
            })
            rows.append({
                **row, "modality": "Laboratories", "variable": "All", "linked": len(ids & linked),
                "observed": records["patient_id"].nunique(), "records": len(records),
                "unlinked_episodes": int(records["matched_clinical_episode_id"].isna().sum()),
                "unmapped": int(records["mapping_status"].eq("unexpected_unmapped").sum()),
            })
            for feature in sorted(set(base["baseline_feature"])):
                observed = baseline.loc[baseline["baseline_feature"].eq(feature)]
                rows.append({
                    **row, "modality": "Baseline laboratories", "variable": feature,
                    "linked": len(ids & linked), "observed": observed["patient_id"].nunique(),
                    "records": len(observed), "unlinked_episodes": None, "unmapped": None,
                })
    return rows


def _previous_paths(root: Path, prior: dict, bases: tuple[Path, ...]) -> dict[str, Path]:
    paths = {}
    for name in prior.get("outputs_sha256", {}):
        path = root / name
        if not any(path.is_relative_to(base) and path != base for base in bases):
            raise ValueError("Previous EHR manifest points outside comparator outputs")
        paths[name] = checked_output(root, path)
    return paths


@contextmanager
def _scratch(root: Path, summary: ExecutionSummary) -> Iterator[Path]:
    with TemporaryDirectory(prefix=".comparator-ehr-", dir=root) as name:
        work = Path(name)
        try:
            yield work
        finally:
            for path in list(summary.outputs):
                if path.is_relative_to(work):
                    del summary.outputs[path]


def run_or_reuse(root: Path, summary: ExecutionSummary) -> tuple[str, dict]:
    """Publish an isolated comparator EHR batch after all four producers pass."""
    raw_dirs, extracts, inputs = _sources(root)
    filtered, analytic, qc = _paths(root)
    manifest = checked_output(root, qc / MANIFEST)
    prior = read_manifest(manifest)
    previous = _previous_paths(root, prior, (filtered, analytic, qc))
    before = fingerprint(inputs)
    code = _code()
    runtime = runtime_versions("numpy", "pandas", "pyarrow", "openpyxl")
    input_paths = {name: str(path) for name, path in inputs.items() if not name.startswith("extract:")}
    expected = {
        *(FILTER._output_path_for(path, raw_dirs, filtered) for path in extracts),
        *(analytic / name for name in LAB_OUTPUTS),
        *(qc / name for name in QC_PRODUCTS),
    }
    for path in expected:
        checked_output(root, path)
    current_filtered = {path for path in filtered.rglob("*") if not path.is_dir()}
    if current_filtered - set(previous.values()):
        raise Blocked("Comparator BTRIS directory contains files without a publication manifest")
    if (
        prior.get("inputs_sha256") == before and prior.get("producer_sha256") == code
        and prior.get("runtime_versions") == runtime
        and prior.get("inputs") == input_paths and set(previous.values()) == expected
        and hashes_match(previous, prior["outputs_sha256"])
    ):
        return "REUSED", prior
    membership = pd.read_parquet(inputs["registry_membership"])
    spine = pd.read_parquet(inputs["registry_comparator"])
    if spine.empty:
        raise Blocked("The verified registry contains zero admitted comparators")
    lookup, ehr_to_lab, restore = _linkage(spine, membership, inputs["spine_all"])

    with _scratch(root, summary) as work:
        filtered_temp, qc_temp, analytic_temp = (work / name for name in ("filtered", "qc", "analytic"))
        qc_temp.mkdir()
        analytic_temp.mkdir()
        view = work / "reference_spine.parquet"
        _baseline_spine(spine).to_parquet(view, index=False)
        discovered, total_records = _filter(
            raw_dirs, extracts, inputs["order_catalog"], filtered_temp, filtered, lookup, qc_temp,
        )
        with OutputBatch() as files:
            RULES._run(filtered_temp, inputs["lab_rules"], qc_temp, summary, files, preserve_mrn_text=True)
            files.publish()
        lab_path, selected_path, wide_path = (analytic_temp / name for name in LAB_OUTPUTS)
        LABS._run(
            LABS.LabConfig(view, filtered_temp, inputs["lab_reference"], lab_path, qc_temp), summary,
            ehr_to_patient=ehr_to_lab, published_btris_root=filtered,
        )
        BASELINE._run(lab_path, view, selected_path, wide_path, qc_temp, summary)
        labs, selected = _validated_products(analytic_temp, restore, spine)
        coverage = _coverage(membership, set(lookup.values()), discovered, labs, selected,
                             pd.read_parquet(inputs["registry_history"]))
        pd.DataFrame(coverage).to_csv(qc_temp / "cohort_coverage.csv", index=False)
        columns = ["order_name_original", "cluster_name_original", "n_rows", "n_patients", "audit_priority"]
        unmapped = pd.read_csv(qc_temp / "20_btris_unmapped_lab_candidates.csv", usecols=columns)
        unmapped.to_csv(qc_temp / "20_btris_unmapped_pairs.csv", index=False)
        counts = {
            "admitted_patients": len(restore), "with_mrn_link": len(lookup),
            "with_ehr_records": len(set().union(*discovered.values())), "ehr_records": total_records,
            "with_labs": labs["patient_id"].nunique(), "lab_records": len(labs),
            "lab_records_without_episode": int(labs["matched_clinical_episode_id"].isna().sum()),
            "lab_records_unmapped": int(labs["mapping_status"].eq("unexpected_unmapped").sum()),
            "with_baseline_labs": selected.loc[selected["selected_lab_date"].notna(), "patient_id"].nunique(),
        }
        payload = {
            "inputs": input_paths,
            "inputs_sha256": before, "producer_sha256": code, "runtime_versions": runtime,
            "counts": counts, "coverage": coverage,
            "baseline_contract": "Steps 20/20b clinical baseline fields refer to the comparator reference episode.",
            "protocol_denominator": "Patients with a clinical-source episode in the protocol. EHR and lab records "
                                    "use extract protocol; selected baselines use the complete patient history.",
        }
        paths = {
            filtered / path.relative_to(filtered_temp): path
            for path in filtered_temp.rglob("*.csv")
        }
        paths.update({analytic / name: analytic_temp / name for name in LAB_OUTPUTS})
        paths.update({qc / name: qc_temp / name for name in QC_PRODUCTS})
        with OutputBatch() as files:
            prepared = {}
            for path, source in paths.items():
                checked_output(root, path)
                category = "QC" if path.is_relative_to(qc) else "datasets"
                prepared[str(path.relative_to(root))] = files.stage(
                    path, category, lambda temporary, src=source: copyfile(src, temporary)
                )
            for path in set(previous.values()) - paths.keys():
                if path.is_file():
                    files.stage_removal(path, "QC" if path.is_relative_to(qc) else "datasets")
            payload["outputs_sha256"] = fingerprint(prepared)
            files.stage(manifest, "QC", lambda path: write_manifest(path, payload))
            if fingerprint(inputs) != before or _code() != code:
                raise ValueError("A frozen BTRIS input or producer changed during comparator preparation")
            files.publish()
    return "EXECUTED", payload
