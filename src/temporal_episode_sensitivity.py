#!/usr/bin/env python3
"""Compare seven episode reconstructions with the canonical input snapshot.

Run from EDA's Python environment without arguments. OBJ1_SJD_ROOT defaults to
the sibling obj1_sjd checkout, and OBJ1_SJD_PYTHON can select its interpreter.
Individual audits stay in private QC files. Set TEMPORAL_EPISODE_PSEUDONYM_KEY
to a local approved HMAC key file if audit tokens need to persist across runs.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import resource
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
import pyarrow.parquet as pq

from common import ROOT, OutputBatch, execution, script_output_dir, write_frame
from common import FIGURES_DIR, LOGS_DIR, QC_DIR, REPORTS_DIR, TABLES_DIR
from _internal.temporal_episode_sensitivity.metrics import (
    assignment_crosswalk, baseline_comparison, evaluate, fixed_catalog,
)
from _internal.temporal_episode_sensitivity.pipeline import (
    ClinicalPipeline, KEY, LaboratoryPipeline, SPINE_PATH, VISITS_PATH, WINDOWS,
    compare_frames, reference_paths,
)

STEM = Path(__file__).stem
SCENARIOS = (("current", None), *((f"window_{days:03d}d", days) for days in WINDOWS))
OUTPUTS = {
    category: script_output_dir(path, __file__) for category, path in (
        ("tables", TABLES_DIR), ("QC", QC_DIR), ("figures", FIGURES_DIR),
        ("reports", REPORTS_DIR), ("logs", LOGS_DIR),
    )
}
REQUIRED_REFERENCE = {"row_map", "manifest", "collapse", "final", "essdai_log", "sjd_spine"}
BRIDGE = Path(__file__).resolve().parent / "_internal" / STEM / "obj1.py"


class ExperimentError(RuntimeError):
    """Indicate a failure that prevents publication of a complete experiment."""


def _hashes(paths: dict[str, Path]) -> dict[str, str | None]:
    snapshot = {}
    for name, path in paths.items():
        if path.is_file():
            with path.open("rb") as handle:
                snapshot[name] = file_digest(handle, "sha256").hexdigest()
        else:
            snapshot[name] = None
    return snapshot


def _revision(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _obj1(command: str, directory: Path, root: Path) -> None:
    local = root / ".venv" / "bin" / "python"
    executable = os.environ.get("OBJ1_SJD_PYTHON", str(local if local.is_file() else Path(sys.executable)))
    environment = {**os.environ, "PYTHONPATH": str(root), "PYTHONNOUSERSITE": "1",
                   "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [executable, str(BRIDGE), command, str(directory)], cwd=root, env=environment,
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        # Only accept the bridge's deliberately sanitized diagnostic, never raw stderr.
        diagnostic = next((line for line in result.stderr.splitlines()
                           if re.fullmatch(r"OBJ1_DIAGNOSTIC: [A-Za-z0-9_.: <>-]+", line)), "")
        detail = f" | {diagnostic}" if diagnostic else ""
        raise ExperimentError(f"Falló el proceso aislado de OBJ1 en {command} (salida {result.returncode}){detail}")


def _tag(frame: pd.DataFrame, scenario: str) -> pd.DataFrame:
    return frame.assign(scenario=scenario).loc[:, ["scenario", *frame.columns]]


def _reference_problems(qc: dict, snapshot: dict) -> list[str]:
    differences = [
        f"{key}={value}" for key, value in qc.items()
        if key.startswith("reference_") and not key.endswith("_missing") and value
    ]
    differences.extend(f"falta {key}" for key in sorted(REQUIRED_REFERENCE) if snapshot.get(key) is None)
    return differences


def _coverage_deltas(tables: dict[str, pd.DataFrame], comparable: bool) -> None:
    for table, keys in (
        ("variable_coverage", ["scope", "variable"]),
        ("modality_coverage", ["scope", "measure"]),
        ("lab_coverage", ["scope", "analyte", "method"]),
    ):
        if table not in tables or tables[table].empty:
            continue
        frame = tables[table]
        reference = frame.loc[frame["scenario"].eq("current"), keys + ["pct"]].rename(columns={"pct": "current_pct"})
        joined = frame.merge(reference, on=keys, how="left", validate="many_to_one")
        joined["delta_pp"] = joined["pct"] - joined["current_pct"] if comparable else float("nan")
        tables[table] = joined


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _protect_outputs() -> None:
    for directory in OUTPUTS.values():
        if directory.resolve() != directory:
            raise ExperimentError("La salida experimental contiene una ruta redirigida")
        if directory.exists() and any(path.is_symlink() for path in directory.iterdir()):
            raise ExperimentError("La salida experimental contiene un enlace simbólico")


def _publish(
    state: str, tables: dict[str, pd.DataFrame], qc: dict[str, pd.DataFrame], metadata: dict,
) -> None:
    from _internal.temporal_episode_sensitivity import reporting

    alerts = metadata["warnings"]
    previous_complete = OUTPUTS["QC"] / "execution_summary.json"
    previous_status = json.loads(previous_complete.read_text())["status"] if previous_complete.is_file() else None
    attempt_only = state == "FAILED" and previous_status in {"SUCCESS", "WARNING"}
    with OutputBatch() as batch:
        prefix = "latest_attempt_" if attempt_only else ""
        batch.stage(OUTPUTS["QC"] / f"{prefix}execution_summary.json", "QC",
                    lambda path: _write_json(path, metadata))
        batch.stage(OUTPUTS["logs"] / f"{prefix}execution_summary.txt", "logs",
                    lambda path: path.write_text(reporting.short_text(tables, state, alerts), encoding="utf-8"))
        for name, frame in qc.items():
            if attempt_only and name != "scenario_qc":
                continue
            suffix = ".parquet" if name == "assignment_changes" else ".csv"
            destination = OUTPUTS["QC"] / f"{prefix}{name}{suffix}"
            if name == "temporal_review_queue" and frame.empty and not destination.exists():
                continue
            if name == "scenario_qc":
                write_frame(frame, destination, batch=batch)
            else:
                def private_write(path: Path, data: pd.DataFrame = frame, ext: str = suffix) -> None:
                    path.touch(mode=0o600)
                    if ext == ".parquet":
                        data.to_parquet(path, index=False)
                    else:
                        data.to_csv(path, index=False)
                if destination.exists() and destination.stat().st_mode & 0o077:
                    raise ExperimentError("Un archivo QC individual existente tiene permisos más amplios que 0600")
                batch.stage(destination, "QC", private_write)
        if not attempt_only:
            for name, frame in tables.items():
                write_frame(frame, OUTPUTS["tables"] / f"{name}.csv", "tables", batch=batch)
            figures = {}
            if {"modality_coverage", "temporal_alignment", "population_baseline_summary"}.issubset(tables):
                for figure in reporting.figure_paths():
                    figures[figure] = batch.stage(
                        OUTPUTS["figures"] / f"{figure}.png", "figures",
                        lambda path, key=figure: reporting.draw(key, path, tables),
                    )
            report_tables = {**tables, "scenario_qc": qc["scenario_qc"]}
            batch.stage(OUTPUTS["reports"] / f"{STEM}.html", "reports",
                        lambda path: reporting.write_html(path, report_tables, state, alerts, figures))
        batch.publish()


def run(work: Path, monitor) -> str:
    """Run all seven conditions sequentially and publish their coherent results."""
    started, start_clock = datetime.now(timezone.utc), perf_counter()
    obj_root = Path(os.environ.get("OBJ1_SJD_ROOT", ROOT.with_name("obj1_sjd"))).expanduser().resolve()
    paths = reference_paths()
    snapshot = _hashes(paths)
    data: defaultdict = defaultdict(list)
    diagnostics: defaultdict = defaultdict(list)
    scenario_rows, checks, alerts = [], [], []
    original_baseline = None
    comparable = False
    failures, lab_block = False, ""
    stages: dict[str, str] = {}

    missing = [name for name in ("visits", "sjd_spine") if not snapshot[name]]
    if missing:
        prerequisite = "Faltan entradas canónicas de EDA: " + ", ".join(missing)
    elif not obj_root.is_dir():
        prerequisite = "Falta el checkout de OBJ1 definido por OBJ1_SJD_ROOT"
    else:
        prerequisite = ""
        try:
            raw = pd.read_parquet(VISITS_PATH)
            clinical = ClinicalPipeline(raw)
            pd.read_parquet(SPINE_PATH).to_parquet(work / "reference.parquet", index=False)
            clinical.source[["patient_id", "row_id_raw"]].to_parquet(work / "identifiers.parquet", index=False)
            _obj1("describe", work, obj_root)
            obj_paths = {key: Path(path) for key, path in json.loads((work / "obj1_paths.json").read_text()).items()}
            paths.update(obj_paths)
            snapshot.update(_hashes(obj_paths))
            if not snapshot["longitudinal_ids"]:
                raise ExperimentError("Falta el padrón longitudinal canónico de OBJ1")
            _obj1("setup", work, obj_root)
            population = pd.Index(
                pd.read_parquet(work / "population.parquet")["patient_id"].drop_duplicates(), name="patient_id",
            )
            roster = pd.read_parquet(work / "roster.parquet")
            if population.empty:
                raise ExperimentError("El padrón y el spine SjD no comparten pacientes según OBJ1")
            monitor.logger.info("Preflight OBJ1: spine, POP y PROs sin laboratorios")
            with TemporaryDirectory(prefix="obj1-preflight-", dir=work) as location:
                preflight = Path(location)
                reference = pd.read_parquet(work / "reference.parquet")
                reference.loc[reference["patient_id"].isin(population)].to_parquet(
                    preflight / "fixed_spine.parquet", index=False,
                )
                _obj1("scenario", preflight, obj_root)
            monitor.logger.info("Preflight OBJ1: PASS")
            tokens = pd.read_parquet(work / "tokens.parquet")
            reference_map = pd.read_parquet(paths["row_map"]) if snapshot["row_map"] else None
            catalog_path = paths["final"] if snapshot["final"] else SPINE_PATH
            catalog, excluded = fixed_catalog(pq.read_schema(catalog_path).names)
            if not catalog:
                raise ExperimentError("El esquema canónico carece de variables analíticas identificables")
            if not snapshot.get("obj1_codebook"):
                alerts.append("Falta el codebook de OBJ1. POP usa las columnas definidas en su contrato.")
            try:
                lab = LaboratoryPipeline()
                analytes = lab.catalog
                if any(lab.reference_qc.values()):
                    lab_block = "La publicación 20 no verifica el snapshot de los inputs BTRIS armonizados."
            except Exception as error:
                lab, analytes = None, ()
                lab_block = f"Laboratorios no evaluables. Faltan inputs armonizados o falló su validación ({type(error).__name__})."
            if lab_block:
                alerts.append(lab_block)
            monitor.logger.info("Preparación lista: pacientes longitudinales=%d; filas EDA=%d; variables=%d",
                                len(population), len(raw), len(catalog))
        except Exception as error:
            prerequisite = str(error) if isinstance(error, ExperimentError) else f"Falló la preparación ({type(error).__name__})"

    if prerequisite:
        alerts.append(prerequisite)
    for name, window in SCENARIOS:
        tick = perf_counter()
        row = {"scenario": name, "window_days": window, "status": "FAILED", "lab_status": "not_evaluable"}
        scenario_rows.append(row)
        if prerequisite:
            checks.append({"scenario": name, "check": "prerequisites", "status": "FAILED", "value": prerequisite})
            failures = True
            continue
        monitor.logger.info("%s | reconstrucción clínica", name)
        stage = "08c–11"
        stage_qc = {}
        try:
            with TemporaryDirectory(prefix=f"{name}-", dir=work) as temp:
                scenario_work = Path(temp)
                episodes = clinical.run(window, scenario_work, check_reference=window is None)
                stage_qc.update(episodes.qc)
                fixed = episodes.spine.loc[episodes.spine["patient_id"].isin(population)].copy()
                fixed.to_parquet(scenario_work / "fixed_spine.parquet", index=False)
                stage = "20/20b"
                lab_error = lab_block
                if lab is not None:
                    stage_qc.update(lab.reference_qc)
                if lab is not None and not lab_error and not fixed.empty:
                    try:
                        monitor.logger.info("%s | reasociación y baseline BTRIS", name)
                        stage_qc.update(lab.run(fixed, scenario_work, check_reference=window is None))
                    except Exception as error:
                        lab_error = f"Falló 20/20b ({type(error).__name__})."
                        (scenario_work / "matched_labs.parquet").unlink(missing_ok=True)
                elif not lab_error:
                    lab_error = "No hay episodios fechados para el matching BTRIS."
                stage = "OBJ1 00/POP/serología"
                _obj1("scenario", scenario_work, obj_root)
                obj_qc = json.loads((scenario_work / "obj1_qc.json").read_text())
                if "lab_selection_error" in obj_qc:
                    lab_error = f"Falló selección de serología OBJ1 ({obj_qc['lab_selection_error']})."
                    if obj_qc.get("lab_selection_trace"):
                        lab_error += " " + obj_qc["lab_selection_trace"]
                stage_qc.update(obj_qc)
                labs_path = scenario_work / "selected_labs.parquet"
                labs = pd.read_parquet(labs_path) if labs_path.is_file() and not lab_error else None
                feature_path = scenario_work / "baseline_features.parquet"
                features = pd.read_parquet(feature_path) if feature_path.is_file() and not lab_error else None
                if labs is not None:
                    row["lab_status"] = "evaluated"
                else:
                    alerts.append(f"{name}: {lab_error or 'no se produjo la selección BTRIS'}.")
                pop = pd.read_parquet(scenario_work / "pop.parquet")
                if window is None:
                    reference_clinical = pd.read_parquet(work / "reference_clinical.parquet")
                    if snapshot.get("obj1_spine"):
                        fields = KEY + ["clinical_anchor_date", "clinical_baseline_date", "is_clinical_baseline",
                                        "clinical_visit_number", "time_since_clinical_baseline_days"]
                        published = pd.read_parquet(obj_paths["obj1_spine"])
                        stage_qc.update(compare_frames("obj1_spine", reference_clinical[fields], published[fields], KEY))
                    else:
                        alerts.append("Falta el spine publicado de OBJ1. La población se obtuvo con Step 00 sobre el spine SjD canónico de EDA.")
                    if snapshot.get("obj1_pop"):
                        fields = KEY + ["pop_status", "pop_status_detailed", "pop_baseline_episode_id"]
                        published = pd.read_parquet(obj_paths["obj1_pop"])
                        stage_qc.update(compare_frames("obj1_pop", pop[fields], published[fields], KEY))
                    reference_differences = _reference_problems(episodes.qc, snapshot)
                    comparable = not reference_differences
                    obj_differences = [str(k) for k, v in stage_qc.items() if k.startswith(("reference_obj1_spine", "reference_obj1_pop")) and v]
                    if obj_differences:
                        alerts.append("Las publicaciones OBJ1 difieren del spine/POP derivados del snapshot EDA: " + ", ".join(obj_differences))
                    if reference_differences:
                        alerts.append("La referencia vigente difiere del snapshot EDA publicado: " + ", ".join(reference_differences))
                stage = "métricas y procedencia"
                provenance_columns = ["row_id_raw"] + [column for column in catalog if column in raw]
                tables, baseline, results = evaluate(
                    episodes, pop, population, roster, raw[provenance_columns], catalog, analytes, labs, features,
                )
                baseline_metrics = {}
                if window is None:
                    original_baseline = baseline
                    reference_map = episodes.row_map if reference_map is None or comparable else reference_map
                if reference_map is not None:
                    crosswalk, review, assignment_metrics = assignment_crosswalk(reference_map, episodes, tokens)
                    diagnostics["assignment_changes"].append(_tag(crosswalk, name))
                    diagnostics["temporal_review_queue"].append(_tag(review, name))
                    stage_qc.update(assignment_metrics)
                    rules = crosswalk.groupby(["assignment_rule", "merge_stage", "review_reason"], dropna=False).size().reset_index(name="n")
                    tables["assignment_rule_summary"] = rules
                if original_baseline is not None and comparable:
                    audit, transitions, baseline_metrics = baseline_comparison(original_baseline, baseline, tokens)
                    diagnostics["baseline_changes"].append(_tag(audit, name))
                    tables["baseline_pop_crosswalk"] = transitions
                row.update(results, **baseline_metrics)
                row["status"] = "FAILED" if window is None and not comparable else (
                    "SUCCESS" if labs is not None else "WARNING"
                )
                failures |= row["status"] == "FAILED"
                for table_name, table in tables.items():
                    data[table_name].append(_tag(table, name))
        except Exception as error:
            failures = True
            row["status"] = "FAILED"
            stages[name] = stage
            detail = str(error) if isinstance(error, ExperimentError) else type(error).__name__
            alerts.append(f"{name}: falló {stage} ({detail}).")
            monitor.logger.error("%s | %s | %s", name, stage, detail)
        row["duration_seconds"] = round(perf_counter() - tick, 3)
        checks.extend({"scenario": name, "check": key, "value": value, "status": row["status"]}
                      for key, value in stage_qc.items())
        checks.append({"scenario": name, "check": "scenario", "value": stages.get(name, "completed"),
                       "status": row["status"]})
        monitor.logger.info("%s | %s | laboratorios %s | %.1f s",
                            name, row["status"], row["lab_status"], row["duration_seconds"])

    # Include inputs created or removed during the run in the integrity check.
    after = _hashes({**reference_paths(), **paths})
    changed = sorted(key for key in set(after) | set(snapshot) if snapshot.get(key) != after.get(key))
    if changed:
        raise ExperimentError("Cambió el snapshot canónico durante la prueba: " + ", ".join(changed))
    checks.append({"scenario": "all", "check": "canonical_hashes_unchanged", "status": "PASS", "value": len(after)})
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in data.items() if frames}
    tables["scenario_summary"] = pd.DataFrame(scenario_rows)
    _coverage_deltas(tables, comparable)
    qc = {name: pd.concat(frames, ignore_index=True) for name, frames in diagnostics.items() if frames}
    qc["scenario_qc"] = pd.DataFrame(checks)
    state = "FAILED" if failures else "WARNING" if alerts else "SUCCESS"
    end = datetime.now(timezone.utc)
    resources = {
        "elapsed_seconds_before_publication": round(perf_counter() - start_clock, 3),
        "cpu_process_seconds": round(sum(resource.getrusage(resource.RUSAGE_SELF)[:2]), 3),
        "cpu_child_seconds": round(sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]), 3),
        "peak_ram_process_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_ram_child_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "cpus_in_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "gpu": None,
    }
    metadata = {
        "status": state, "started_utc": started.isoformat(), "aggregation_finished_utc": end.isoformat(),
        "snapshot_sha256": snapshot, "canonical_hashes_unchanged": True,
        "eda_revision": _revision(ROOT), "obj1_revision": _revision(obj_root) if obj_root.is_dir() else None,
        "windows_days": WINDOWS, "current_comparable": comparable,
        "coobservation_days": WINDOWS[:4], "resources": resources, "warnings": list(dict.fromkeys(alerts)),
        "scenarios": json.loads(tables["scenario_summary"].to_json(orient="records")),
        "outputs": {name: str(path) for name, path in OUTPUTS.items()},
        "audit_ids": ("HMAC SHA-256 con clave local configurada" if os.environ.get("TEMPORAL_EPISODE_PSEUDONYM_KEY")
                      else "HMAC SHA-256 con clave efímera por ejecución"),

    }
    if not prerequisite:
        metadata.update({"analytic_catalog": catalog, "excluded_columns": excluded,
                         "lab_analytes": analytes, "roster_qc": json.loads((work / "roster_qc.json").read_text())})
        monitor.counts.update(patients=len(population), variables=len(catalog), records=len(raw),
                              visits=sum(row.get("visits", 0) for row in scenario_rows))
    for alert in metadata["warnings"]:
        monitor.logger.warning("%s", alert)
    _publish(state, tables, qc, metadata)
    monitor.results.update(status=state, comparable_current=comparable, canonical_hashes_unchanged=True)
    return state


def main() -> int:
    """Run the experiment with the repository's default snapshot paths."""
    try:
        _protect_outputs()
        with TemporaryDirectory(prefix=f"{STEM}-") as location:
            os.environ.setdefault("MPLCONFIGDIR", str(Path(location) / "matplotlib"))
            with execution(__file__, mode="SENSITIVITY") as monitor:
                if run(Path(location), monitor) == "FAILED":
                    raise ExperimentError("La ejecución quedó incompleta. Consulta el resumen experimental.")
    except ExperimentError as error:
        print(error, file=sys.stderr)
        return 1
    except Exception as error:
        print(f"Falló la sensibilidad temporal ({type(error).__name__}). Consulta execution.log.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
