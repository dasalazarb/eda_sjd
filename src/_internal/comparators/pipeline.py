"""Execute EDA comparator phases in the EDA Python import context."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import traceback
from typing import Iterator

from common import ROOT, OutputBatch, execution, script_output_dir
from _internal.comparator_inventory import write_report
from . import cohort_registry, ehr_labs, continuation
from _internal.visit_review import fingerprint
from .artifacts import Blocked, checked_output, write_manifest

STEM = "build_comparators"


@contextmanager
def _pipeline_lock(root: Path) -> Iterator[None]:
    path = checked_output(root, root / "outputs/qc" / STEM / ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _registry_payload(path: Path) -> dict:
    """Reuse only the existing pseudonymous Step 12 payload for the HTML."""
    content = path.read_text(encoding="utf-8")
    marker = re.search(r'<script id="payload" type="application/json">(.*?)</script>', content, re.DOTALL)
    if marker is None:
        raise ValueError("Verified Step 12 report has no inventory payload")
    return json.loads(marker.group(1))


def run(eda_root: Path, obj1_root: Path) -> int:
    """Run all six phases and publish their global status in OBJ1."""
    eda_root, obj1_root = eda_root.resolve(), obj1_root.resolve()
    if eda_root == obj1_root:
        raise ValueError("This entrypoint expects the separate EDA and OBJ1 checkouts")
    log_root = obj1_root / "outputs/logs"
    qc_path = checked_output(obj1_root, script_output_dir(obj1_root / "outputs/qc", STEM) / "validation.json")
    html_path = checked_output(obj1_root, script_output_dir(obj1_root / "outputs/reports", STEM) / "comparator_inventory.html")
    checked_output(obj1_root, script_output_dir(log_root, STEM) / "execution.log")
    stages: dict[str, dict] = {
        "cohort_registry": {"status": "BLOCKED", "reason": "Registry validation has not run."},
        "ehr_labs": {"status": "BLOCKED", "reason": "Requires a verified cohort registry."},
        **{phase: {"status": "BLOCKED", "reason": "Requires successful preceding phases."}
           for phase in continuation.PHASES},
    }
    paths = {
        "eda": str(eda_root), "obj1": str(obj1_root), "validation": str(qc_path), "report": str(html_path),
    }
    status = "SUCCESS"
    current = "cohort_registry"
    html_data = {"inventory": [], "patients": [], "protocols": ["All", "11D", "15D", "Unknown"]}
    ehr_quality = {}
    try:
        with execution(STEM, mode="COMPARATOR_PIPELINE", log_root=log_root) as summary:
            with _pipeline_lock(eda_root), _pipeline_lock(obj1_root):
                protected = continuation.protected_paths(eda_root, obj1_root)
                before = fingerprint(protected)
                try:
                    action, registry = cohort_registry.run_or_reuse(eda_root, obj1_root)
                    products = cohort_registry.destinations(eda_root)
                    html_data = _registry_payload(products["html"])
                    stages[current] = {"status": action, "counts": registry["counts"],
                                       "manifest": str(products["validation"]),
                                       "warnings": registry["warnings"]}
                    for warning in registry["warnings"]:
                        summary.logger.warning("%s", warning)
                    current = "ehr_labs"
                    action, manifest = ehr_labs.run_or_reuse(eda_root, summary)
                    filtered, analytic, qc = ehr_labs._paths(eda_root)
                    stages[current] = {
                        "status": action, "counts": manifest["counts"], "manifest": str(qc / ehr_labs.MANIFEST),
                        "filtered_extracts": str(filtered), "datasets": str(analytic),
                    }
                    ehr_quality = continuation.verified_eda(eda_root, registry, manifest)
                    if not manifest["counts"]["with_ehr_records"]:
                        summary.logger.warning("Authorized extracts contain zero retained comparator EHR records.")
                    for current in continuation.PHASES:
                        stages[current] = continuation.run_phase(eda_root, obj1_root, current, before, summary.logger)
                        for warning in stages[current].get("warnings", []):
                            summary.logger.warning("%s: %s", current, warning)
                        for category, count in stages[current].get("runtime_warnings", {}).items():
                            summary.logger.warning("%s: %s warnings of type %s", current, count, category)
                        if stages[current]["status"] in {"BLOCKED", "FAILED"}:
                            status = "FAILED"
                            summary.logger.warning("%s %s: %s", current, stages[current]["status"],
                                                   stages[current].get("reason", "No valid publication"))
                            break
                except (Blocked, FileNotFoundError) as error:
                    status = "FAILED"
                    stages[current] = {"status": "BLOCKED", "reason": str(error)}
                    summary.logger.warning("%s blocked: %s", current, error)
                except Exception as error:
                    status = "FAILED"
                    locations = " > ".join(
                        f"{Path(frame.filename).name}:{frame.lineno} ({frame.name})"
                        for frame in traceback.extract_tb(error.__traceback__)
                    )
                    stages[current] = {"status": "FAILED", "reason": f"{type(error).__name__}: {locations}"}
                    summary.logger.error("%s failed: %s", current, stages[current]["reason"])
                after = fingerprint(protected)
                if before != after:
                    status = "FAILED"
                    stages["downstream_validation"] = {
                        "status": "FAILED", "reason": "Protected SjD artifacts changed during the attempt.",
                    }
                    summary.logger.error("Protected SjD artifacts changed during the attempt.")
                if status != "FAILED" and summary.warnings:
                    status = "WARNING"
                coverage = ehr_quality.pop("coverage", []) + continuation.coverage_payload(obj1_root, stages)
                summary.counts.clear()
                summary.counts.update(stages["ehr_labs"].get("counts", {}))
                if not summary.counts:
                    summary.counts.update(stages["cohort_registry"].get("counts", {}).get("selection_status", {}))
                summary.counts.update(stages["downstream_validation"].get("counts", {}))
                summary.results = {
                    "phases": {phase: stage["status"] for phase, stage in stages.items()},
                    "phases_implemented": len(stages), "phases_total": len(stages), "roots_and_products": paths,
                }
                payload = {
                    "status": status, "phases_implemented": len(stages), "phases_total": len(stages),
                    "phases": stages, "paths": paths, "ehr_quality": ehr_quality,
                    "canonical_sjd_sha256_before": before, "canonical_sjd_sha256_after": after,
                    "warnings": dict(summary.warnings),
                }
                html_data.update(pipeline=payload, ehr_coverage=coverage)
                with OutputBatch() as files:
                    files.stage(html_path, "reports", lambda path: write_report(path, html_data, consolidated=True))
                    files.stage(qc_path, "QC", lambda path: write_manifest(path, payload))
                    files.publish()
                if status == "FAILED":
                    raise Blocked(f"Comparator pipeline stopped at {current}")
    except Blocked:
        return 2
    return 0


def main() -> int:
    """Receive the owning OBJ1 root from the user-facing entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obj1-root", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    return run(ROOT, args.obj1_root)


if __name__ == "__main__":
    raise SystemExit(main())
