# Local visit review and adjudication

Run `src/visualize_visit_configuration.py` in the EDA Python environment without arguments. It reads the current canonical visits, episode map, manifest and longitudinal roster, creates a private offline HTML in `outputs/reports/visualize_visit_configuration/`, and writes the local alias crosswalk and registry under `data_raw/visit_review_private/`. The HTML displays the real canonical `patient_id`. Internal patient and row aliases are snapshot-specific. Exported decisions include the real `patient_id`, which the resolver checks against the private registry before using original workbook identifiers. Reports and exports therefore contain real patient identifiers. No existing decisions are prefilled. The report and registry contain sensitive information: keep them local and out of Git.

Select source rows, target rows (for a merge), the actual anchor row, clinical status and a justification. Exclusion preserves rows as nonclinical episodes. A date correction is a separate action; it changes the source date only through the existing ingest correction mechanism. Select all rows that should form a manual episode. Export `visit_review.local.json` from the HTML and place it in `data_raw/`. The JSON can be reimported into the same snapshot. Export before closing the page.

Run `src/resolve_visit_review.py` without arguments. It verifies input hashes, exported real patient IDs, original workbook identity, exact selectors, overlaps and existing corrections, and writes private candidate files:

- `outputs/qc/resolve_visit_review/manual_corrections.local.json`
- `outputs/qc/resolve_visit_review/manual_episode_adjudications.local.json`

Review both locally before activation. Existing corrections are preserved. HTML date decisions target exact original row IDs, original patient/interval/date selectors, source filenames and workbook SHA-256 hashes. Other rows sharing the same patient, interval and date are not implicitly edited. Legacy corrections retain their existing behavior. Changed source workbooks invalidate exact-row corrections. The resolver reads the original standardized workbook rows before 15D chronological relabeling. It does not publish canonical datasets or activate the candidates. If data or active local configuration changes, regenerate the explorer and review again. If correcting a source date separately by hand, do it before generating the review snapshot, or make the correction in the HTML alongside the adjudications.

Activate the reviewed candidates together:

```bash
install -m 600 outputs/qc/resolve_visit_review/manual_corrections.local.json data_raw/manual_corrections.local.json
install -m 600 outputs/qc/resolve_visit_review/manual_episode_adjudications.local.json data_raw/manual_episode_adjudications.local.json
```

The two files are linked by hash. Do not edit one independently after activation. Preserve any previous private configurations locally. `01_ingest.py` already consumes the first file. `08c_build_clinical_episode_map.py` consumes the second via the manual adjudication wrapper. Without the plan, the canonical automatic assignment is unchanged. Manual rows are reserved before automatic grouping, so excluded samples cannot anchor other clinical episodes. Row membership, source dates and identity are verified; manual group IDs are derived from their exact source rows. Long-span manual groups are flagged. The general interval policy and CCGO classification rules are unchanged.

Date corrections require rebuilding the upstream EDA stages, including deduplication. If a selected row disappears or its identity changes, 08c fails safely. Verify row conservation, date provenance, clinical baseline, POP, lab matching and downstream episode keys in an authorized isolated run before replacing production results. Regenerate affected downstream datasets after approval; do not combine old and new episode IDs. The existing sensitivity experiment is not an execution of manual adjudications.

Run `python -m pytest -q tests/test_visit_review.py` for synthetic validation. Never commit the local crosswalk, exported decisions, source corrections, adjudication plan, HTML or patient data.
