from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import resource
import stat
import sys
import traceback
import warnings
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data_raw"
INTERMEDIATE_DIR = ROOT / "data_intermediate"
ANALYTIC_DIR = ROOT / "data_analytic"
OUTPUTS_DIR = ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
QC_DIR = OUTPUTS_DIR / "qc"
REPORTS_DIR = OUTPUTS_DIR / "reports"
LOGS_DIR = OUTPUTS_DIR / "logs"

MISSING_TOKENS = {"", " ", "NA", "N/A", "NULL", "NONE", "NAN", "NaN", "na", "n/a"}


def script_output_dir(category_dir: Path, script_file: str | Path) -> Path:
    """Return the output directory owned by a producer."""
    return category_dir / Path(script_file).stem


EPISODE_CONFLICT_PATH = (
    script_output_dir(QC_DIR, "09c_clinical_episode_collapse")
    / "09c_episode_variable_conflicts.csv"
)
BASELINE_COMPARISON_PATH = (
    script_output_dir(QC_DIR, "10_clinical_baseline_qc")
    / "10_clinical_baseline_comparison.csv"
)


def setup_logger(name: str, *, log_root: Path = LOGS_DIR) -> logging.Logger:
    log_path = script_output_dir(log_root, name) / "execution.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    try:
        fcntl.flock(fh.stream.fileno(), fcntl.LOCK_EX)
        fh.stream.truncate(0)
    except BaseException:
        fh.close()
        raise
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


class ExecutionSummary(logging.Filter):
    """Record aggregate metrics and files produced by one attempt."""

    def __init__(self, logger: logging.Logger, mode: str) -> None:
        super().__init__()
        self.logger = logger
        self.mode = mode
        self.counts: dict[str, int] = {}
        self.results: dict[str, object] = {}
        self.outputs: dict[Path, tuple[str, str]] = {}
        self.warnings: Counter[str] = Counter()

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno == logging.WARNING:
            self.warnings[record.getMessage()] += 1
        return True

    def finish(
        self, started: datetime, elapsed: float, cpu: float, failed: bool,
    ) -> None:
        logger = self.logger
        logger.info("Script: %s", logger.name)
        logger.info("Mode: %s", self.mode)
        logger.info("Started: %s", started.isoformat(timespec="seconds"))
        logger.info("Finished: %s", datetime.now().astimezone().isoformat(timespec="seconds"))
        logger.info("Duration: %.3f s", elapsed)
        allocation = {
            key: os.environ[key]
            for key in ("SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_GPUS")
            if os.environ.get(key)
        }
        logger.info("Resources allocated: %s", allocation or "N/A")
        logger.info("CPU consumption: %.3f CPU s (process only)", cpu)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_mib = rss / (1024**2 if sys.platform == "darwin" else 1024)
        logger.info("Peak RAM: %.2f MiB (process only)", rss_mib)
        logger.info("GPU consumption: N/A")
        logger.info(
            "Patients / visits / episodes / variables / records: %s", self.counts or "N/A"
        )
        logger.info("Results: %s", self.results or "N/A")
        published = Counter(
            category for category, state in self.outputs.values() if state == "published"
        )
        logger.info(
            "Datasets / tables / figures / reports / QC: %s",
            {category: published[category] for category in ("datasets", "tables", "figures", "reports", "QC")},
        )
        logger.info("Output paths:")
        for path, (category, state) in self.outputs.items():
            logger.info("  [%s; %s] %s", state, category, path)
        logger.info("Warnings: %d %s", self.warnings.total(), dict(self.warnings))
        status = "FAILED" if failed else ("WARNING" if self.warnings else "SUCCESS")
        logger.info("Status: %s", status)


_CURRENT_EXECUTION: ContextVar[ExecutionSummary | None] = ContextVar(
    "current_execution", default=None,
)


@contextmanager
def execution(
    script_file: str | Path, *, mode: str | None = None, log_root: Path = LOGS_DIR,
) -> Iterator[ExecutionSummary]:
    """Log an attempt and preserve its exit status."""
    started = datetime.now().astimezone()
    wall_start, cpu_start = perf_counter(), process_time()
    mode = mode or ("DEFAULT" if len(sys.argv) == 1 else "CLI")
    summary = ExecutionSummary(setup_logger(Path(script_file).stem, log_root=log_root), mode)
    logger = summary.logger
    logger.addFilter(summary)
    token = _CURRENT_EXECUTION.set(summary)
    failed = False
    record_output(script_output_dir(log_root, script_file) / "execution.log", "logs")

    with warnings.catch_warnings():
        show_warning = warnings.showwarning

        def count_warning(message, category, filename, lineno, file=None, line=None):
            summary.warnings[category.__name__] += 1
            show_warning(message, category, filename, lineno, file=file, line=line)

        warnings.showwarning = count_warning
        try:
            yield summary
        except BaseException as error:
            failed = True
            # Traceback locations are useful in a shared log. Exception values may
            # contain identifiers or raw field values, so leave them out of the log.
            locations = "".join(traceback.format_tb(error.__traceback__))
            logger.error("%s%s", locations, type(error).__name__)
            raise
        finally:
            _CURRENT_EXECUTION.reset(token)
            logger.removeFilter(summary)
            try:
                summary.finish(started, perf_counter() - wall_start, process_time() - cpu_start, failed)
            finally:
                for handler in logger.handlers[:]:
                    logger.removeHandler(handler)
                    handler.close()


def record_output(path: Path, category: str, state: str = "published") -> None:
    """Register a prepared or written file in the current attempt."""
    summary = _CURRENT_EXECUTION.get()
    if summary is not None:
        summary.outputs[path.absolute()] = (category, state)


class OutputBatch:
    """Prepare related files locally, then replace them with rollback on errors."""

    def __init__(self) -> None:
        self._prepared: dict[Path, tuple[Path | None, str]] = {}

    def __enter__(self) -> OutputBatch:
        return self

    def __exit__(self, *exc: object) -> None:
        for temporary, _ in self._prepared.values():
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def stage(
        self, path: Path, category: str, write: Callable[[Path], object],
    ) -> Path:
        """Serialize a file beside its destination before any replacement."""
        path = path.parent.resolve() / path.name
        if path in self._prepared:
            raise ValueError(f"Repeated output destination: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.stem}.{uuid4().hex}.tmp{path.suffix}")
        try:
            write(temporary)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        self._prepared[path] = (temporary, category)
        record_output(path, category, "prepared")
        return temporary

    def stage_removal(self, path: Path, category: str) -> None:
        """Remove a retired output in the same batch as its replacements."""
        path = path.parent.resolve() / path.name
        if path in self._prepared:
            raise ValueError(f"Repeated output destination: {path}")
        self._prepared[path] = (None, category)
        record_output(path, category, "prepared removal")

    def publish(self) -> None:
        """Hold directory locks across backup, replacement, and any rollback."""
        with ExitStack() as stack:
            for directory in sorted({path.parent for path in self._prepared}):
                descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                stack.callback(os.close, descriptor)
                fcntl.flock(descriptor, fcntl.LOCK_EX)
            backups: dict[Path, Path] = {}
            replaced: list[Path] = []
            preserve: set[Path] = set()
            try:
                for path in self._prepared:
                    if path.exists() or path.is_symlink():
                        backup = path.with_name(f".{path.name}.{uuid4().hex}.backup")
                        os.link(path, backup, follow_symlinks=False)
                        backups[path] = backup
                for path, (temporary, _) in self._prepared.items():
                    if temporary is None:
                        path.unlink(missing_ok=True)
                    else:
                        if path in backups and not path.is_symlink():
                            temporary.chmod(stat.S_IMODE(path.stat().st_mode))
                        os.replace(temporary, path)
                    replaced.append(path)
            except BaseException as error:
                for path in reversed(replaced):
                    backup = backups.get(path)
                    try:
                        if backup is None:
                            path.unlink()
                        else:
                            os.replace(backup, path)
                    except OSError:
                        if backup is not None:
                            preserve.add(backup)
                        if hasattr(error, "add_note"):
                            error.add_note(f"Rollback failed for {path}; backup: {backup}")
                        else:
                            logging.getLogger(__name__).error("Rollback failed for %s; backup: %s", path, backup)
                        record_output(path, self._prepared[path][1], "rollback failed")
                raise
            finally:
                for backup in backups.values():
                    if backup not in preserve:
                        backup.unlink(missing_ok=True)
        for path, (temporary, category) in self._prepared.items():
            record_output(path, category, "removed" if temporary is None else "published")


def write_output(
    path: Path, category: str, write: Callable[[Path], object],
    *, batch: OutputBatch | None = None,
) -> Path:
    """Write one file, or prepare it as part of a related group."""
    if batch is not None:
        return batch.stage(path, category, write)
    with OutputBatch() as files:
        files.stage(path, category, write)
        files.publish()
    return path


def write_frame(
    frame: pd.DataFrame, path: Path, category: str = "QC",
    *, format: str = "csv", batch: OutputBatch | None = None,
) -> Path:
    """Serialize an existing DataFrame and track the resulting file."""
    write = {"csv": frame.to_csv, "parquet": frame.to_parquet, "xlsx": frame.to_excel}[format]
    return write_output(path, category, lambda temporary: write(temporary, index=False), batch=batch)


def _make_unique_columns(columns: pd.Index) -> pd.Index:
    seen: dict[str, int] = {}
    unique: list[str] = []

    for col in columns.astype(str):
        n = seen.get(col, 0)
        if n == 0:
            unique.append(col)
        else:
            unique.append(f"{col}__dup{n}")
        seen[col] = n + 1

    return pd.Index(unique)


def build_group_prefixed_columns(group_row: pd.Series, variable_row: pd.Series) -> pd.Index:
    group_filled = group_row.ffill()
    out: list[str] = []

    for i, (group, variable) in enumerate(zip(group_filled, variable_row), start=1):
        group_txt = "uncategorized" if pd.isna(group) else str(group).strip()
        variable_txt = "" if pd.isna(variable) else str(variable).strip()

        if not variable_txt:
            variable_txt = f"unnamed_col_{i}"

        out.append(f"{group_txt}__{variable_txt}")

    return pd.Index(out)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    def _normalize_column_name(col: object) -> str:
        raw = str(col).strip()
        if "__" not in raw:
            return raw

        category, variable = raw.split("__", 1)
        normalized_category = re.sub(r"\s+", " ", category.strip()).lower().replace(" ", "_")
        normalized_variable = variable.lower()
        return f"{normalized_category}__{normalized_variable}"

    cols = pd.Index([_normalize_column_name(col) for col in df.columns])
    out = df.copy()
    out.columns = _make_unique_columns(cols)
    return out


def replace_empty_with_nan(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_object_dtype(out[col]):
            out[col] = out[col].astype(str).str.strip()
            out[col] = out[col].replace(list(MISSING_TOKENS), np.nan)
    return out


def parse_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    def _resolve_column_name(base_col: str) -> str | None:
        if base_col in out.columns:
            return base_col
        candidates = [c for c in out.columns if str(c).endswith(f"__{base_col}")]
        if not candidates:
            return None
        non_dup = [c for c in candidates if "__dup" not in str(c)]
        return non_dup[0] if non_dup else candidates[0]

    visit_date_col = _resolve_column_name("visit_date")
    time_col = _resolve_column_name("time_24_hour")

    if visit_date_col:
        out["visit_date"] = pd.to_datetime(out[visit_date_col], errors="coerce")

    if time_col:
        t = pd.to_datetime(out[time_col], errors="coerce", format="mixed")
        out["time_24_hour"] = t.dt.strftime("%H:%M:%S")
        out.loc[t.isna(), "time_24_hour"] = np.nan

    if {"visit_date", "time_24_hour"}.issubset(out.columns):
        dt = out["visit_date"].dt.strftime("%Y-%m-%d") + " " + out["time_24_hour"].fillna("00:00:00")
        out["visit_datetime"] = pd.to_datetime(dt, errors="coerce")
    elif "visit_date" in out.columns:
        out["visit_datetime"] = out["visit_date"]
    else:
        out["visit_datetime"] = pd.NaT

    return out


def save_parquet_and_csv(df: pd.DataFrame, base_path: Path, logger: logging.Logger) -> None:
    category = "QC" if base_path.is_relative_to(QC_DIR) else "datasets"
    with OutputBatch() as files:
        write_frame(df, base_path.with_suffix(".parquet"), category, format="parquet", batch=files)
        write_frame(df, base_path.with_suffix(".csv"), category, batch=files)
        files.publish()
    logger.info("Saved %s.{parquet,csv} rows=%d cols=%d", base_path, len(df), len(df.columns))


def _normalize_excel_sheet_name(sheet_name: str) -> str:
    clean = re.sub(r"[\[\]:*?/\\]+", "_", str(sheet_name).strip())
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        clean = "sheet"
    return clean[:31]


def _make_unique_sheet_names(sheet_names: Iterable[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    seen: dict[str, int] = {}

    for original_name in sheet_names:
        base = _normalize_excel_sheet_name(original_name)
        idx = seen.get(base, 0)
        if idx == 0 and base not in mapping.values():
            unique = base
        else:
            while True:
                idx += 1
                suffix = f"_{idx}"
                trim_len = max(1, 31 - len(suffix))
                candidate = f"{base[:trim_len]}{suffix}"
                if candidate not in mapping.values():
                    unique = candidate
                    break
        seen[base] = idx
        mapping[str(original_name)] = unique

    return mapping


TARGETED_EDA_REPORT_TO_SHEET_MAP = {
    "summary": "data_summary",
    "missing": "missing",
    "cat_dist": "cat_dist",
    "visit_dist": "visit_dist",
    "date_stats": "date_stats",
}

def _normalize_columns_for_concat(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    normalized_cols = pd.Index([str(col).strip() for col in out.columns])
    out.columns = _make_unique_columns(normalized_cols)
    return out


def _concat_aligned_by_column_name(existing_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    """Concatena alineando por nombre de columna.

    Cuando los datasets de una ejecución tienen columnas distintas, se
    reindexan ambos DataFrames a la unión de columnas. Pandas completa celdas
    ausentes con NaN automáticamente.
    """
    left = _normalize_columns_for_concat(existing_df)
    right = _normalize_columns_for_concat(new_df)

    aligned_columns = list(dict.fromkeys([*left.columns.tolist(), *right.columns.tolist()]))
    left = left.reindex(columns=aligned_columns)
    right = right.reindex(columns=aligned_columns)
    return pd.concat([left, right], ignore_index=True)


def merge_sheet_dicts(
    base: dict[str, pd.DataFrame],
    incoming: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Merge sheet DataFrames without overwriting same-name sheets in-memory.

    This is specially useful when consolidated sheet names repeat
    (e.g., data_summary, missing) for multiple datasets within the same script run.
    """
    merged = dict(base)
    for sheet_name, df in incoming.items():
        if sheet_name in merged:
            merged[sheet_name] = _concat_aligned_by_column_name(merged[sheet_name], df)
        else:
            merged[sheet_name] = df.copy()
    return merged


def write_eda_sheets_xlsx(
    workbook_path: Path | str,
    sheets_dict: dict[str, pd.DataFrame],
) -> Path:
    """Write a complete workbook for the current run and validate it before publishing."""
    workbook = Path(workbook_path)
    if not sheets_dict:
        return workbook

    normalized_names = _make_unique_sheet_names(sheets_dict)

    def write(temporary: Path) -> None:
        with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
            for name, frame in sheets_dict.items():
                frame.to_excel(writer, sheet_name=normalized_names[name], index=False)
        with pd.ExcelFile(temporary, engine="openpyxl") as written:
            if written.sheet_names != list(normalized_names.values()):
                raise ValueError(f"Unexpected sheet names in {workbook}")

    with OutputBatch() as files:
        files.stage(workbook, "tables", write)
        if workbook.is_file() and not zipfile.is_zipfile(workbook):
            backup = workbook.with_name(f"{workbook.name}.corrupt")
            counter = 1
            while backup.exists():
                backup = workbook.with_name(f"{workbook.name}.corrupt.{counter}")
                counter += 1
            os.link(workbook, backup)
            record_output(backup, "tables", "corruption evidence")
            warnings.warn(f"Preserved the corrupt workbook as {backup}", RuntimeWarning, stacklevel=2)
        files.publish()
    return workbook


def drop_sensitive_name_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    drop_cols: list[str] = []

    for col in out.columns.astype(str):
        if (
            col in {"first_name", "last_name", "frist_name"}
            or col.endswith("__first_name")
            or col.endswith("__last_name")
            or col.endswith("__frist_name")
        ):
            drop_cols.append(col)

    if drop_cols:
        out = out.drop(columns=drop_cols)

    return out, sorted(drop_cols)


def print_script_overview(script_name: str, description: str) -> None:
    print("\n" + "=" * 84)
    print(f"{script_name} | {description}")
    print("=" * 84)


def print_step(step_number: int, message: str) -> None:
    print(f"\n  Step {step_number:02d} -> {message}")

def profile_dataframe(df: pd.DataFrame, name: str) -> pd.DataFrame:
    records = []
    n = len(df)

    for col in df.columns:
        s = df[col]
        missing_mask = s.isna()
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            normalized = s.astype(str).str.strip()
            missing_tokens_mask = normalized.str.upper().isin(MISSING_TOKENS)
            missing_mask = missing_mask | missing_tokens_mask

        non_missing = s[~missing_mask]
        missing = missing_mask.mean() * 100
        nunique = non_missing.nunique(dropna=True)
        top = non_missing.astype(str).value_counts().head(5).to_dict()

        records.append(
            {
                "dataset": name,
                "column": col,
                "dtype": str(s.dtype),
                "n_rows": n,
                "missing_pct": round(missing, 2),
                "cardinality": int(nunique),
                "is_constant": bool(nunique <= 1),
                "top_values": json.dumps(top, ensure_ascii=False),
            }
        )

    return pd.DataFrame(records)


def _normalize_text_missing_mask(series: pd.Series, include_missing_variants: bool) -> pd.Series:
    normalized = series.astype("string").str.strip()
    missing_mask = normalized.isna() | (normalized == "")
    if include_missing_variants:
        token_set = {str(token).strip().upper() for token in MISSING_TOKENS}
        missing_mask = missing_mask | normalized.str.upper().isin(token_set)
    return missing_mask


def _safe_resolve_column(df: pd.DataFrame, canonical_name: str) -> str | None:
    try:
        return resolve_canonical_column(df, canonical_name)
    except KeyError:
        return None


def _normalize_categorical_series(
    series: pd.Series,
    include_missing_variants: bool,
    normalize_case: str = "lower",
) -> pd.Series:
    values = series.astype("string").str.strip()
    if normalize_case == "lower":
        values = values.str.lower()
    elif normalize_case == "upper":
        values = values.str.upper()

    missing_mask = _normalize_text_missing_mask(series, include_missing_variants)
    normalized = values.mask(missing_mask, "(missing)")
    normalized = normalized.fillna("(missing)").replace("", "(missing)")
    return normalized


def build_targeted_eda_report(
    df: pd.DataFrame,
    dataset_name: str,
    include_missing_variants: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Build a compact EDA package with targeted outputs for core patient/visit variables.

    Returns a dictionary of DataFrames with standardized suffix keys:
    - summary
    - missing
    - cat_dist
    - date_stats
    - visit_dist
    """

    report: dict[str, pd.DataFrame] = {}
    working = df.copy()

    target_vars = [
        "patient_record_number",
        "subject_number",
        "dob",
        "age_at_visit",
        "race",
        "ethnicity",
        "sex",
        "interval_name",
        "visit_date",
    ]
    resolved_cols = {var: _safe_resolve_column(working, var) for var in target_vars}

    # 1) General summary
    patient_col = resolved_cols["patient_record_number"]
    subject_col = resolved_cols["subject_number"]
    report["summary"] = pd.DataFrame(
        [
            {
                "dataset": dataset_name,
                "n_rows": int(len(working)),
                "n_columns": int(working.shape[1]),
                "n_unique_patient_record_number": int(working[patient_col].nunique(dropna=True))
                if patient_col
                else pd.NA,
                "n_unique_subject_number": int(working[subject_col].nunique(dropna=True))
                if subject_col
                else pd.NA,
            }
        ]
    )

    # 2) DOB, visit_date and age_at_visit metrics
    metric_rows: list[dict[str, object]] = []
    for var in ["dob", "visit_date", "age_at_visit"]:
        col = resolved_cols[var]
        if not col:
            metric_rows.append(
                {
                    "dataset": dataset_name,
                    "variable": var,
                    "resolved_column": pd.NA,
                    "missing_count": pd.NA,
                    "min": pd.NA,
                    "max": pd.NA,
                    "mean": pd.NA,
                    "median": pd.NA,
                    "std": pd.NA,
                    "non_parseable_count": pd.NA,
                    "non_parseable_values": pd.NA,
                }
            )
            continue

        raw = working[col]
        if pd.api.types.is_object_dtype(raw) or pd.api.types.is_string_dtype(raw):
            raw_text = raw.astype("string").str.strip()
            missing_mask = _normalize_text_missing_mask(raw, include_missing_variants)
        else:
            raw_text = raw.astype("string")
            missing_mask = raw.isna()

        if var in {"dob", "visit_date"}:
            parsed = pd.to_datetime(raw, errors="coerce")
        else:
            parsed = pd.to_numeric(raw, errors="coerce")

        non_parseable_mask = (~missing_mask) & parsed.isna()
        non_parseable_values = sorted({str(v) for v in raw_text[non_parseable_mask].dropna().unique().tolist()})
        valid = parsed.dropna()

        metric_rows.append(
            {
                "dataset": dataset_name,
                "variable": var,
                "resolved_column": col,
                "missing_count": int(missing_mask.sum()),
                "min": valid.min() if not valid.empty else pd.NaT if var in {"dob", "visit_date"} else pd.NA,
                "max": valid.max() if not valid.empty else pd.NaT if var in {"dob", "visit_date"} else pd.NA,
                "mean": valid.mean() if (var == "age_at_visit" and not valid.empty) else pd.NA,
                "median": valid.median() if (var == "age_at_visit" and not valid.empty) else pd.NA,
                "std": valid.std() if (var == "age_at_visit" and not valid.empty) else pd.NA,
                "non_parseable_count": int(non_parseable_mask.sum()),
                "non_parseable_values": json.dumps(non_parseable_values, ensure_ascii=False),
            }
        )
    report["date_stats"] = pd.DataFrame(metric_rows)

    # 3) Distributions
    cat_rows: list[dict[str, object]] = []
    for var in ["race", "ethnicity", "sex"]:
        col = resolved_cols[var]
        if not col:
            continue
        series = _normalize_categorical_series(
            working[col],
            include_missing_variants=include_missing_variants,
            normalize_case="lower",
        )
        counts = series.value_counts(dropna=False)
        total = max(int(counts.sum()), 1)
        for value, count in counts.items():
            cat_rows.append(
                {
                    "dataset": dataset_name,
                    "variable": var,
                    "value": value,
                    "count": int(count),
                    "pct": round(100 * count / total, 2),
                }
            )
    interval_col = resolved_cols["interval_name"]
    if interval_col:
        interval_series = _normalize_categorical_series(
            working[interval_col],
            include_missing_variants=include_missing_variants,
            normalize_case="lower",
        )
        interval_counts = interval_series.value_counts(dropna=False)
        total = max(int(interval_counts.sum()), 1)
        for value, count in interval_counts.items():
            cat_rows.append(
                {
                    "dataset": dataset_name,
                    "variable": "interval_name",
                    "value": value,
                    "count": int(count),
                    "pct": round(100 * count / total, 2),
                }
            )

    report["cat_dist"] = pd.DataFrame(cat_rows)

    visit_date_col = resolved_cols["visit_date"]
    visit_dist_frames: list[pd.DataFrame] = []
    if interval_col and visit_date_col:
        visit_dates = pd.to_datetime(working[visit_date_col], errors="coerce").dt.date
        by_interval_date = (
            pd.DataFrame(
                {
                    "interval_name": _normalize_categorical_series(
                        working[interval_col],
                        include_missing_variants=include_missing_variants,
                        normalize_case="lower",
                    ),
                    "visit_date": visit_dates,
                }
            )
            .assign(
                visit_date=lambda d: d["visit_date"].astype("string").fillna("(unparseable/missing)"),
            )
            .value_counts(["interval_name", "visit_date"])
            .rename("count")
            .reset_index()
            .sort_values(["interval_name", "visit_date"])
        )
        by_interval_date.insert(0, "dataset", dataset_name)
        by_interval_date = by_interval_date.rename(
            columns={"interval_name": "group_value", "visit_date": "subgroup_value", "count": "n"}
        )
        by_interval_date.insert(1, "distribution_type", "visit_date_by_interval")
        visit_dist_frames.append(by_interval_date[["dataset", "distribution_type", "group_value", "subgroup_value", "n"]])

    if subject_col:
        visits_per_subject = (
            working.groupby(subject_col, dropna=False)
            .size()
            .rename("n_visits")
            .reset_index()
            .assign(subject_number=lambda d: d[subject_col].astype("string").fillna("(missing)").str.strip())
        )
        distribution_visits = (
            visits_per_subject.groupby("n_visits")
            .size()
            .rename("n_subjects")
            .reset_index()
            .sort_values("n_visits")
        )
        distribution_visits.insert(0, "dataset", dataset_name)
        distribution_visits = distribution_visits.rename(
            columns={"n_visits": "group_value", "n_subjects": "n"}
        )
        distribution_visits.insert(1, "distribution_type", "subjects_by_n_visits")
        distribution_visits["subgroup_value"] = pd.NA
        visit_dist_frames.append(
            distribution_visits[["dataset", "distribution_type", "group_value", "subgroup_value", "n"]]
        )

    non_empty_visit_dist_frames = [frame for frame in visit_dist_frames if not frame.empty]
    report["visit_dist"] = (
        pd.concat(non_empty_visit_dist_frames, ignore_index=True)
        if non_empty_visit_dist_frames
        else pd.DataFrame(columns=["dataset", "distribution_type", "group_value", "subgroup_value", "n"])
    )

    # 4) Robust missingness for target variables
    missing_rows: list[dict[str, object]] = []
    for var in target_vars:
        col = resolved_cols[var]
        if not col:
            missing_rows.append(
                {
                    "dataset": dataset_name,
                    "variable": var,
                    "resolved_column": pd.NA,
                    "missing_count": pd.NA,
                    "missing_pct": pd.NA,
                    "problematic_values": pd.NA,
                }
            )
            continue

        s = working[col]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            text = s.astype("string").str.strip()
            missing_mask = _normalize_text_missing_mask(s, include_missing_variants)
            problematic = sorted({str(v) for v in text[missing_mask & text.notna()].unique().tolist()})
        else:
            missing_mask = s.isna()
            problematic = []

        missing_rows.append(
            {
                "dataset": dataset_name,
                "variable": var,
                "resolved_column": col,
                "missing_count": int(missing_mask.sum()),
                "missing_pct": round(float(missing_mask.mean() * 100), 2),
                "problematic_values": json.dumps(problematic, ensure_ascii=False),
            }
        )

    report["missing"] = pd.DataFrame(missing_rows)
    return report


def build_target_columns_status(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    target_vars = [
        "patient_record_number",
        "subject_number",
        "dob",
        "age_at_visit",
        "race",
        "ethnicity",
        "sex",
        "interval_name",
        "visit_date",
    ]
    rows: list[dict[str, object]] = []
    for var in target_vars:
        resolved = _safe_resolve_column(df, var)
        rows.append(
            {
                "dataset": dataset_name,
                "variable": var,
                "resolved_column": resolved if resolved else pd.NA,
                "status": "ok" if resolved else "columna ausente",
            }
        )
    return pd.DataFrame(rows)


def build_input_baseline_summary(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset": dataset_name,
                "n_rows": int(len(df)),
                "n_columns": int(df.shape[1]),
                "column_names": json.dumps([str(c) for c in df.columns.tolist()], ensure_ascii=False),
            }
        ]
    )


def build_targeted_eda_sheets(
    df: pd.DataFrame,
    dataset_name: str,
    sheet_prefix: str,
    consolidated: bool = False,
) -> dict[str, pd.DataFrame]:
    report = build_targeted_eda_report(df=df, dataset_name=dataset_name, include_missing_variants=True)
    if consolidated:
        if sheet_prefix.strip():
            warnings.warn(
                "sheet_prefix is deprecated when consolidated=True and will be ignored.",
                DeprecationWarning,
                stacklevel=2,
            )
        return {
            sheet_name: report[report_key]
            for report_key, sheet_name in TARGETED_EDA_REPORT_TO_SHEET_MAP.items()
            if report_key in report
        }
    return {f"{sheet_prefix}_{key}": val for key, val in report.items()}


def print_kv(title: str, kv: dict[str, object]) -> None:
    summary = _CURRENT_EXECUTION.get()
    if summary is not None:
        summary.results[title] = kv
    print(f"\n=== {title} ===")
    for k, v in kv.items():
        print(f"- {k}: {v}")


def required_columns_check(df: pd.DataFrame, cols: Iterable[str], logger: logging.Logger, dataset: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        logger.warning("%s missing required columns: %s", dataset, missing)


def resolve_canonical_column(df: pd.DataFrame, canonical_name: str) -> str:
    canonical_name = str(canonical_name).strip()
    canonical_lower = canonical_name.lower()
    normalized_canonical = re.sub(r"[^a-z0-9]+", "", canonical_lower)

    # Fast path: exact match (original and lowercase).
    if canonical_name in df.columns:
        return canonical_name

    lowercase_map = {str(col).lower(): str(col) for col in df.columns.astype(str)}
    if canonical_lower in lowercase_map:
        return lowercase_map[canonical_lower]

    score_map: dict[str, int] = {}
    for col in df.columns.astype(str):
        col_lower = col.lower()
        col_normalized = re.sub(r"[^a-z0-9]+", "", col_lower)

        # Strong matches for "category__target_var" pattern (case-insensitive).
        if re.search(rf"(^|__)({re.escape(canonical_lower)})$", col_lower):
            score_map[col] = max(score_map.get(col, 0), 90)
        if re.search(rf"(^|_)({re.escape(canonical_lower)})$", col_lower):
            score_map[col] = max(score_map.get(col, 0), 80)
        if col_lower.endswith(canonical_lower):
            score_map[col] = max(score_map.get(col, 0), 70)
        if col_normalized.endswith(normalized_canonical):
            score_map[col] = max(score_map.get(col, 0), 65)
        if canonical_lower in col_lower:
            score_map[col] = max(score_map.get(col, 0), 10)

    if not score_map:
        raise KeyError(
            f"Could not identify canonical column '{canonical_name}'. "
            f"Available columns: {list(df.columns)}"
        )

    best_score = max(score_map.values())
    best = [c for c, s in score_map.items() if s == best_score]
    # Deterministic tie-breaker: shortest name first (usually closest to canonical), then alphabetical.
    return sorted(best, key=lambda c: (len(c), c))[0]
