"""Conservative one-to-one reconciliation of overlapping protocol extracts."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

from .config import COLUMN_ALIASES, PRESERVED_METADATA
from .normalization import _norm, _resolve

IDENTITY_COLUMN = "_cross_protocol_identity"


def read_identity(path: Path, columns: pd.Index) -> pd.Series:
    """Build exact, private clinical identity keys from the pre-normalization CSV.

    Missing required evidence disables matching. All present clinical columns,
    including both original and harmonized values, must match exactly; an
    asymmetric clinical schema cannot match. Extraction membership/demographics
    are not clinical observation identity. No raw key is written to an output.
    """
    required = [
        COLUMN_ALIASES["patient_id"],
        PRESERVED_METADATA["order_identifier"],
        COLUMN_ALIASES["order_name"],
        ["Observation Name"],
        ["Cluster Name"],
        PRESERVED_METADATA["specimen_datetime"],
        ["Observation Value Original"],
        COLUMN_ALIASES["result_raw"],
    ]
    resolved = [_resolve(columns, aliases) for aliases in required]
    if any(column is None for column in resolved):
        return pd.Series(dtype="object")
    # Include every known clinical alias plus other explicitly clinical source
    # fields (e.g. additional order, result or specimen metadata).
    known = {
        _norm(alias)
        for aliases in (*COLUMN_ALIASES.values(), *PRESERVED_METADATA.values())
        for alias in aliases
    }
    prefixes = (
        "order ", "observation ", "cluster ", "specimen ", "collected ",
        "collection ", "result ", "reported ", "reference ", "normal range",
        "unit ", "assay ", "method ", "test ", "laboratory ", "lab ",
    )
    selected = sorted(
        (c for c in columns if _norm(c) in known or _norm(c).startswith(prefixes)),
        key=_norm,
    )
    names = tuple(_norm(c) for c in selected)
    if len(set(names)) != len(names):
        return pd.Series(dtype="object")
    raw = pd.read_csv(path, usecols=selected, dtype=str, keep_default_na=False)
    raw = raw[selected]
    eligible = raw[resolved].apply(lambda col: col.str.strip().ne("")).all(axis=1)
    # A date-only value is not evidence of the same collection time.
    eligible &= raw[resolved[5]].str.contains(r"\d{1,2}:\d{2}", regex=True)
    keys = pd.Series(None, index=raw.index, dtype="object")
    keys.loc[eligible] = pd.Series(
        [(names, *row) for row in raw.loc[eligible].itertuples(index=False, name=None)],
        index=raw.index[eligible], dtype="object",
    )
    return keys


def deduplicate_protocol_records(labs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconcile exact clinical copies across protocols, retaining multiplicity.

    Pair each eligible 11D row with at most one 15D row with the same raw
    identity. Require equality of every normalized clinical field as a second
    guard. Keep 11D as a deterministic representative, not a clinical preference.
    Unmatched rows and repeats within either protocol remain unchanged.
    """
    labs = labs.reset_index(drop=True)
    protocol = labs["source_protocol"]
    identity = labs[IDENTITY_COLUMN]
    eligible = identity.notna()
    # A valid normalized patient and collection date are additionally required.
    eligible &= labs["patient_id"].notna() & (
        labs["lab_collection_date"].notna() | labs["lab_specimen_date"].notna()
    )
    candidates: dict[tuple, deque] = defaultdict(deque)
    for i in labs.index[eligible & protocol.eq("11D")]:
        candidates[identity.at[i]].append(i)
    left, right = [], []
    for j in labs.index[eligible & protocol.eq("15D")]:
        queue = candidates.get(identity.at[j])
        if queue:
            left.append(queue.popleft())
            right.append(j)
    clinical = [c for c in labs if c not in (IDENTITY_COLUMN, "source_protocol", "source_file")]
    a = labs.loc[left, clinical].reset_index(drop=True)
    b = labs.loc[right, clinical].reset_index(drop=True)
    same = (a.eq(b).fillna(False) | (a.isna() & b.isna())).all(axis=1)
    # Do not collapse a pair if any normalized field differs.
    confirmed_left = [i for i, ok in zip(left, same) if ok]
    confirmed_right = [j for j, ok in zip(right, same) if ok]
    out = labs.drop(columns=IDENTITY_COLUMN).copy()
    out["source_protocols"] = protocol.astype("string")
    out["duplicate_source_file"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["source_record_count"] = 1
    out.loc[confirmed_left, "source_protocols"] = "11D|15D"
    out.loc[confirmed_left, "duplicate_source_file"] = labs.loc[confirmed_right, "source_file"].to_numpy()
    out.loc[confirmed_left, "source_record_count"] = 2
    out = out.drop(index=confirmed_right).reset_index(drop=True)
    if out["source_record_count"].sum() != len(labs):
        raise ValueError("Cross-protocol reconciliation did not preserve source multiplicity")
    if set(out["patient_id"].dropna()) != set(labs["patient_id"].dropna()):
        raise ValueError("Cross-protocol reconciliation changed the patient set")
    qc = pd.DataFrame([{
        "n_input_records": len(labs),
        "n_input_11D": int(protocol.eq("11D").sum()),
        "n_input_15D": int(protocol.eq("15D").sum()),
        "n_eligible_11D": int((eligible & protocol.eq("11D")).sum()),
        "n_eligible_15D": int((eligible & protocol.eq("15D")).sum()),
        "n_exact_raw_pairs": len(left),
        "n_pairs_normalized_disagreement": len(left) - len(confirmed_left),
        "n_confirmed_pairs": len(confirmed_left),
        "n_patients_with_confirmed_pairs": labs.loc[confirmed_left, "patient_id"].nunique(),
        "n_output_records": len(out),
        "n_source_records_represented": int(out["source_record_count"].sum()),
    }])
    return out, qc
