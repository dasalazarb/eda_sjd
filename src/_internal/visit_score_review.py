"""Minimal local score metadata for the existing visit review explorer."""
from __future__ import annotations

import pandas as pd

ESSDAI = "essdai__essdai_total_score"
ESSDAI_R = "essdai-_r__essdai_total_score"
COMPONENTS = ["esspri_questionnaire__"+name for name in ("dryness","fatigue","pain")]
COLS = [ESSDAI, *COMPONENTS]


def value(x):
    """Keep conflicting/non-numeric source text visible, rather than parsing a token."""
    return None if pd.isna(x) or not str(x).strip() else str(x).strip()


def score(x, upper):
    n = pd.to_numeric(x, errors="coerce")
    return float(n) if pd.notna(n) and 0 <= n <= upper else None


def score_fields(row):
    d = score(row.get(ESSDAI), 123)
    parts = [score(row.get(c), 10) for c in COMPONENTS]
    p = sum(parts)/3 if all(x is not None for x in parts) else None
    status = ("Missing ESSDAI" if d is None else "POP1" if d >= 5 else
              "Missing ESSPRI" if p is None else "POP2" if p >= 5 else "POP3")
    return dict(essdai=d, esspri=p, components=parts, status=status)


def add_score_review(payload, source, finalized, spine, registry_rows, active_groups=()):
    """Attach canonical scores and raw recorded values, without reassigning any row."""
    required = {"patient_id","clinical_episode_id","clinical_anchor_date","clinical_visit",*COLS}
    if not required.issubset(finalized) or finalized.duplicated(["patient_id","clinical_episode_id"]).any():
        raise ValueError("Finalized score table lacks unique canonical episode keys")
    if not {"patient_id","clinical_episode_id","is_clinical_baseline"}.issubset(spine):
        raise ValueError("Spine lacks canonical baseline identity")
    src = source.set_index("row_id_raw", verify_integrity=True)
    src.index = src.index.map(str)
    final = {(str(r["patient_id"]),str(r["clinical_episode_id"])):r for r in finalized.to_dict("records")}
    baselines = {str(r.patient_id):str(r.clinical_episode_id)
                 for r in spine.loc[spine.is_clinical_baseline.fillna(False)].itertuples()}
    lookup = {(r["patient"],r["record"]):r for r in registry_rows}
    locks = {str(r["raw_id"]):(i,g["action"],g["reason"])
             for i,g in enumerate(active_groups,1) for r in g["rows"]}
    count = 0
    for patient in payload["patients"]:
        eps = {}
        for event in patient["events"]:
            reg = lookup[patient["id"],event["id"]]
            raw = src.loc[reg["raw_id"]]
            event["scores"] = [value(raw.get(c)) for c in [ESSDAI,ESSDAI_R,*COMPONENTS]]
            # Source values are the corrected raw-record values, not the finalized score.
            event["protocol"] = reg.get("source_protocol")
            lock = locks.get(reg["raw_id"])
            event["active_group"] = None if lock is None else dict(id=lock[0],action=lock[1],reason=lock[2])
            eid = reg["canonical_episode_id"]
            key = (patient["patient_id"],eid)
            if key not in final:
                raise ValueError("Review row map and finalized episodes do not match")
            row = final[key]
            if event["episode"] not in eps:
                eps[event["episode"]] = dict(id=event["episode"],anchor=event["anchor"],
                    clinical=event["clinical"],baseline=baselines.get(patient["patient_id"])==eid,
                    interval=event["interval"],records=[], **score_fields(row))
            eps[event["episode"]]["records"].append(event["id"])
        episodes = list(eps.values())
        baseline = next((x for x in episodes if x["baseline"]),None)
        if patient["longitudinal"] and baseline is None:
            raise ValueError("Longitudinal patient has no matched clinical baseline")
        candidates = []
        if baseline and baseline["status"].startswith("Missing"):
            count += int(patient["longitudinal"])
            needed = "essdai" if baseline["essdai"] is None else "esspri"
            for ep in episodes:
                if ep is baseline or ep[needed] is None or not ep["anchor"] or not baseline["anchor"]:
                    continue
                delta = (pd.Timestamp(ep["anchor"])-pd.Timestamp(baseline["anchor"])).days
                candidates.append(dict(id=ep["id"],delta=delta))
            candidates.sort(key=lambda x:(abs(x["delta"]),x["id"]))
        patient["score_review"] = dict(episodes=episodes,baseline=baseline["id"] if baseline else None,
            status=baseline["status"] if baseline else "No baseline", candidates=candidates)
    payload["counts"]["unclassifiable_baseline"] = count
    return payload
