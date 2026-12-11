"""Private visit-review identity registry and strict local JSON validation."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import date

SCHEMA = 1
ACTIONS = {"correct_date", "exclude_from_clinical", "merge", "keep_separate", "set_anchor_date"}


def patient_aliases(ordered_patients):
    """Assign report-local patient aliases in the supplied order."""
    return {patient: f"P{index:03d}" for index, patient in enumerate(ordered_patients, 1)}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def private_json(path, data):
    path = Path(path)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError('Private output must not use symlinks')
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.visit-review-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write('\n')
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_json(path):
    def unique(pairs):
        d = {}
        for k,v in pairs:
            if k in d: raise ValueError('Duplicate JSON key')
            d[k] = v
        return d
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique)


def fingerprint(paths):
    return {str(k): sha256(v) if Path(v).is_file() else None for k,v in paths.items()}


def snapshot_id(hashes, rows):
    text = json.dumps([hashes, rows], sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def iso_day(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError('Expected YYYY-MM-DD')
    return value


def validate_export(review, registry):
    """Return validated action rows. Verify the exported real patient ID against the trusted local registry."""
    if set(review) != {'schema','snapshot','decisions'} or review['schema'] != SCHEMA or review['snapshot'] != registry['snapshot']:
        raise ValueError('Review does not match local registry snapshot')
    if not isinstance(review['decisions'], list): raise ValueError('Invalid decision list')
    by_key = {(x['patient'],x['record']):x for x in registry['rows']}
    out=[]; membership=set(); dates=set()
    for i,d in enumerate(review['decisions'],1):
        try:
            if not isinstance(d,dict) or set(d)-{'replace_existing'} != {'patient','patient_id','action','rows','target_rows','anchor_row','correct_date','reason','clinical'}:
                raise ValueError('Unexpected decision fields')
            a=d['action']; p=d['patient']; rr=d['rows']; tt=d['target_rows']; anchor=d['anchor_row']
            if 'replace_existing' in d and (d['replace_existing'] is not True or a!='merge'):
                raise ValueError('Only explicit merges may replace complete active groups')
            if a not in ACTIONS or not isinstance(d['reason'],str) or not d['reason'].strip() or len(d['reason'])>1000:
                raise ValueError('Action and reason required')
            if not isinstance(rr,list) or not rr or not isinstance(tt,list) or any(not isinstance(x,str) for x in rr+tt) or len(set(rr+tt))!=len(rr+tt):
                raise ValueError('Select unique explicit source and target rows')
            rows=[by_key[(p,r)] for r in rr]; targets=[by_key[(p,r)] for r in tt]
            if not isinstance(d['patient_id'], str) or not d['patient_id'] or any(x['patient_id'] != d['patient_id'] for x in rows+targets):
                raise ValueError('Patient identifier mismatch')
            if a=='correct_date':
                if tt or anchor is not None or d['clinical'] is not None: raise ValueError('Date correction must not change membership')
                iso_day(d['correct_date'])
                for x in rows:
                    k=x['raw_id']
                    if k in dates: raise ValueError('Repeated date correction')
                    if not x['date']: raise ValueError('Undated source requires manual source selector review')
                    dates.add(k)
            else:
                if d['correct_date'] is not None: raise ValueError('Use a separate date correction')
                if a=='merge' and not targets: raise ValueError('Merge needs target rows')
                if a!='merge' and targets: raise ValueError('Unexpected target rows')
                if a=='exclude_from_clinical':
                    if anchor is not None or d['clinical'] is not False: raise ValueError('Exclusion must be nonclinical')
                else:
                    if anchor not in (tt if a=='merge' else rr) or type(d['clinical']) is not bool:
                        raise ValueError('Choose an explicit anchor and clinical status')
                for x in rows+targets:
                    k=x['raw_id']
                    if k in membership: raise ValueError('Overlapping membership decisions; combine them into one group')
                    membership.add(k)
            out.append((d,rows,targets))
        except (KeyError,TypeError,ValueError) as e:
            raise ValueError(f'Decision #{i} invalid: {type(e).__name__}; review selectors, action, date and overlap') from None
    return out
