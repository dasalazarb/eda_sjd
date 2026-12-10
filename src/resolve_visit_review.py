#!/usr/bin/env python3
"""Resolve an offline review into candidate local configurations. No canonical writes.

Run without arguments after placing visit_review.local.json in data_raw/.
Candidate configs are produced in outputs/qc/resolve_visit_review/ for explicit activation.
"""
from __future__ import annotations
import importlib
import os
from pathlib import Path
import pandas as pd
from _internal.visit_review import fingerprint, read_json, private_json, snapshot_id, validate_export, sha256

KEYS = ('ids__patient_record_number','ids__interval_name','ids__visit_date')


def resolve(review, registry, originals, existing_corrections, existing_groups):
    """Resolve raw aliases against the original standardized workbook rows.

    Originals must be the result of 01_ingest.ingest_one, before local corrections
    or chronological 15D renumbering. Existing date-correction targets are never overwritten.
    """
    actions = validate_export(review, registry)
    lookup={}
    for frame in originals:
        needed=set(KEYS)|{'row_id_raw','source_protocol','source_file'}
        if not needed.issubset(frame): raise ValueError('Original workbook schema incomplete')
        for _, r in frame[list(needed)].iterrows():
            key=str(r.row_id_raw)
            if key in lookup: raise ValueError('Duplicate original raw row ID')
            lookup[key]=r
    def verify(row):
        r=lookup.get(row['raw_id'])
        if r is None or str(r[KEYS[0]])!=row['original_patient'] or str(r.source_protocol)!=row['source_protocol'] or str(r.source_file)!=row['source_file']:
            raise ValueError('Original row identity mismatch')
        return r
    for _, rows, targets in actions:
        for row in rows+targets: verify(row)
    # Existing correction application is validated later using the canonical loader.
    # Resolve each requested date change to its original workbook selector, not the 15D label.
    date_targets={}; date_reasons={}
    for d,rows,_ in actions:
        if d['action']=='correct_date':
            for row in rows:
                date_targets[row['raw_id']]=d['correct_date']; date_reasons[row['raw_id']]=d['reason']
    # The reviewed raw row is already uniquely verified against the source workbook.
    # A patient/interval/day tuple alone may match several rows, including rows
    # not shown in the deduplicated explorer. Never broaden the user's selection.
    additions=[]
    for key, corrected_date in date_targets.items():
        r=lookup[key]
        stamp=pd.to_datetime(r[KEYS[2]],errors='coerce')
        if pd.isna(stamp):
            raise ValueError('Selected row lacks an original dated selector')
        source_file=str(r.source_file)
        source_hash=registry.get('hashes',{}).get('workbook:'+source_file)
        if not source_hash:
            raise ValueError('Selected row lacks a verified original workbook hash')
        entry=dict(zip(KEYS,(str(r[KEYS[0]]),str(r[KEYS[1]]),stamp.strftime('%Y-%m-%d'))))
        entry.update(row_id_raw=key,source_file=source_file,source_sha256=source_hash,
                     variable_to_fix=KEYS[2],correct_value=corrected_date,reason=date_reasons[key])
        additions.append(entry)
    combined=list(existing_corrections)+additions
    # Adjudications reference immutable source row identity. Expected date is the
    # corrected collection date; generated interval labels are intentionally not selectors.
    groups=list(existing_groups)
    used={r['raw_id'] for g in groups for r in g['rows']}
    def resolved_row(r):
        verify(r)
        return {k:r[k] for k in ('raw_id','patient_id','original_patient','source_protocol','source_file')} | {'expected_date':date_targets.get(r['raw_id'],r['date'])}
    for d,rows,targets in actions:
        if d['action']=='correct_date': continue
        total=rows+targets
        selected_ids={r['raw_id'] for r in total}
        overlap=used.intersection(selected_ids)
        if overlap:
            if d.get('replace_existing') is not True or d['action']!='merge':
                raise ValueError('An existing adjudication overlaps a new one; explicitly replace complete groups')
            touched=[g for g in groups if selected_ids.intersection(r['raw_id'] for r in g['rows'])]
            for g in touched:
                if g['action']=='exclude_from_clinical' or not {r['raw_id'] for r in g['rows']}.issubset(selected_ids):
                    raise ValueError('Cannot replace protected exclusion or partial active group')
            groups=[g for g in groups if g not in touched]
            used.difference_update(overlap)
        elif d.get('replace_existing'):
            raise ValueError('Replacement requested but no active group overlaps')
        used.update(r['raw_id'] for r in total)
        anchor=next((r['raw_id'] for r in total if r['record']==d['anchor_row']),None)
        # Exclusions are kept as individual nonclinical records to avoid artificial multi-date visits.
        partitions=[[r] for r in total] if d['action']=='exclude_from_clinical' else [total]
        for part in partitions:
            groups.append(dict(action=d['action'],rows=[resolved_row(r) for r in part],anchor_raw_id=anchor if d['action']!='exclude_from_clinical' else part[0]['raw_id'],clinical=d['clinical'],reason=d['reason']))
    # Existing group may also be affected by a newly corrected date; update only explicit source date expectation.
    for g in groups:
        for r in g['rows']:
            if r['raw_id'] in date_targets: r['expected_date']=date_targets[r['raw_id']]
    return combined, groups, len(additions)


def main():
    from common import ROOT, RAW_DIR, QC_DIR, execution, script_output_dir, OutputBatch
    from _internal.manual_corrections import load_corrections, apply_manual_corrections
    os.umask(0o077)
    private=RAW_DIR/'visit_review_private'
    path=RAW_DIR/'visit_review.local.json'
    out=script_output_dir(QC_DIR,__file__)
    with execution(__file__,mode='REVIEW_PREVIEW') as monitor:
        registry=read_json(private/'registry.json')
        review=read_json(path)
        if registry['snapshot']!=snapshot_id(registry['hashes'],registry['rows']) or fingerprint(registry['paths'])!=registry['hashes']:
            raise ValueError('The canonical snapshot, workbook or local configs changed. Recreate explorer before resolving.')
        validate_export(review,registry)
        ingest=importlib.import_module('01_ingest')
        import logging
        silent=logging.getLogger('visit_review_originals'); silent.disabled=True
        # Read originals using the actual canonical source normalization, without writing outputs.
        files={r['source_protocol']:r['source_file'] for r in registry['rows']}
        if set(files)!={'11D','15D'}: raise ValueError('Expected the two canonical source workbooks')
        if any(len({r['source_file'] for r in registry['rows'] if r['source_protocol']==k})!=1 for k in files):
            raise ValueError('Unexpected multiple workbooks per source protocol')
        originals=[ingest.ingest_one(RAW_DIR/files[k],k,silent)[0] for k in ('11D','15D')]
        old=load_corrections(RAW_DIR/'manual_corrections.local.json')
        prior_path=RAW_DIR/'manual_episode_adjudications.local.json'
        old_plan=read_json(prior_path) if prior_path.exists() else {'groups':[]}
        raw_hashes={k.removeprefix('workbook:'):v for k,v in registry['hashes'].items() if k.startswith('workbook:')}
        if prior_path.exists() and old_plan.get('workbooks')!=raw_hashes:
            raise ValueError('Existing adjudications refer to another workbook snapshot')
        corrections,groups,added=resolve(review,registry,originals,old,old_plan['groups'])
        # Validate every correction through the exact existing ingest implementation.
        _,_,audit=apply_manual_corrections(*originals,corrections,workbook_hashes=raw_hashes)
        monitor.counts.update(records=len(registry['rows']),patients=len({r['patient'] for r in registry['rows']}))
        out.mkdir(parents=True,exist_ok=True,mode=0o700)
        if out.is_symlink(): raise ValueError('Private QC directory must not be a symlink')
        out.chmod(0o700)
        # Canonical JSON locations are NOT overwritten. User activates reviewed candidates.
        with OutputBatch() as batch:
            cp=batch.stage(out/'manual_corrections.local.json','QC',lambda p:private_json(p,{'corrections':corrections}))
            plan=dict(schema=1,workbooks=raw_hashes,corrections_sha256=sha256(cp),groups=groups)
            batch.stage(out/'manual_episode_adjudications.local.json','QC',lambda p:private_json(p,plan))
            batch.publish()
        monitor.results.update(decisions=len(review['decisions']),new_date_selectors=added,correction_cells_validated=len(audit),adjudicated_groups=len(groups))
        monitor.logger.info('Validated candidate configurations in %s. No canonical data or active local configuration changed.',out)

if __name__=='__main__':
    main()
