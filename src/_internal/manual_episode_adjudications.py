"""Apply explicitly adjudicated row groups around the canonical automatic assigner.

No data values or source dates are rewritten. Manual rows are removed before the
normal assignment of remaining rows so exclusions cannot contaminate a clinical
anchor and residual groups are rebuilt by the ordinary algorithm.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from .visit_review import read_json, sha256


def apply_episode_adjudications(units, assigner, path, raw_dir, *, include_pair_records=True, **kwargs):
    """Drop-in wrapper for assign_episodes; optional local plan, default unchanged."""
    path=Path(path); raw_dir=Path(raw_dir)
    if not path.is_file(): return assigner(units,include_pair_records=include_pair_records,**kwargs)
    plan=read_json(path)
    if set(plan)!={'schema','workbooks','corrections_sha256','groups'} or plan['schema']!=1:
        raise ValueError('Invalid local episode adjudication schema')
    for name,digest in plan['workbooks'].items():
        if Path(name).name!=name or sha256(raw_dir/name)!=digest:
            raise ValueError('Original workbook changed; review adjudications again')
    if sha256(raw_dir/'manual_corrections.local.json')!=plan['corrections_sha256']:
        raise ValueError('Active source corrections do not match adjudication plan')
    if not plan['groups']: return assigner(units,include_pair_records=include_pair_records,**kwargs)
    if units['row_id_raw'].astype(str).duplicated().any(): raise ValueError('Duplicate source row key')
    from .s08c_clinical_episode_map.preparation import _stable_id
    positions={str(k):i for i,k in enumerate(units['row_id_raw'])}; used=set(); verified=[]
    for n,g in enumerate(plan['groups'],1):
        try:
            if set(g)!={'action','rows','anchor_raw_id','clinical','reason'} or g['action'] not in {'merge','keep_separate','set_anchor_date','exclude_from_clinical'} or type(g['clinical']) is not bool or not isinstance(g['reason'],str) or not g['reason'].strip():
                raise ValueError('Invalid group')
            keys=[r['raw_id'] for r in g['rows']]
            if not keys or len(keys)!=len(set(keys)) or set(keys)&used or g['anchor_raw_id'] not in keys: raise ValueError('Duplicate/empty rows or invalid anchor')
            if g['action']=='exclude_from_clinical' and (g['clinical'] or len(keys)!=1): raise ValueError('Invalid nonclinical exclusion')
            part=units.iloc[[positions[k] for k in keys]].copy()
            if part['patient_id'].nunique(dropna=False)!=1: raise ValueError('Cross-patient group')
            for r in g['rows']:
                s=units.iloc[positions[r['raw_id']]]
                for field,key in [('patient_id','patient_id'),('ids__patient_record_number','original_patient'),('source_protocol','source_protocol'),('source_file','source_file')]:
                    if str(s[field])!=r[key]: raise ValueError('Source identity changed')
                observed=None if pd.isna(s['collection_date']) else pd.Timestamp(s['collection_date']).strftime('%Y-%m-%d')
                if observed!=r['expected_date']: raise ValueError('Source date changed; check ingest corrections')
            anchor=units.iloc[positions[g['anchor_raw_id']]]
            if g['clinical'] and (pd.isna(anchor['collection_date']) or part['collection_date'].isna().any()): raise ValueError('Clinical adjudication must have dated rows')
            # Never invent an anchor: select an actual source row, including after a correction.
            used.update(keys); verified.append((g,part,anchor))
        except (KeyError,TypeError,ValueError,IndexError) as exc:
            raise ValueError(f'Invalid adjudicated group #{n}; {type(exc).__name__}; verify source identity, dates, overlap and anchor') from None
    remaining=units.loc[~units['row_id_raw'].astype(str).isin(used)].copy()
    # The production interval assigner supports empty residual partitions.
    # Protected manual clinical episodes count as competing destinations, never
    # receive automatic rows. Historical sensitivity assigners keep their API.
    from .s08c_clinical_episode_map.interval_assignment import assign_by_interval
    if assigner is assign_by_interval:
        kwargs["protected_principals"] = [
            (anchor["patient_id"], _stable_id("EP_",anchor["patient_id"],part["row_id_raw"]),
             anchor["collection_date"],anchor["interval_name"])
            for g,part,anchor in verified if g["clinical"]
        ]
    automatic=assigner(remaining,include_pair_records=include_pair_records,**kwargs)
    attrs=dict(automatic.attrs); automatic.attrs={}; parts=[automatic]; manual_audit=[]
    for g,part,anchor in verified:
        # All original source columns and row IDs are preserved exactly.
        eid=_stable_id('EP_',anchor['patient_id'],part['row_id_raw'])
        span=(part['collection_date'].max()-part['collection_date'].min()).days if part['collection_date'].notna().any() else None
        part['clinical_episode_id']=eid
        part['representative_interval']=anchor['interval_name']; part['representative_date']=anchor['collection_date']
        part['clinical_visit']=g['clinical']; part['visit_type']='clinical_episode' if g['clinical'] else 'manual_nonclinical'
        part['assignment_rule']='manual_'+g['action']; part['merge_rule']=part['assignment_rule']; part['merge_stage']='manual_adjudication'
        part['manual_review_required']=bool(span is not None and span>60)
        part['manual_review_reason']='reviewed manual exception with span >60 days' if span is not None and span>60 else ''
        part['optional_cluster_id']=''; part['optional_adjudication']='manual_'+g['action']
        part['_anchor_order']=part['row_id_raw'].astype(str).ne(g['anchor_raw_id']).astype(int)
        part=part.sort_values(['_anchor_order','collection_date','row_id_raw'],na_position='last').drop(columns='_anchor_order')
        part['episode_precedence']=range(len(part))
        if 'anchor_rule' in automatic: part['anchor_rule']='manual_source_row'
        # Do not publish clinician reasons in broad QC tables; plan remains private.
        manual_audit.append({'patient_id':anchor['patient_id'],'clinical_episode_id':eid,'row_ids':' | '.join(map(str,part['row_id_raw'])),'intervals':' | '.join(map(str,part['interval_name'].unique())),'merge_rule':'manual_'+g['action'],'merged':len(part)>1,'episode_span_days':span,'reason':'reviewed manual adjudication'})
        part.attrs={}; parts.append(part)
    result=pd.concat(parts,ignore_index=True,sort=False).sort_values(['patient_id','row_id_raw'])
    if len(result)!=len(units) or set(result['row_id_raw'])!=set(units['row_id_raw']) or result['row_id_raw'].duplicated().any(): raise ValueError('Adjudication lost or duplicated source rows')
    if result.groupby('clinical_episode_id')['patient_id'].nunique().gt(1).any(): raise ValueError('Adjudication produced cross-patient episode')
    attrs['merge_decision_audit']=pd.concat([attrs.get('merge_decision_audit',pd.DataFrame()),pd.DataFrame(manual_audit)],ignore_index=True)
    # Report remaining records sharing a reviewed anchor interval rather than
    # silently absorbing them into an explicitly adjudicated group.
    residual_keys=set(zip(remaining['patient_id'],remaining['interval_normalized'])) if 'interval_normalized' in remaining else set()
    residual_audit=[]
    for g,part,anchor in verified:
        if g['action']=='exclude_from_clinical': continue
        if 'interval_normalized' not in part: continue
        for interval in part['interval_normalized'].unique():
            if (anchor['patient_id'],interval) in residual_keys:
                residual_audit.append({'patient_id':anchor['patient_id'],'clinical_episode_id':_stable_id('EP_',anchor['patient_id'],part['row_id_raw']),'row_ids':' | '.join(map(str,part['row_id_raw'])),'intervals':str(interval),'merge_rule':'manual_'+g['action'],'merged':False,'reason':'residual records share reviewed interval; kept separate'})
    if residual_audit:
        attrs['merge_decision_audit']=pd.concat([attrs['merge_decision_audit'],pd.DataFrame(residual_audit)],ignore_index=True)
    attrs['performance_metrics']=dict(attrs.get('performance_metrics',{}),manual_groups=len(verified),manual_rows=len(used),manual_residual_interval_warnings=len(residual_audit))
    result.attrs.update(attrs)
    return result
