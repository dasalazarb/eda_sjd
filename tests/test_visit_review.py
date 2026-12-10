"""Synthetic tests for review validation and original selectors (no clinical data)."""
from pathlib import Path
import sys
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from _internal.visit_review import validate_export
from resolve_visit_review import resolve


def fixtures():
    rows=[dict(patient='P001',record=f'R{i:03d}',patient_id='X',raw_id=f'15D_{i:07d}',source_protocol='15D',source_file='synthetic.xlsx',original_patient='X',interval=f'15D Optional Evaluation {i}',date=f'2020-01-0{i}',episode='E001') for i in (1,2,3)]
    registry=dict(schema=1,snapshot='synthetic',rows=rows,hashes={'workbook:synthetic.xlsx':'a'*64})
    original=pd.DataFrame([{'row_id_raw':r['raw_id'],'source_protocol':'15D','source_file':'synthetic.xlsx','ids__patient_record_number':'X','ids__interval_name':'Original interval','ids__visit_date':r['date']} for r in rows])
    review=dict(schema=1,snapshot='synthetic',decisions=[])
    return registry,original,review


def action(a,rows,targets=None,anchor=None,day=None,clinical=None):
    return dict(patient='P001',patient_id='X',action=a,rows=rows,target_rows=targets or [],anchor_row=anchor,correct_date=day,reason='synthetic review',clinical=clinical)


def test_date_then_merge_uses_original_interval_and_row_identity():
    reg,original,r=fixtures();r['decisions']=[action('correct_date',['R001'],day='2020-02-01'),action('merge',['R002'],['R001'],'R001',clinical=True)]
    corrections,groups,n=resolve(r,reg,[original],[],[])
    assert n==1 and corrections[0]['ids__interval_name']=='Original interval'
    assert corrections[0]['ids__visit_date']=='2020-01-01'
    assert groups[0]['anchor_raw_id']=='15D_0000001'
    assert next(x for x in groups[0]['rows'] if x['raw_id']=='15D_0000001')['expected_date']=='2020-02-01'


def test_stale_export_and_overlap_rejected():
    reg,_,r=fixtures();r['snapshot']='old'
    with pytest.raises(ValueError):validate_export(r,reg)
    r['snapshot']='synthetic';r['decisions']=[action('exclude_from_clinical',['R001'],clinical=False),action('keep_separate',['R001'],anchor='R001',clinical=True)]
    with pytest.raises(ValueError):validate_export(r,reg)


def test_ambiguous_date_selector_targets_only_selected_row():
    from _internal.manual_corrections import apply_manual_corrections
    reg,original,r=fixtures();original.loc[1,'ids__visit_date']='2020-01-01';r['decisions']=[action('correct_date',['R001'],day='2020-02-01')]
    corrections,_,n=resolve(r,reg,[original],[],[])
    assert n==1 and corrections[0]['row_id_raw']=='15D_0000001'
    assert corrections[0]['source_file']=='synthetic.xlsx'
    empty=original.iloc[:0].copy()
    _,updated,audit=apply_manual_corrections(empty,original,corrections,workbook_hashes={'synthetic.xlsx':'a'*64})
    assert updated['ids__visit_date'].tolist()==['2020-02-01','2020-01-01','2020-01-03']
    assert audit.row_id_raw.tolist()==['15D_0000001']
    assert original.loc[0,'ids__visit_date']=='2020-01-01'
    with pytest.raises(ValueError,match='workbook hash mismatch'):
        apply_manual_corrections(empty,original,corrections,workbook_hashes={'synthetic.xlsx':'b'*64})


def test_exclusion_preserves_each_row_as_separate_nonclinical_group():
    reg,original,r=fixtures();r['decisions']=[action('exclude_from_clinical',['R001','R002'],clinical=False)]
    c,g,n=resolve(r,reg,[original],[],[])
    assert c==[] and n==0 and len(g)==2 and all(not x['clinical'] and len(x['rows'])==1 for x in g)


def test_manual_groups_are_removed_before_automatic_assignment(tmp_path,monkeypatch):
    """Stub the automatic assigner; assert exact row conservation and explicit anchor."""
    import types
    import hashlib
    from _internal.visit_review import private_json,sha256
    from _internal.manual_episode_adjudications import apply_episode_adjudications
    mod=types.ModuleType('_internal.s08c_clinical_episode_map.preparation')
    mod._stable_id=lambda prefix,pid,ids:prefix+hashlib.sha1((str(pid)+'|'+ '|'.join(sorted(map(str,ids)))).encode()).hexdigest()[:12]
    monkeypatch.setitem(sys.modules,mod.__name__,mod)
    reg,original,r=fixtures();r['decisions']=[action('merge',['R002'],['R001'],'R001',clinical=True)]
    c,g,n=resolve(r,reg,[original],[],[])
    raw=tmp_path/'synthetic.xlsx';raw.write_bytes(b'synthetic workbook')
    cp=tmp_path/'manual_corrections.local.json';private_json(cp,{'corrections':c})
    plan=tmp_path/'manual_episode_adjudications.local.json';private_json(plan,dict(schema=1,workbooks={raw.name:sha256(raw)},corrections_sha256=sha256(cp),groups=g))
    units=original.assign(patient_id='X',collection_date=pd.to_datetime(original['ids__visit_date']),interval_name=['Initial','15D','Other'])
    calls=[]
    def assigner(df,**kwargs):
        calls.append(df.row_id_raw.tolist())
        result=df.assign(clinical_episode_id='EP_auto',representative_interval='Other',representative_date=df.collection_date,clinical_visit=True,visit_type='clinical_episode',assignment_rule='auto',merge_rule='auto',merge_stage='auto',manual_review_required=False,manual_review_reason='',optional_cluster_id='',optional_adjudication='',episode_precedence=0)
        result.attrs={'performance_metrics':{'metadata_signatures_seconds':0.0,'episode_assignment_seconds':0.0},'merge_decision_audit':pd.DataFrame()}
        return result
    result=apply_episode_adjudications(units,assigner,plan,tmp_path)
    assert calls==[['15D_0000003']]
    manual=result.loc[result.assignment_rule.eq('manual_merge')]
    assert len(manual)==2 and manual.clinical_episode_id.nunique()==1 and manual.representative_date.eq(pd.Timestamp('2020-01-01')).all()
    assert set(result.row_id_raw)==set(units.row_id_raw)
    pd.testing.assert_series_equal(result.set_index('row_id_raw').collection_date.sort_index(),units.set_index('row_id_raw').collection_date.sort_index())
    changed=units.copy();changed.loc[0,'collection_date']=pd.Timestamp('2021-01-01')
    with pytest.raises(ValueError,match='Invalid adjudicated group'):apply_episode_adjudications(changed,assigner,plan,tmp_path)


def test_exported_real_patient_identity_is_required():
    reg,_,review=fixtures()
    decision=action('exclude_from_clinical',['R001'],clinical=False)
    review['decisions']=[decision]
    assert validate_export(review,reg)[0][1][0]['patient_id']=='X'
    decision['patient_id']='different'
    with pytest.raises(ValueError): validate_export(review,reg)
    del decision['patient_id']
    with pytest.raises(ValueError): validate_export(review,reg)
