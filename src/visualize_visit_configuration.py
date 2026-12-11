#!/usr/bin/env python3
"""Explore original visit intervals, dates and form presence in a private offline HTML.

Place in eda_sjd/src/ and run without arguments using the EDA Python environment.
This script never reconstructs or writes canonical data.
"""
from __future__ import annotations

import json
import csv
import os
from pathlib import Path
import re

import pandas as pd
from plotly.offline import get_plotlyjs
from _internal.visit_review import SCHEMA, fingerprint, patient_aliases, snapshot_id, private_json, read_json
from _internal.visit_score_review import add_score_review, COLS

EDITOR_JS = Path(__file__).resolve().parent / '_internal' / 'visit_review_timeline.js'
SCORE_JS = EDITOR_JS.with_name('visit_score_review.js')


STEM = 'visualize_visit_configuration'


def day(value):
    return None if pd.isna(value) else pd.Timestamp(value).strftime('%Y-%m-%d')


def interval_kind(label):
    label = str(label).strip().casefold()
    if re.search(r'\b15\s*d\b', label):
        return '15D'
    if 'optional' in label:
        return 'Optional'
    if 'ccgo' in label:
        return 'CCGO'
    return 'Principal / other'


def build_payload(source, mapping, manifest, sjd, roster, data_columns, has_information, all_spine=None, registry_rows=None):
    """Build only dates, labels, episode links and counts of present form fields."""
    required = {'patient_id', 'row_id_raw', 'clinical_episode_id', 'assignment_rule', 'merge_stage'}
    if not required.issubset(mapping):
        raise ValueError('Canonical row map lacks required columns.')
    if source.row_id_raw.duplicated().any() or mapping.row_id_raw.duplicated().any():
        raise ValueError('Source and row map must have unique raw row keys.')
    if set(source.row_id_raw) != set(mapping.row_id_raw):
        raise ValueError('Source and canonical row map are from different snapshots.')
    if 'patient_id' not in roster or 'patient_id' not in sjd:
        raise ValueError('Canonical longitudinal cohort inputs lack patient_id.')
    cohort = set(sjd.patient_id.dropna()) & set(roster.patient_id.dropna())
    if not cohort or not cohort.issubset(set(source.patient_id)):
        raise ValueError('Longitudinal roster and EDA snapshot are inconsistent.')
    if manifest.duplicated(['patient_id', 'clinical_episode_id']).any():
        raise ValueError('Manifest keys are not unique.')
    meta = source[['patient_id', 'row_id_raw', 'collection_date', 'interval_name']].copy()
    meta['_pos'] = range(len(meta))
    meta = meta.merge(mapping[list(sorted(required))], on=['patient_id', 'row_id_raw'], how='left', validate='one_to_one')
    if meta.clinical_episode_id.isna().any():
        raise ValueError('Canonical row map failed to match source patient and row keys.')
    meta = meta.merge(manifest[['patient_id', 'clinical_episode_id', 'clinical_anchor_date', 'clinical_visit', 'episode_span_days']],
                      on=['patient_id', 'clinical_episode_id'], how='left', validate='many_to_one', indicator=True)
    if not meta['_merge'].eq('both').all():
        raise ValueError('A mapped source row has no canonical episode manifest.')
    # Only prefixed, nontechnical source fields, with the same missing-value rules as 08c.
    groups = {}
    for col in data_columns(source):
        if '__' not in col:
            continue
        prefix, leaf = col.split('__', 1)
        if not prefix or re.search(r'(^|_)(mrn|patient_id|patient_record_number|name|address|email|phone|ssn|birth)(_|$)', leaf, re.I):
            continue
        groups.setdefault(prefix, []).append(col)
    if not groups:
        raise ValueError('No form-prefix groups were found in the original source.')
    names = sorted(groups)
    counts = pd.DataFrame({g: sum((has_information(source[c]).astype('int32') for c in groups[g]), start=pd.Series(0, index=source.index, dtype='int32')) for g in names})
    nfields = {g: len(groups[g]) for g in names}
    base_source = all_spine if all_spine is not None else sjd
    baselines = {}
    if {'is_clinical_baseline','clinical_anchor_date'}.issubset(base_source):
        base = base_source.loc[base_source.is_clinical_baseline.fillna(False).astype(bool)]
        if base.patient_id.duplicated().any():
            raise ValueError('More than one canonical baseline per patient.')
        baselines = {r.patient_id: day(r.clinical_anchor_date) for r in base.itertuples()}
    # Display real canonical patient IDs in this authorized local report; retain internal row aliases.
    people = sorted(cohort, key=str) + sorted(set(source.patient_id)-cohort, key=str)
    out = []
    for pid, alias in patient_aliases(people).items():
        patient = meta.loc[meta.patient_id.eq(pid)].sort_values(['collection_date','_pos'], na_position='last')
        episode_aliases = {eid: f'E{j:03d}' for j,eid in enumerate(patient.clinical_episode_id.unique(), 1)}
        events = []
        for j, (_, row) in enumerate(patient.iterrows(), 1):
            label = str(row.interval_name) if pd.notna(row.interval_name) and str(row.interval_name).strip() else '(missing interval)'
            vector = counts.iloc[int(row['_pos'])]
            present = {str(k): int(v) for k,v in vector.items() if v > 0}
            if registry_rows is not None:
                src = source.iloc[int(row['_pos'])]
                def scalar(name):
                    value = src.get(name)
                    return None if pd.isna(value) else str(value)
                registry_rows.append(dict(patient=alias, record=f'R{j:03d}', patient_id=str(pid),
                    raw_id=str(row.row_id_raw), source_protocol=scalar('source_protocol'),
                    source_file=scalar('source_file'), original_patient=scalar('ids__patient_record_number'),
                    interval=label, date=day(row.collection_date), episode=episode_aliases[row.clinical_episode_id], canonical_episode_id=str(row.clinical_episode_id)))
            events.append(dict(id=f'R{j:03d}', date=day(row.collection_date), interval=label,
                               kind=interval_kind(label), episode=episode_aliases[row.clinical_episode_id],
                               anchor=day(row.clinical_anchor_date), clinical=bool(row.clinical_visit) if pd.notna(row.clinical_visit) else None,
                               span=None if pd.isna(row.episode_span_days) else int(row.episode_span_days),
                               rule='' if pd.isna(row.assignment_rule) else str(row.assignment_rule),
                               stage='' if pd.isna(row.merge_stage) else str(row.merge_stage), groups=present))
        out.append(dict(id=alias, patient_id=str(pid), longitudinal=pid in cohort, baseline=baselines.get(pid), events=events))
    labels = sorted({e['interval'] for p in out for e in p['events']}, key=str.casefold)
    return dict(patients=out, intervals=labels, groups=names, group_fields=nfields,
                counts=dict(patients=len(out), longitudinal=len(cohort), records=len(source), undated=int(source.collection_date.isna().sum())))


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Original visit explorer</title>
<style>
:root{color-scheme:light;--ink:#18253a;--muted:#617084;--line:#dfe6ef;--blue:#244b74;--bg:#f4f7fb}*{box-sizing:border-box}body{margin:0;background:var(--bg);font-family:system-ui,-apple-system,sans-serif;color:var(--ink);font-size:14px}header{background:#19354f;color:#fff;padding:24px max(24px,calc((100vw - 1460px)/2));}h1{font-size:26px;margin:0 0 8px}h2{font-size:19px;margin:0 0 10px}h3{font-size:15px;margin:0 0 8px}p{line-height:1.5;margin:7px 0}main{max-width:1500px;margin:auto;padding:20px}section{background:#fff;border:1px solid var(--line);border-radius:12px;margin:0 0 18px;padding:18px}.muted{color:var(--muted);font-size:13px}.toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin:12px 0}.field{display:flex;flex-direction:column;gap:5px}label{font-size:12px;font-weight:650}select,input,button{font:inherit;padding:8px 10px;border:1px solid #c8d4e2;border-radius:6px;background:white;color:var(--ink)}button{cursor:pointer}button:hover{background:#edf3fa}button:disabled{opacity:.4;cursor:default}.kpis{display:flex;gap:22px;flex-wrap:wrap;margin:10px 0}.kpi{border-left:3px solid #5585ac;padding-left:12px}.kpi b{font-size:21px;display:block}.legend{display:flex;flex-wrap:wrap;gap:9px 15px;max-height:150px;overflow:auto;border:1px solid var(--line);padding:10px;border-radius:6px}.legend span{display:inline-flex;align-items:center;gap:6px;font-size:12px}.swatch{width:11px;height:11px;display:inline-block;border-radius:2px}.scroll{overflow:auto;max-height:600px;border:1px solid var(--line);border-radius:6px}.plot-scroll{overflow-x:auto}.detail-grid{display:grid;grid-template-columns:minmax(0,1fr);gap:12px}.notice{padding:10px 12px;background:#edf3fa;border-radius:6px}.chart{width:100%;min-height:240px}table{border-collapse:separate;border-spacing:0;min-width:100%;font-size:12px}th,td{padding:8px 10px;border-bottom:1px solid var(--line);border-right:1px solid #edf1f6;text-align:left;white-space:nowrap}thead th{background:#eaf0f7;position:sticky;top:0;z-index:2}tbody tr:hover{background:#f1f6fc}tr.sel{background:#e3effd}td:first-child,th:first-child{position:sticky;left:0;background:#fff;z-index:1}thead th:first-child{background:#eaf0f7;z-index:3}.matrix td{text-align:center;min-width:82px;cursor:pointer}.matrix th:first-child{min-width:230px;text-align:left}.matrix .empty{color:#a7b0bc;background:#f2f4f7}.matrix .selected-col{outline:2px solid #19354f;outline-offset:-2px}.tag{padding:2px 6px;border-radius:4px;background:#eef2f8;font-size:12px}.patient-title{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.footer{font-size:12px;color:var(--muted);padding:8px 0 28px}.group-dot{width:10px;height:10px;display:inline-block;margin-right:6px;border-radius:50%}#selectedInfo{overflow-wrap:anywhere}.matrix th{vertical-align:bottom}#detail{min-width:680px} @media(max-width:700px){main{padding:9px}section{padding:12px}header{padding:18px}h1{font-size:21px}}
.review-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px}.review-list{max-height:245px;overflow:auto;border:1px solid var(--line);padding:8px;border-radius:6px}.review-list label{display:block;font-weight:400;padding:5px 2px;cursor:pointer}.review-list input{margin-right:8px}textarea{font:inherit;width:100%;min-height:65px;border:1px solid #c8d4e2;border-radius:6px;padding:8px}.primary{background:#244b74;color:white;border-color:#244b74}.primary:hover{background:#19354f}.review-error{color:#a22727;font-weight:600}.review-ok{color:#23684a;font-weight:600}.review-note{border-left:3px solid #cc9839;padding:8px 12px;background:#fff9ec}.review-list .picked{background:#e8f1fd}.review-item{padding:8px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;gap:8px;align-items:center}.review-item p{margin:2px 0}.review-item button{flex-shrink:0}.review-header{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap} .score-present{background:#e8f4ed;color:#175438;font-weight:650}.score-missing{background:#f5e9e2;color:#92400e}.score-baseline td{border-bottom:2px solid #2563eb}.score-panel{margin:16px 0;padding:14px;border:1px solid #d6e2ed;border-radius:8px;background:#fbfdff}.score-panel h3{margin-top:16px}.score-panel .scroll{max-height:420px} </style><script>__PLOTLY__</script></head>
<body><header><h1>Visit configuration explorer</h1><p>Original records · protocol intervals · actual dates · canonical assignment · form availability</p><p style="font-size:12px;opacity:.85">AUTHORIZED LOCAL USE ONLY — contains real patient identifiers and clinical dates. Do not share or publish.</p></header>
<main><section><h2>1. Cohort overview</h2><div id="totals" class="kpis"></div><p class="muted">Each horizontal line represents a patient. Each marker is an original record. Select a marker or patient to inspect dates and form availability. Undated records remain available in the detail table.</p>
<div class="toolbar"><div class="field"><label for="cohort">Population</label><select id="cohort"><option value="score">Unclassifiable clinical baseline (focused review)</option><option value="long">Longitudinal cohort</option><option value="all">All EDA patients</option></select></div><div class="field"><label for="axis">Time axis</label><select id="axis"><option value="calendar">Calendar date</option><option value="relative">Days from first patient record</option></select></div><div class="field"><label for="color">Color</label><select id="color"><option value="interval">Original interval</option><option value="episode">Canonical episode (local color)</option></select></div><div class="field"><label for="size">Patients per page</label><select id="size"><option>15</option><option selected>25</option><option>40</option></select></div><button id="prev">◀ Previous page</button><button id="next">Next page ▶</button><span id="page" class="muted"></span></div>
<div class="toolbar"><div class="field"><label for="patient">Go to patient</label><select id="patient"></select></div><div class="field"><label for="intervalFilter">Filter intervals</label><select id="intervalFilter"><option value="*">All intervals</option></select></div><button id="clear">Reset view</button></div>
<div class="notice">Shapes: ● principal / other &nbsp; ◆ Optional &nbsp; ▲ 15D &nbsp; ■ CCGO. Interval colors are consistent across patients. Episode colors are patient-specific.</div><div id="overview" class="chart"></div><div id="legend" class="legend"></div></section>
<section id="patientSection"><div class="patient-title"><h2 id="patientTitle">2. Patient detail</h2><span id="patientBadge" class="tag"></span></div><div class="toolbar"><button id="patientPrevious">← Previous patient</button><strong id="patientPosition"></strong><button id="patientNext">Next patient →</button></div><div id="patientStats" class="kpis"></div><p class="muted">Rows represent original intervals. Records with identical dates and intervals are slightly offset vertically. The dashed vertical line marks the canonical baseline. Saved review decisions appear as a preview.</p><div class="notice"><strong>Direct timeline editing</strong><p>Click records to select or deselect them. Drag a point onto another to propose a single visit, or switch to Change date and drag horizontally. Original dates are preserved unless you explicitly save a date correction. Green points are grouped; gray crosses are excluded; blue outlines are selected.</p></div><div class="toolbar"><div class="field"><label for="dragMode">Drag mode</label><select id="dragMode"><option value="group">Group records</option><option value="date">Change date</option></select></div><strong id="quickCount">0 selected</strong><button id="quickClear">Clear selection</button><div class="field"><label for="quickAnchor">Visit anchor</label><select id="quickAnchor"></select></div><div class="field"><label for="quickClinical">Visit type</label><select id="quickClinical"><option value="true">Clinical visit</option><option value="false">Nonclinical visit</option></select></div><button id="quickGroup" class="primary">Group as one visit</button><button id="quickSeparate">Keep as independent visit</button><button id="quickDiscard">Exclude selected</button></div><div class="toolbar"><div class="field"><label for="quickDate">Corrected original date</label><input id="quickDate" type="date"></div><button id="quickDateSave">Save date correction</button><div class="field" style="flex:1"><label for="quickReason">Reason (optional; default manual-review note)</label><input id="quickReason" placeholder="Clinical or source evidence"></div></div><p id="quickStatus" role="status"></p><div id="scorePanel" class="score-panel"><h2>ESSDAI &amp; ESSPRI review</h2><div id="scoreKpis" class="kpis"></div><p class="muted">Canonical scores from finalized episodes. Open diamonds = nonclinical episodes; large markers = baseline; dotted lines = classification thresholds. Click a marker to select its original records. Missing values are not zeros.</p><div id="scoreTimeline"></div><h3>Complementary episodes near baseline</h3><div class="toolbar"><div class="field"><label for="scoreWindow">Absolute anchor distance (visual filter only)</label><select id="scoreWindow"><option value="14" selected>14 days</option><option value="30">30 days</option><option value="60">60 days</option><option value="90">90 days</option><option value="180">180 days</option><option value="365">365 days</option><option value="999999">All dates</option></select></div></div><p class="muted">Signed days are relative to the clinical baseline anchor. A complementary score does not establish shared visit identity. Select both complete episodes to inspect or explicitly group them using the controls above.</p><div class="scroll"><table id="scoreCandidates"></table></div><h3>Canonical episode score matrix</h3><div class="scroll"><table id="scoreEpisodes"></table></div><h3>Original record score evidence</h3><div class="toolbar"><select id="scoreRawMode"><option value="scores">Records with recorded scores or selected</option><option value="all">All source records</option></select><button type="button" onclick="document.getElementById('quickGroup').scrollIntoView({block:'center'})">Go to grouping controls</button></div><p class="muted">Source collection dates after approved corrections; not necessarily instrument administration dates. Legacy and revised ESSDAI totals are shown separately. Canonical totals may be derived in 09d. Click a row to toggle selection.</p><div class="scroll"><table id="scoreRaw"></table></div><p id="scoreSelection" class="notice"></p></div><div class="plot-scroll"><div id="detail" class="chart"></div></div><div id="selectedInfo" class="notice">Select a record.</div><h3 style="margin-top:16px">Original records and dates</h3><div class="scroll"><table id="eventTable"></table></div></section>
<section id="reviewSection"><div class="review-header"><h2>3. Saved decisions and advanced editor · <span id="reviewPatient"></span></h2><span id="reviewCount" class="tag"></span></div><p class="muted">Use this advanced editor to inspect or edit saved decisions. The JSON contains real patient IDs, exact record references and a snapshot fingerprint. No dataset is changed in the browser.</p><div class="toolbar"><div class="field"><label>Action</label><select id="reviewAction"><option value="exclude_from_clinical">Exclude from clinical analysis (retain source data)</option><option value="merge">Merge with target records</option><option value="keep_separate">Keep as independent visit</option><option value="set_anchor_date">Define group and anchor</option><option value="correct_date">Correct original date</option></select></div><button id="pickChosen">Add selected record</button><button id="pickInterval">Select same interval</button><button id="pickEpisode">Select canonical episode</button><button id="clearPick">Clear selection</button></div><div class="review-grid"><div><h3>Source records (explicit selection)</h3><div class="review-list" id="sourcePick"></div></div><div id="targetWrap"><h3>Target records (merge only)</h3><div class="review-list" id="targetPick"></div></div></div><div class="toolbar"><div class="field" id="anchorWrap"><label>Anchor: actual dated record</label><select id="anchorPick"></select></div><div class="field" id="clinicalWrap"><label>Resulting visit type</label><select id="clinicalPick"><option value="true">Clinical visit</option><option value="false">Partial / nonclinical visit</option></select></div><div class="field" id="dateWrap"><label>Corrected original date</label><input type="date" id="newDate"></div></div><label for="reviewReason">Reason (required in advanced editor)</label><textarea id="reviewReason" placeholder="Clinical evidence, CCGO sample, date error, etc."></textarea><div class="toolbar"><button class="primary" id="addDecision">Save decision</button><button id="cancelEdit" hidden>Cancel editing</button><span id="reviewStatus" role="status"></span></div><h3>Saved decisions</h3><div class="review-list" id="decisions"></div><div class="toolbar"><button class="primary" id="downloadReview">Download visit_review.local.json</button><label>Import JSON from the same snapshot <input type="file" id="loadReview" accept="application/json,.json"></label></div><p class="muted">Export before closing the page. Decisions remain local and must be validated by the resolver. Grouping does not change original dates. Use a separate date correction for source errors.</p></section><section><h2>4. Form availability</h2><p class="muted">A form group is the prefix before <code>__</code>. For example, <code>essdai__essdai_total</code> belongs to <code>essdai</code>. Colored cells indicate observed fields; counts are not clinical scores. The denominator is the number of analytic fields. Observed zero or negative values are not automatically missing.</p><div class="toolbar"><div class="field"><label for="groupSearch">Search form group</label><input id="groupSearch" placeholder="essdai, esspri, sf36…"></div><div class="field"><label for="groupsMode">Forms</label><select id="groupsMode"><option value="present">Present for this patient</option><option value="all">All groups</option></select></div><div class="field"><label for="matrixMode">Cells</label><select id="matrixMode"><option value="count">Number of observed fields</option><option value="binary">Presence / absence</option></select></div></div><div class="scroll"><table id="matrix" class="matrix"></table></div></section><div class="footer">Real patient identifiers; Rxxx / Exxx are local record and episode references. No clinical field values are included. Identifiers and dates are sensitive. Review previews do not reconstruct canonical datasets.</div></main>
<script type="application/json" id="payload">__DATA__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('payload').textContent), $=id=>document.getElementById(id);
const palette=['#1f77b4','#e17c05','#2ca02c','#9467bd','#d62728','#17a2b8','#8c564b','#e377c2','#657786','#bcbd22','#005f73','#9b2226','#3d5a80','#7f5539','#2a9d8f','#6a4c93','#a44a3f','#0077b6','#8a9b0f','#c44569'];
const hue=i=>`hsl(${Math.round((i*137.508)%360)},62%,42%)`;
const intervalColors=Object.fromEntries(DATA.intervals.map((x,i)=>[x,palette[i]||hue(i)]));
const groupColors=Object.fromEntries(DATA.groups.map((x,i)=>[x,palette[i]||hue(i)]));
const symbols={'Principal / other':'circle','Optional':'diamond','15D':'triangle-up','CCGO':'square'};
const cfg={responsive:true,displaylogo:false,scrollZoom:true,modeBarButtonsToRemove:['lasso2d','select2d','toImage']};
let page=0, selected=DATA.patients.find(p=>p.longitudinal)||DATA.patients[0], chosen=null;
const escape=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const visible=()=>DATA.patients.filter(p=>$('cohort').value==='all'||(p.longitudinal&&($('cohort').value!=='score'||p.score_review?.status.startsWith('Missing'))));
const filtered=p=>p.events.filter(e=>$('intervalFilter').value==='*'||e.interval===$('intervalFilter').value);
const firstDate=p=>p.events.find(e=>e.date)?.date;
const elapsed=(d,first)=>Math.round((Date.parse(d)-Date.parse(first))/86400000);
const xpos=(p,e)=>$('axis').value==='calendar'?e.date:elapsed(e.date,firstDate(p));
const ccolor=e=>$('color').value==='interval'?intervalColors[e.interval]:(palette[(Number(e.episode.slice(1))-1)%palette.length]||'#657786');
const textFor=(p,e)=>`${escape(p.patient_id)} · ${escape(e.id)}<br>${escape(e.date||'Undated')}<br>${escape(e.interval)}<br>${escape(e.kind)} · ${escape(e.episode)}<br>Anchor: ${escape(e.anchor||'N/A')}<br>Span: ${e.span??'N/A'} d<br>Present forms: ${Object.keys(e.groups).length}`;
const axis=()=>({type:$('axis').value==='calendar'?'date':'linear',title:$('axis').value==='calendar'?'Collection date':'Days from first dated record',showgrid:true,gridcolor:'#e8edf3',automargin:true});
function kpis(el,items){el.innerHTML=items.map(([k,v])=>`<div class="kpi"><b>${escape(v)}</b><span class="muted">${escape(k)}</span></div>`).join('')}
function options(){let list=visible();if(!list.length){$('cohort').value='long';list=visible()}if(!list.includes(selected)){selected=list[0];chosen=null} $('patient').replaceChildren(...list.map(p=>new Option(p.patient_id+' · '+(p.score_review?.status||'')+' · '+p.events.length+' records',p.id)));$('patient').value=selected.id;let size=+$('size').value;page=Math.floor(list.indexOf(selected)/size);}
function markerTrace(points){return {type:'scatter',mode:'markers',x:points.map(d=>d.x),y:points.map(d=>d.y),customdata:points.map(d=>[d.p.id,d.e.id]),text:points.map(d=>textFor(d.p,d.e)),hovertemplate:'%{text}<extra></extra>',marker:{size:points.map(d=>d.p===selected?11:9),color:points.map(d=>ccolor(d.e)),symbol:points.map(d=>symbols[d.e.kind]),line:{width:points.map(d=>d.e===chosen?2.5:0.8),color:'#233b50'},opacity:.93},showlegend:false}}
function offsets(events, key){const buckets=new Map();events.forEach(e=>{const k=key(e);if(!buckets.has(k))buckets.set(k,[]);buckets.get(k).push(e)});let m=new Map();for(const a of buckets.values())a.forEach((e,i)=>m.set(e,a.length===1?0:((i/(a.length-1))-.5)*.52));return m}
function legend(events){const labels=$('color').value==='interval'?[...new Set(events.map(e=>e.interval))].sort():[...new Set(events.map(e=>e.episode))].sort();$('legend').innerHTML=labels.map(l=>`<span><i class="swatch" style="background:${$('color').value==='interval'?intervalColors[l]:palette[(Number(l.slice(1))-1)%palette.length]}"></i>${escape(l)}</span>`).join('')||'No hay records para este filtro.'}
function overview(){const list=visible(),size=+$('size').value,n=Math.max(1,Math.ceil(list.length/size));page=Math.max(0,Math.min(page,n-1));const shown=list.slice(page*size,(page+1)*size);$('page').textContent=`Page ${page+1}/${n} · ${shown.length} of ${list.length} patients`;$('prev').disabled=page===0;$('next').disabled=page===n-1;
 const lines={x:[],y:[]},pts=[],shapes=[];shown.forEach((p,i)=>{const ev=filtered(p).filter(e=>e.date),off=offsets(ev,e=>e.date);if(p===selected)shapes.push({type:'rect',xref:'paper',yref:'y',x0:0,x1:1,y0:i-.48,y1:i+.48,fillcolor:'#e8f1fd',line:{width:0},layer:'below'});if(ev.length){let xs=ev.map(e=>xpos(p,e));lines.x.push(xs[0],xs[xs.length-1],null);lines.y.push(i,i,null);ev.forEach(e=>pts.push({p,e,x:xpos(p,e),y:i+off.get(e)}))}});
 const data=[{type:'scatter',mode:'lines',x:lines.x,y:lines.y,line:{color:'#c0ccd9',width:1},hoverinfo:'skip',showlegend:false},markerTrace(pts)];
 // A separate clickable marker for each dated patient, even when filtering hides all records.
 const labelPts=shown.map((p,i)=>({p,i,date:firstDate(p)})).filter(v=>v.date);data.push({type:'scatter',mode:'markers',x:labelPts.map(v=>$('axis').value==='calendar'?v.date:0),y:labelPts.map(v=>v.i),customdata:labelPts.map(v=>[v.p.id,null]),marker:{symbol:'line-ns',size:12,color:'#52697f',opacity:.6},text:labelPts.map(v=>escape(v.p.patient_id)),hovertemplate:'%{text}<extra>Select patient</extra>',showlegend:false});
 const layout={height:Math.max(300,shown.length*33+100),margin:{l:Math.min(380,Math.max(95,...shown.map(p=>p.patient_id.length*8+20))),r:25,t:18,b:65},paper_bgcolor:'white',plot_bgcolor:'white',font:{family:'system-ui',color:'#18253a'},xaxis:axis(),yaxis:{tickmode:'array',tickvals:shown.map((_,i)=>i),ticktext:shown.map(p=>escape(p.patient_id)),range:[shown.length-.5,-.5],fixedrange:true,showgrid:true,gridcolor:'#edf1f6',zeroline:false},shapes,hovermode:'closest',showlegend:false};
 Plotly.react('overview',data,layout,cfg);const graph=$('overview');if(graph.removeAllListeners)graph.removeAllListeners('plotly_click');graph.on('plotly_click',ev=>{const d=ev.points[0]?.customdata;if(d)selectPatient(d[0],d[1],false)});legend(shown.flatMap(filtered));}
function selectPatient(id,rid,movePage=true){const p=DATA.patients.find(q=>q.id===id);if(!p)return;selected=p;chosen=p.events.find(e=>e.id===rid)||null;$('patient').value=p.id;if(movePage)page=Math.floor(visible().indexOf(p)/(+$('size').value));overview();detail();}
function selectRecord(id){selectTimelineRecord(id);}
function detail(){const p=selected,all=filtered(p);if(reviewPatient!==p.id){reviewPatient=p.id;resetEditor();$('quickReason').value='';$('quickDate').value='';quickMessage('');}$('patientTitle').textContent=`2. Patient · ${p.patient_id}`;$('patientBadge').textContent=p.longitudinal?'Longitudinal cohort':'EDA outside longitudinal cohort';kpis($('patientStats'),[['Original records',p.events.length],['Undated',p.events.filter(e=>!e.date).length],['Intervals',new Set(p.events.map(e=>e.interval)).size],['Canonical episodes',new Set(p.events.map(e=>e.episode)).size],['Canonical baseline',p.baseline||'N/A']]);
 drawTimeline();renderScoreReview();
 $('selectedInfo').innerHTML=chosen?`<strong>${escape(chosen.id)} · ${escape(chosen.date||'Undated')} · ${escape(chosen.interval)}</strong><p>Episode ${escape(chosen.episode)} · anchor ${escape(chosen.anchor||'N/A')} · span ${chosen.span??'N/A'} days · ${chosen.clinical===true?'Clinical':chosen.clinical===false?'Nonclinical':'Unclassified'}</p><p>Assignment: ${escape(chosen.rule)} / ${escape(chosen.stage)}</p><p>Forms: ${Object.entries(chosen.groups).map(([g,n])=>`${escape(g)} (${n})`).join(' · ')||'None'}</p>`:'Select a marker, a table row or a matrix cell.';
 $('eventTable').innerHTML='<thead><tr>'+['Record','Original date','Interval','Type','Episode','Anchor','Δ days to anchor','Span','Clinical','Forms','Rule'].map(x=>`<th>${x}</th>`).join('')+'</tr></thead><tbody>'+all.map(e=>`<tr data-rid="${e.id}" class="${sourceRows.has(e.id)?'sel':''}" style="cursor:pointer"><td>${e.id}</td><td>${escape(e.date||'Undated')}</td><td><i class="group-dot" style="background:${ccolor(e)}"></i>${escape(e.interval)}</td><td>${escape(e.kind)}</td><td>${e.episode}</td><td>${escape(e.anchor||'N/A')}</td><td>${e.date&&e.anchor?elapsed(e.date,e.anchor):'N/A'}</td><td>${e.span??'N/A'}</td><td>${e.clinical===true?'Yes':e.clinical===false?'No':'N/A'}</td><td>${Object.keys(e.groups).length}</td><td>${escape(e.rule)}</td></tr>`).join('')+'</tbody>';
 $('eventTable').querySelectorAll('[data-rid]').forEach(r=>r.onclick=()=>selectRecord(r.dataset.rid));matrix();renderReview();}
function matrix(){const events=filtered(selected),query=$('groupSearch').value.trim().toLowerCase();const groups=DATA.groups.filter(g=>g.toLowerCase().includes(query)&&($('groupsMode').value==='all'||events.some(e=>e.groups[g])));const binary=$('matrixMode').value==='binary';$('matrix').innerHTML='<thead><tr><th>Form group (field count)</th>'+events.map(e=>`<th class="${sourceRows.has(e.id)?'selected-col':''}" title="${escape(e.interval)}"><i class="group-dot" style="background:${ccolor(e)}"></i>${e.id}<br>${escape(e.date||'Undated')}<br>${e.episode}</th>`).join('')+'</tr></thead><tbody>'+groups.map(g=>`<tr><th><i class="group-dot" style="background:${groupColors[g]}"></i>${escape(g)} (${DATA.group_fields[g]})</th>`+events.map(e=>{const n=e.groups[g]||0;return `<td data-rid="${e.id}" class="${n?'':'empty'} ${sourceRows.has(e.id)?'selected-col':''}" style="${n?'background:'+groupColors[g]+';color:white;font-weight:600':''}" title="${escape(g)}: ${n}/${DATA.group_fields[g]} · ${escape(e.date||'Undated')} · ${escape(e.interval)}">${n?(binary?'✓':n):'·'}</td>`}).join('')+'</tr>').join('')+'</tbody>';if(!groups.length||!events.length)$('matrix').innerHTML='<tbody><tr><td>No data for this selection.</td></tr></tbody>';$('matrix').querySelectorAll('[data-rid]').forEach(c=>c.onclick=()=>selectRecord(c.dataset.rid));}
let reviewPatient=null, sourceRows=new Set(), targetRows=new Set(), decisions=[], editing=null;
const labels={exclude_from_clinical:'Exclude clinically',merge:'Merge',keep_separate:'Keep independent',set_anchor_date:'Set anchor',correct_date:'Correct date'};
function status(message,ok=false){$('reviewStatus').textContent=message;$('reviewStatus').className=ok?'review-ok':'review-error'}
function recordLabel(e){return `${e.id} · ${e.date||'Undated'} · ${e.interval} · ${e.episode} · ${Object.keys(e.groups).length} forms`}
function resetEditor(){sourceRows.clear();targetRows.clear();editing=null;$('reviewReason').value='';$('newDate').value='';$('clinicalPick').value='true';$('cancelEdit').hidden=true;$('addDecision').textContent='Save decision';status('')}
function renderReview(){if(reviewPatient!==selected.id){reviewPatient=selected.id;resetEditor()}$('reviewPatient').textContent=selected.patient_id;const a=$('reviewAction').value;const merge=a==='merge', anchor=!['exclude_from_clinical','correct_date'].includes(a);$('targetWrap').hidden=!merge;$('anchorWrap').hidden=!anchor;$('clinicalWrap').hidden=!anchor;$('dateWrap').hidden=a!=='correct_date';
 for(const [key,set,other] of [['sourcePick',sourceRows,targetRows],['targetPick',targetRows,sourceRows]]){const el=$(key);el.replaceChildren(...selected.events.map(e=>{const l=document.createElement('label'),c=document.createElement('input');c.type='checkbox';c.checked=set.has(e.id);c.onchange=()=>{if(c.checked){set.add(e.id);other.delete(e.id)}else set.delete(e.id);detail()};l.append(c,document.createTextNode(recordLabel(e)));if(e===chosen)l.className='picked';return l}));}
 const prior=$('anchorPick').value;let candidates=selected.events.filter(e=>(merge?targetRows:sourceRows).has(e.id)&&e.date);$('anchorPick').replaceChildren(new Option('Select anchor record',''),...candidates.map(e=>new Option(recordLabel(e),e.id)));if(candidates.some(e=>e.id===prior))$('anchorPick').value=prior;
 $('reviewCount').textContent=`${sourceRows.size} source · ${merge?targetRows.size:0} target · ${decisions.length} decisions`;renderDecisions();syncQuick()}
function renderDecisions(){const el=$('decisions');el.replaceChildren();if(!decisions.length){el.textContent='No saved decisions yet.';return}decisions.forEach((d,i)=>{const row=document.createElement('div');row.className='review-item';const box=document.createElement('div');const title=document.createElement('strong');title.textContent=`${i+1}. ${d.patient_id} · ${labels[d.action]||d.action} · ${d.rows.join(', ')}${d.target_rows.length?' → '+d.target_rows.join(', '):''}`;const txt=document.createElement('p');txt.textContent=`${d.correct_date||d.anchor_row||''} · ${d.reason}`;box.append(title,txt);const edit=document.createElement('button');edit.textContent='Edit';edit.onclick=()=>{if(!$('patient').querySelector(`option[value="${d.patient}"]`)){$('cohort').value='all';options()}selectPatient(d.patient,null);editing=i;$('reviewAction').value=d.action;sourceRows=new Set(d.rows);targetRows=new Set(d.target_rows);$('newDate').value=d.correct_date||'';$('reviewReason').value=d.reason;$('clinicalPick').value=String(d.clinical??true);detail();$('anchorPick').value=d.anchor_row||'';$('cancelEdit').hidden=false;$('addDecision').textContent='Update decision';$('reviewSection').scrollIntoView({block:'start'})};const del=document.createElement('button');del.textContent='Delete';del.onclick=()=>{decisions.splice(i,1);resetEditor();detail()};row.append(box,edit,del);el.append(row)})}
function validateDecisions(ds){if(!Array.isArray(ds))throw Error('Invalid decision list');const seen=new Set(),dates=new Set();for(const d of ds){const p=DATA.patients.find(p=>p.id===d.patient);if(!p||p.patient_id!==d.patient_id||!labels[d.action]||!Array.isArray(d.rows)||!d.rows.length||!Array.isArray(d.target_rows)||typeof d.reason!=='string'||!d.reason.trim()||d.reason.length>1000)throw Error('Incomplete decision');const rs=d.rows.concat(d.target_rows);if(new Set(rs).size!==rs.length||rs.some(r=>!p.events.some(e=>e.id===r)))throw Error('Missing or repeated records');if(d.action==='correct_date'){if(!/^\d{4}-\d{2}-\d{2}$/.test(d.correct_date||'')||d.target_rows.length||d.anchor_row!==null||d.clinical!==null)throw Error('Incomplete date correction');if(d.rows.some(r=>!p.events.find(e=>e.id===r).date))throw Error('Undated record: review original source');}else{if(d.correct_date!==null||(d.action==='merge')!==Boolean(d.target_rows.length))throw Error('Invalid target');if(d.action==='exclude_from_clinical'){if(d.anchor_row!==null||d.clinical!==false)throw Error('Invalid exclusion')}else if(!(d.action==='merge'?d.target_rows:d.rows).includes(d.anchor_row)||!p.events.find(e=>e.id===d.anchor_row)?.date||typeof d.clinical!=='boolean')throw Error('Choose a dated anchor and clinical status');}const set=d.action==='correct_date'?dates:seen;for(const r of rs){const k=d.patient+'/'+r;if(set.has(k))throw Error('Overlapping decisions: combine records in one decision');set.add(k)}}}
function pick(rows){rows.forEach(e=>{sourceRows.add(e.id);targetRows.delete(e.id)});detail()}
$('reviewAction').onchange=()=>{if($('reviewAction').value!=='merge')targetRows.clear();renderReview()};$('pickChosen').onclick=()=>chosen?pick([chosen]):status('Select a record in the chart or table');$('pickInterval').onclick=()=>chosen?pick(selected.events.filter(e=>e.interval===chosen.interval)):status('Select a record first');$('pickEpisode').onclick=()=>chosen?pick(selected.events.filter(e=>e.episode===chosen.episode)):status('Select a record first');$('clearPick').onclick=()=>{resetEditor();detail()};$('cancelEdit').onclick=()=>{resetEditor();detail()};
$('addDecision').onclick=()=>{const a=$('reviewAction').value,d={patient:selected.id,patient_id:selected.patient_id,action:a,rows:[...sourceRows].sort(),target_rows:a==='merge'?[...targetRows].sort():[],anchor_row:['exclude_from_clinical','correct_date'].includes(a)?null:($('anchorPick').value||null),correct_date:a==='correct_date'?$('newDate').value:null,reason:$('reviewReason').value.trim(),clinical:a==='correct_date'?null:a==='exclude_from_clinical'?false:$('clinicalPick').value==='true'};try{const proposed=decisions.slice();const checked=scoreReplacement(d);if(editing===null)proposed.push(checked);else proposed[editing]=checked;validateDecisions(proposed);decisions=proposed;resetEditor();detail();status('Decision saved. Export JSON when finished.',true)}catch(e){status(e.message)}};
$('downloadReview').onclick=()=>{try{validateDecisions(decisions);const blob=new Blob([JSON.stringify({schema:DATA.review_schema,snapshot:DATA.snapshot,decisions},null,2)+'\n'],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='visit_review.local.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);status('JSON prepared for download.',true)}catch(e){status(e.message)}};
$('loadReview').onchange=async()=>{try{const f=$('loadReview').files[0];if(!f)return;const x=JSON.parse(await f.text());if(x.schema!==DATA.review_schema||x.snapshot!==DATA.snapshot)throw Error('JSON belongs to a different snapshot');validateDecisions(x.decisions);if(decisions.length&&!confirm('Replace the current session decisions?'))return;decisions=x.decisions;resetEditor();detail();status('Decisions imported.',true)}catch(e){status(e.message)}finally{$('loadReview').value=''}};
__EDITOR_JS__
__SCORE_JS__
if(!visible().length)$('cohort').value='long';
DATA.intervals.forEach(i=>$('intervalFilter').add(new Option(i,i)));kpis($('totals'),[['EDA patients',DATA.counts.patients],['Longitudinal cohort',DATA.counts.longitudinal],['Source records',DATA.counts.records],['Undated records',DATA.counts.undated],['Unclassifiable baseline',DATA.counts.unclassifiable_baseline??'N/A']]);options();overview();detail();
$('cohort').onchange=()=>{options();overview();detail()};$('size').onchange=()=>{options();overview()};$('axis').onchange=()=>{overview();detail()};$('color').onchange=()=>{overview();detail()};$('intervalFilter').onchange=()=>{chosen=null;overview();detail()};$('patient').onchange=()=>selectPatient($('patient').value,null);$('prev').onclick=()=>{page--;overview()};$('next').onclick=()=>{page++;overview()};$('clear').onclick=()=>{$('intervalFilter').value='*';$('axis').value='calendar';$('color').value='interval';chosen=null;overview();detail()};['groupSearch','groupsMode','matrixMode'].forEach(id=>$(id).addEventListener(id==='groupSearch'?'input':'change',matrix));
</script></body></html>'''


def write_html(path, payload):
    # Prevent JSON script termination, including source labels containing markup.
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    html = HTML.replace('__EDITOR_JS__', EDITOR_JS.read_text(encoding='utf-8')).replace('__SCORE_JS__', SCORE_JS.read_text(encoding='utf-8')).replace('__PLOTLY__', get_plotlyjs()).replace('__DATA__', data)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w', encoding='utf-8') as handle:
        handle.write(html)


def main():
    from common import ROOT, ANALYTIC_DIR, INTERMEDIATE_DIR, REPORTS_DIR, execution, script_output_dir, OutputBatch
    from _internal.s08c_clinical_episode_map.preparation import prepare_visits, _data_columns, has_information
    os.umask(0o077)
    report = script_output_dir(REPORTS_DIR, __file__) / f'{STEM}.html'
    if report.is_symlink() or report.parent.is_symlink():
        raise RuntimeError('Refusing to write a private report to a symlink.')
    if report.exists() and report.stat().st_mode & 0o077:
        raise RuntimeError('Existing report permissions are too broad; restrict to 0600 first.')
    obj = Path(os.environ.get('OBJ1_SJD_ROOT', ROOT.with_name('obj1_sjd'))).expanduser()
    with execution(__file__, mode='EXPLORATION') as monitor:
        monitor.logger.info('Reading canonical inputs (read-only).')
        raw = pd.read_parquet(ANALYTIC_DIR / 'visits_long.parquet')
        source, _ = prepare_visits(raw)
        del raw
        mapping = pd.read_parquet(INTERMEDIATE_DIR / 'clinical_episode_row_map.parquet')
        manifest = pd.read_parquet(ANALYTIC_DIR / 'clinical_episode_manifest.parquet')
        sjd = pd.read_parquet(ANALYTIC_DIR / 'clinical_episode_spine_sjd.parquet', columns=['patient_id','clinical_episode_id','clinical_anchor_date','is_clinical_baseline'])
        all_path = ANALYTIC_DIR / 'clinical_episode_spine_all.parquet'
        all_spine = pd.read_parquet(all_path, columns=['patient_id','clinical_episode_id','clinical_anchor_date','is_clinical_baseline']) if all_path.is_file() else None
        roster = pd.read_csv(obj / 'data/raw/list_ids_longitudinal.csv', usecols=['patient_id'])
        registry_rows = []
        payload = build_payload(source, mapping, manifest, sjd, roster, _data_columns, has_information, all_spine, registry_rows)
        final_path = ANALYTIC_DIR / 'visits_long_collapsed_by_clinical_episode_codebook_corrected.parquet'
        finalized = pd.read_parquet(final_path, columns=['patient_id','clinical_episode_id','clinical_anchor_date','clinical_visit',*COLS])
        active_path = ROOT / 'data_raw' / 'manual_episode_adjudications.local.json'
        active_groups = read_json(active_path)['groups'] if active_path.is_file() else []
        add_score_review(payload, source, finalized, all_spine if all_spine is not None else sjd, registry_rows, active_groups)
        private_dir = ROOT / 'data_raw' / 'visit_review_private'
        paths = {'visits': ANALYTIC_DIR / 'visits_long.parquet',
                 'mapping': INTERMEDIATE_DIR / 'clinical_episode_row_map.parquet',
                 'manifest': ANALYTIC_DIR / 'clinical_episode_manifest.parquet', 'finalized': final_path,
                 'sjd': ANALYTIC_DIR / 'clinical_episode_spine_sjd.parquet',
                 'all': all_path, 'roster': obj / 'data/raw/list_ids_longitudinal.csv',
                 'corrections': ROOT / 'data_raw' / 'manual_corrections.local.json',
                 'adjudications': ROOT / 'data_raw' / 'manual_episode_adjudications.local.json'}
        for filename in {r['source_file'] for r in registry_rows}:
            if not filename or Path(filename).name != filename:
                raise ValueError('Cannot resolve original source workbook safely.')
            paths['workbook:' + filename] = ROOT / 'data_raw' / filename
            if not paths['workbook:' + filename].is_file():
                raise ValueError('Original workbook missing; cannot establish stable local identity.')
        if any(not r['original_patient'] or not r['source_protocol'] for r in registry_rows):
            raise ValueError('Missing original patient or source protocol in the input.')
        hashes = fingerprint(paths)
        snapshot = snapshot_id(hashes, registry_rows)
        payload.update(snapshot=snapshot, review_schema=SCHEMA)
        registry = dict(schema=SCHEMA, snapshot=snapshot, hashes=hashes,
                        paths={k:str(v) for k,v in paths.items()}, rows=registry_rows)
        if private_dir.is_symlink(): raise ValueError('Private directory cannot be a symlink.')
        private_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        private_dir.chmod(0o700)
        private_json(private_dir / 'registry.json', registry)
        # Direct crosswalk for authorized local inspection; row identities remain in the private registry.
        crosswalk = private_dir / 'patient_alias_crosswalk.csv'
        if crosswalk.is_symlink(): raise ValueError('Crosswalk cannot be a symlink.')
        identities = sorted({(r['patient'],r['patient_id'],r['original_patient']) for r in registry_rows})
        with os.fdopen(os.open(crosswalk, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600), 'w', encoding='utf-8', newline='') as handle:
            os.fchmod(handle.fileno(), 0o600)
            writer = csv.writer(handle); writer.writerow(['alias','patient_id','ids__patient_record_number']); writer.writerows(identities)
        monitor.logger.info('Private alias registry and crosswalk generated.')
        monitor.counts.update(patients=payload['counts']['patients'], records=payload['counts']['records'], variables=sum(payload['group_fields'].values()))
        monitor.results.update(longitudinal_patients=payload['counts']['longitudinal'], undated_records=payload['counts']['undated'], unclassifiable_baseline=payload['counts']['unclassifiable_baseline'], form_groups=len(payload['groups']))
        with OutputBatch() as batch:
            batch.stage(report, 'reports', lambda p: write_html(p, payload))
            batch.publish()
        monitor.logger.info('Private offline HTML: %s', report)
        monitor.logger.info('Canonical datasets unchanged by this script.')


if __name__ == '__main__':
    main()
