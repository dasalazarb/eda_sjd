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
from _internal.visit_review import SCHEMA, fingerprint, snapshot_id, private_json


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
    for i, pid in enumerate(people, 1):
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
                registry_rows.append(dict(patient=f'P{i:03d}', record=f'R{j:03d}', patient_id=str(pid),
                    raw_id=str(row.row_id_raw), source_protocol=scalar('source_protocol'),
                    source_file=scalar('source_file'), original_patient=scalar('ids__patient_record_number'),
                    interval=label, date=day(row.collection_date), episode=episode_aliases[row.clinical_episode_id]))
            events.append(dict(id=f'R{j:03d}', date=day(row.collection_date), interval=label,
                               kind=interval_kind(label), episode=episode_aliases[row.clinical_episode_id],
                               anchor=day(row.clinical_anchor_date), clinical=bool(row.clinical_visit) if pd.notna(row.clinical_visit) else None,
                               span=None if pd.isna(row.episode_span_days) else int(row.episode_span_days),
                               rule='' if pd.isna(row.assignment_rule) else str(row.assignment_rule),
                               stage='' if pd.isna(row.merge_stage) else str(row.merge_stage), groups=present))
        out.append(dict(id=f'P{i:03d}', patient_id=str(pid), longitudinal=pid in cohort, baseline=baselines.get(pid), events=events))
    labels = sorted({e['interval'] for p in out for e in p['events']}, key=str.casefold)
    return dict(patients=out, intervals=labels, groups=names, group_fields=nfields,
                counts=dict(patients=len(out), longitudinal=len(cohort), records=len(source), undated=int(source.collection_date.isna().sum())))


HTML = r'''<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Explorador de visitas originales</title>
<style>
:root{color-scheme:light;--ink:#18253a;--muted:#617084;--line:#dfe6ef;--blue:#244b74;--bg:#f4f7fb}*{box-sizing:border-box}body{margin:0;background:var(--bg);font-family:system-ui,-apple-system,sans-serif;color:var(--ink);font-size:14px}header{background:#19354f;color:#fff;padding:24px max(24px,calc((100vw - 1460px)/2));}h1{font-size:26px;margin:0 0 8px}h2{font-size:19px;margin:0 0 10px}h3{font-size:15px;margin:0 0 8px}p{line-height:1.5;margin:7px 0}main{max-width:1500px;margin:auto;padding:20px}section{background:#fff;border:1px solid var(--line);border-radius:12px;margin:0 0 18px;padding:18px}.muted{color:var(--muted);font-size:13px}.toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin:12px 0}.field{display:flex;flex-direction:column;gap:5px}label{font-size:12px;font-weight:650}select,input,button{font:inherit;padding:8px 10px;border:1px solid #c8d4e2;border-radius:6px;background:white;color:var(--ink)}button{cursor:pointer}button:hover{background:#edf3fa}button:disabled{opacity:.4;cursor:default}.kpis{display:flex;gap:22px;flex-wrap:wrap;margin:10px 0}.kpi{border-left:3px solid #5585ac;padding-left:12px}.kpi b{font-size:21px;display:block}.legend{display:flex;flex-wrap:wrap;gap:9px 15px;max-height:150px;overflow:auto;border:1px solid var(--line);padding:10px;border-radius:6px}.legend span{display:inline-flex;align-items:center;gap:6px;font-size:12px}.swatch{width:11px;height:11px;display:inline-block;border-radius:2px}.scroll{overflow:auto;max-height:600px;border:1px solid var(--line);border-radius:6px}.plot-scroll{overflow-x:auto}.detail-grid{display:grid;grid-template-columns:minmax(0,1fr);gap:12px}.notice{padding:10px 12px;background:#edf3fa;border-radius:6px}.chart{width:100%;min-height:240px}table{border-collapse:separate;border-spacing:0;min-width:100%;font-size:12px}th,td{padding:8px 10px;border-bottom:1px solid var(--line);border-right:1px solid #edf1f6;text-align:left;white-space:nowrap}thead th{background:#eaf0f7;position:sticky;top:0;z-index:2}tbody tr:hover{background:#f1f6fc}tr.sel{background:#e3effd}td:first-child,th:first-child{position:sticky;left:0;background:#fff;z-index:1}thead th:first-child{background:#eaf0f7;z-index:3}.matrix td{text-align:center;min-width:82px;cursor:pointer}.matrix th:first-child{min-width:230px;text-align:left}.matrix .empty{color:#a7b0bc;background:#f2f4f7}.matrix .selected-col{outline:2px solid #19354f;outline-offset:-2px}.tag{padding:2px 6px;border-radius:4px;background:#eef2f8;font-size:12px}.patient-title{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.footer{font-size:12px;color:var(--muted);padding:8px 0 28px}.group-dot{width:10px;height:10px;display:inline-block;margin-right:6px;border-radius:50%}#selectedInfo{overflow-wrap:anywhere}.matrix th{vertical-align:bottom}#detail{min-width:680px} @media(max-width:700px){main{padding:9px}section{padding:12px}header{padding:18px}h1{font-size:21px}}
.review-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px}.review-list{max-height:245px;overflow:auto;border:1px solid var(--line);padding:8px;border-radius:6px}.review-list label{display:block;font-weight:400;padding:5px 2px;cursor:pointer}.review-list input{margin-right:8px}textarea{font:inherit;width:100%;min-height:65px;border:1px solid #c8d4e2;border-radius:6px;padding:8px}.primary{background:#244b74;color:white;border-color:#244b74}.primary:hover{background:#19354f}.review-error{color:#a22727;font-weight:600}.review-ok{color:#23684a;font-weight:600}.review-note{border-left:3px solid #cc9839;padding:8px 12px;background:#fff9ec}.review-list .picked{background:#e8f1fd}.review-item{padding:8px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;gap:8px;align-items:center}.review-item p{margin:2px 0}.review-item button{flex-shrink:0}.review-header{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}</style><script>__PLOTLY__</script></head>
<body><header><h1>Explorador de configuración de visitas</h1><p>Registros originales · intervalos del protocolo · fechas reales · asignación canónica · presencia de formularios</p><p style="font-size:12px;opacity:.85">USO LOCAL AUTORIZADO — contiene identificadores reales y fechas clínicas. No compartir ni publicar.</p></header>
<main><section><h2>1. Vista general por paciente</h2><div id="totals" class="kpis"></div><p class="muted">Cada línea horizontal corresponde a un paciente, no conecta valores clínicos. Cada marcador corresponde a una fila original. Selecciona un marcador o un paciente en el menú para ver las fechas y los formularios. Las filas sin fecha se conservan en el detalle.</p>
<div class="toolbar"><div class="field"><label for="cohort">Población</label><select id="cohort"><option value="long">Cohorte longitudinal</option><option value="all">Todos los pacientes de EDA</option></select></div><div class="field"><label for="axis">Eje temporal</label><select id="axis"><option value="calendar">Fecha calendario</option><option value="relative">Días desde primer registro del paciente</option></select></div><div class="field"><label for="color">Color</label><select id="color"><option value="interval">Intervalo original</option><option value="episode">Episodio canónico (color local)</option></select></div><div class="field"><label for="size">Pacientes por página</label><select id="size"><option>15</option><option selected>25</option><option>40</option></select></div><button id="prev">◀ Anterior</button><button id="next">Siguiente ▶</button><span id="page" class="muted"></span></div>
<div class="toolbar"><div class="field"><label for="patient">Ir a paciente</label><select id="patient"></select></div><div class="field"><label for="intervalFilter">Filtrar intervalos</label><select id="intervalFilter"><option value="*">Todos los intervalos</option></select></div><button id="clear">Restablecer vista</button></div>
<div class="notice">Formas: ● principal / otro &nbsp; ◆ Optional &nbsp; ▲ 15D &nbsp; ■ CCGO. Los colores por intervalo son consistentes entre pacientes. El color por episodio es local a cada paciente.</div><div id="overview" class="chart"></div><div id="legend" class="legend"></div></section>
<section id="patientSection"><div class="patient-title"><h2 id="patientTitle">2. Detalle del paciente</h2><span id="patientBadge" class="tag"></span></div><div id="patientStats" class="kpis"></div><p class="muted">Las filas se separan por intervalo original. Los registros que comparten día e intervalo se desplazan verticalmente de forma visual, sin modificar sus fechas. Las líneas verticales muestran el baseline canónico cuando está disponible.</p><div class="plot-scroll"><div id="detail" class="chart"></div></div><div id="selectedInfo" class="notice">Selecciona un registro.</div><h3 style="margin-top:16px">Registros originales y fechas</h3><div class="scroll"><table id="eventTable"></table></div></section>
<section id="reviewSection"><div class="review-header"><h2>3. Adjudicación manual · <span id="reviewPatient"></span></h2><span id="reviewCount" class="tag"></span></div><p class="muted">Selecciona filas explícitas. El JSON contiene el identificador real del paciente, referencias a filas y una huella de la versión de datos; un script local verifica la identidad y resuelve los selectores originales. No se modifica ningún dataset desde el navegador.</p><div class="toolbar"><div class="field"><label>Acción</label><select id="reviewAction"><option value="exclude_from_clinical">Excluir del análisis clínico (conservar datos)</option><option value="merge">Fusionar con filas de destino</option><option value="keep_separate">Mantener como grupo independiente</option><option value="set_anchor_date">Definir grupo y anclaje</option><option value="correct_date">Corregir fecha de origen</option></select></div><button id="pickChosen">Agregar registro seleccionado</button><button id="pickInterval">Seleccionar mismo intervalo</button><button id="pickEpisode">Seleccionar episodio canónico</button><button id="clearPick">Limpiar selección</button></div><div class="review-grid"><div><h3>Filas de origen (selección explícita)</h3><div class="review-list" id="sourcePick"></div></div><div id="targetWrap"><h3>Filas de destino (solo fusión)</h3><div class="review-list" id="targetPick"></div></div></div><div class="toolbar"><div class="field" id="anchorWrap"><label>Anclaje: fila real, no fecha inventada</label><select id="anchorPick"></select></div><div class="field" id="clinicalWrap"><label>Grupo resultante</label><select id="clinicalPick"><option value="true">Evaluación clínica</option><option value="false">Evaluación parcial / no clínica</option></select></div><div class="field" id="dateWrap"><label>Fecha corregida (origen)</label><input type="date" id="newDate"></div></div><label for="reviewReason">Justificación obligatoria</label><textarea id="reviewReason" placeholder="Evidencia de la evaluación, muestra CCGO, error de fecha, etc."></textarea><div class="toolbar"><button class="primary" id="addDecision">Agregar decisión</button><button id="cancelEdit" hidden>Cancelar edición</button><span id="reviewStatus" role="status"></span></div><h3>Decisiones guardadas en esta sesión</h3><div class="review-list" id="decisions"></div><div class="toolbar"><button class="primary" id="downloadReview">Descargar visit_review.local.json</button><label>Importar un JSON de la misma versión <input type="file" id="loadReview" accept="application/json,.json"></label></div><p class="muted">Descarga antes de cerrar la página. Las decisiones son locales y deben revisarse con el resolvedor. Las fusiones no cambian fechas originales; si una fecha es incorrecta, agrega una corrección separada.</p></section><section><h2>4. Presencia de variables por grupo de formulario</h2><p class="muted">Un grupo corresponde al prefijo antes de <code>__</code>, por ejemplo <code>essdai__essdai_total</code> pertenece a <code>essdai</code>. Una celda coloreada indica al menos una variable no faltante; el número es la cantidad de campos presentes, no una puntuación clínica. El denominador es el número de campos analíticos del grupo. Un cero o un valor negativo observado no se considera faltante por su signo.</p><div class="toolbar"><div class="field"><label for="groupSearch">Buscar grupo</label><input id="groupSearch" placeholder="essdai, esspri, sf36…"></div><div class="field"><label for="groupsMode">Grupos</label><select id="groupsMode"><option value="present">Presentes en este paciente</option><option value="all">Todos los grupos</option></select></div><div class="field"><label for="matrixMode">Celdas</label><select id="matrixMode"><option value="count">Número de variables presentes</option><option value="binary">Presencia / ausencia</option></select></div></div><div class="scroll"><table id="matrix" class="matrix"></table></div></section><div class="footer">Identificadores reales de pacientes; Rxxx / Exxx son referencias locales de filas y episodios. No contiene valores de variables. Los identificadores y fechas son sensibles. Las asignaciones mostradas son las canónicas existentes, no una reconstrucción nueva.</div></main>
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
const visible=()=>DATA.patients.filter(p=>$('cohort').value==='all'||p.longitudinal);
const filtered=p=>p.events.filter(e=>$('intervalFilter').value==='*'||e.interval===$('intervalFilter').value);
const firstDate=p=>p.events.find(e=>e.date)?.date;
const elapsed=(d,first)=>Math.round((Date.parse(d)-Date.parse(first))/86400000);
const xpos=(p,e)=>$('axis').value==='calendar'?e.date:elapsed(e.date,firstDate(p));
const ccolor=e=>$('color').value==='interval'?intervalColors[e.interval]:(palette[(Number(e.episode.slice(1))-1)%palette.length]||'#657786');
const textFor=(p,e)=>`${escape(p.patient_id)} · ${escape(e.id)}<br>${escape(e.date||'Sin fecha')}<br>${escape(e.interval)}<br>${escape(e.kind)} · ${escape(e.episode)}<br>Anclaje: ${escape(e.anchor||'N/A')}<br>Extensión: ${e.span??'N/A'} d<br>Grupos presentes: ${Object.keys(e.groups).length}`;
const axis=()=>({type:$('axis').value==='calendar'?'date':'linear',title:$('axis').value==='calendar'?'Fecha de recolección':'Días desde el primer registro fechado',showgrid:true,gridcolor:'#e8edf3',automargin:true});
function kpis(el,items){el.innerHTML=items.map(([k,v])=>`<div class="kpi"><b>${escape(v)}</b><span class="muted">${escape(k)}</span></div>`).join('')}
function options(){let list=visible();if(!list.includes(selected)){selected=list[0];chosen=null} $('patient').replaceChildren(...list.map(p=>new Option(p.patient_id+' · '+p.events.length+' registros',p.id)));$('patient').value=selected.id;let size=+$('size').value;page=Math.floor(list.indexOf(selected)/size);}
function markerTrace(points){return {type:'scatter',mode:'markers',x:points.map(d=>d.x),y:points.map(d=>d.y),customdata:points.map(d=>[d.p.id,d.e.id]),text:points.map(d=>textFor(d.p,d.e)),hovertemplate:'%{text}<extra></extra>',marker:{size:points.map(d=>d.p===selected?11:9),color:points.map(d=>ccolor(d.e)),symbol:points.map(d=>symbols[d.e.kind]),line:{width:points.map(d=>d.e===chosen?2.5:0.8),color:'#233b50'},opacity:.93},showlegend:false}}
function offsets(events, key){const buckets=new Map();events.forEach(e=>{const k=key(e);if(!buckets.has(k))buckets.set(k,[]);buckets.get(k).push(e)});let m=new Map();for(const a of buckets.values())a.forEach((e,i)=>m.set(e,a.length===1?0:((i/(a.length-1))-.5)*.52));return m}
function legend(events){const labels=$('color').value==='interval'?[...new Set(events.map(e=>e.interval))].sort():[...new Set(events.map(e=>e.episode))].sort();$('legend').innerHTML=labels.map(l=>`<span><i class="swatch" style="background:${$('color').value==='interval'?intervalColors[l]:palette[(Number(l.slice(1))-1)%palette.length]}"></i>${escape(l)}</span>`).join('')||'No hay registros para este filtro.'}
function overview(){const list=visible(),size=+$('size').value,n=Math.max(1,Math.ceil(list.length/size));page=Math.max(0,Math.min(page,n-1));const shown=list.slice(page*size,(page+1)*size);$('page').textContent=`Página ${page+1}/${n} · ${shown.length} de ${list.length} pacientes`;$('prev').disabled=page===0;$('next').disabled=page===n-1;
 const lines={x:[],y:[]},pts=[],shapes=[];shown.forEach((p,i)=>{const ev=filtered(p).filter(e=>e.date),off=offsets(ev,e=>e.date);if(p===selected)shapes.push({type:'rect',xref:'paper',yref:'y',x0:0,x1:1,y0:i-.48,y1:i+.48,fillcolor:'#e8f1fd',line:{width:0},layer:'below'});if(ev.length){let xs=ev.map(e=>xpos(p,e));lines.x.push(xs[0],xs[xs.length-1],null);lines.y.push(i,i,null);ev.forEach(e=>pts.push({p,e,x:xpos(p,e),y:i+off.get(e)}))}});
 const data=[{type:'scatter',mode:'lines',x:lines.x,y:lines.y,line:{color:'#c0ccd9',width:1},hoverinfo:'skip',showlegend:false},markerTrace(pts)];
 // A separate clickable marker for each dated patient, even when filtering hides all records.
 const labelPts=shown.map((p,i)=>({p,i,date:firstDate(p)})).filter(v=>v.date);data.push({type:'scatter',mode:'markers',x:labelPts.map(v=>$('axis').value==='calendar'?v.date:0),y:labelPts.map(v=>v.i),customdata:labelPts.map(v=>[v.p.id,null]),marker:{symbol:'line-ns',size:12,color:'#52697f',opacity:.6},text:labelPts.map(v=>escape(v.p.patient_id)),hovertemplate:'%{text}<extra>Seleccionar paciente</extra>',showlegend:false});
 const layout={height:Math.max(300,shown.length*33+100),margin:{l:Math.min(380,Math.max(95,...shown.map(p=>p.patient_id.length*8+20))),r:25,t:18,b:65},paper_bgcolor:'white',plot_bgcolor:'white',font:{family:'system-ui',color:'#18253a'},xaxis:axis(),yaxis:{tickmode:'array',tickvals:shown.map((_,i)=>i),ticktext:shown.map(p=>escape(p.patient_id)),range:[shown.length-.5,-.5],fixedrange:true,showgrid:true,gridcolor:'#edf1f6',zeroline:false},shapes,hovermode:'closest',showlegend:false};
 Plotly.react('overview',data,layout,cfg);const graph=$('overview');if(graph.removeAllListeners)graph.removeAllListeners('plotly_click');graph.on('plotly_click',ev=>{const d=ev.points[0]?.customdata;if(d)selectPatient(d[0],d[1],false)});legend(shown.flatMap(filtered));}
function selectPatient(id,rid,movePage=true){const p=DATA.patients.find(q=>q.id===id);if(!p)return;selected=p;chosen=p.events.find(e=>e.id===rid)||null;$('patient').value=p.id;if(movePage)page=Math.floor(visible().indexOf(p)/(+$('size').value));overview();detail();}
function selectRecord(id){chosen=selected.events.find(e=>e.id===id)||null;detail();}
function detail(){const p=selected,all=filtered(p),ev=all.filter(e=>e.date);$('patientTitle').textContent=`2. Detalle · ${p.patient_id}`;$('patientBadge').textContent=p.longitudinal?'Cohorte longitudinal':'EDA fuera de cohorte longitudinal';kpis($('patientStats'),[['Registros originales',p.events.length],['Sin fecha',p.events.filter(e=>!e.date).length],['Intervalos',new Set(p.events.map(e=>e.interval)).size],['Episodios canónicos',new Set(p.events.map(e=>e.episode)).size],['Baseline canónico',p.baseline||'N/A']]);
 const lanes=[...new Set(all.map(e=>e.interval))],off=offsets(ev,e=>e.interval+'|'+e.date);const points=ev.map(e=>({p,e,x:xpos(p,e),y:lanes.indexOf(e.interval)+off.get(e)}));const shapes=[];if(p.baseline&&firstDate(p)){const x=$('axis').value==='calendar'?p.baseline:elapsed(p.baseline,firstDate(p));shapes.push({type:'line',xref:'x',yref:'paper',x0:x,x1:x,y0:0,y1:1,line:{dash:'dash',color:'#283d53',width:1.5}})}
 const height=Math.max(280,lanes.length*43+100);$('detail').style.minWidth='680px';Plotly.react('detail',[markerTrace(points)],{height,margin:{l:Math.min(380,Math.max(155,...lanes.map(s=>s.length*6+12))),r:30,t:20,b:65},xaxis:axis(),yaxis:{tickmode:'array',tickvals:lanes.map((_,i)=>i),ticktext:lanes.map(escape),range:[Math.max(.5,lanes.length-.5),-.5],fixedrange:true,showgrid:true,gridcolor:'#edf1f6',zeroline:false},shapes,hovermode:'closest',showlegend:false,plot_bgcolor:'white',paper_bgcolor:'white'},cfg);const graph=$('detail');if(graph.removeAllListeners)graph.removeAllListeners('plotly_click');graph.on('plotly_click',e=>{const d=e.points[0]?.customdata;if(d)selectRecord(d[1])});
 $('selectedInfo').innerHTML=chosen?`<strong>${escape(chosen.id)} · ${escape(chosen.date||'Sin fecha')} · ${escape(chosen.interval)}</strong><p>Episodio ${escape(chosen.episode)} · anclaje ${escape(chosen.anchor||'N/A')} · extensión ${chosen.span??'N/A'} días · ${chosen.clinical===true?'Clínico':chosen.clinical===false?'No clínico':'Sin clasificación'}</p><p>Asignación: ${escape(chosen.rule)} / ${escape(chosen.stage)}</p><p>Grupos: ${Object.entries(chosen.groups).map(([g,n])=>`${escape(g)} (${n})`).join(' · ')||'Ninguno'}</p>`:'Selecciona un marcador, una fila de la tabla o una celda de la matriz.';
 $('eventTable').innerHTML='<thead><tr>'+['Registro','Fecha original','Intervalo','Tipo','Episodio','Anclaje','Δ días al anclaje','Extensión','Clínico','Grupos','Regla'].map(x=>`<th>${x}</th>`).join('')+'</tr></thead><tbody>'+all.map(e=>`<tr data-rid="${e.id}" class="${e===chosen?'sel':''}" style="cursor:pointer"><td>${e.id}</td><td>${escape(e.date||'Sin fecha')}</td><td><i class="group-dot" style="background:${ccolor(e)}"></i>${escape(e.interval)}</td><td>${escape(e.kind)}</td><td>${e.episode}</td><td>${escape(e.anchor||'N/A')}</td><td>${e.date&&e.anchor?elapsed(e.date,e.anchor):'N/A'}</td><td>${e.span??'N/A'}</td><td>${e.clinical===true?'Sí':e.clinical===false?'No':'N/A'}</td><td>${Object.keys(e.groups).length}</td><td>${escape(e.rule)}</td></tr>`).join('')+'</tbody>';
 $('eventTable').querySelectorAll('[data-rid]').forEach(r=>r.onclick=()=>selectRecord(r.dataset.rid));matrix();renderReview();}
function matrix(){const events=filtered(selected),query=$('groupSearch').value.trim().toLowerCase();const groups=DATA.groups.filter(g=>g.toLowerCase().includes(query)&&($('groupsMode').value==='all'||events.some(e=>e.groups[g])));const binary=$('matrixMode').value==='binary';$('matrix').innerHTML='<thead><tr><th>Grupo (nº campos)</th>'+events.map(e=>`<th class="${e===chosen?'selected-col':''}" title="${escape(e.interval)}"><i class="group-dot" style="background:${ccolor(e)}"></i>${e.id}<br>${escape(e.date||'Sin fecha')}<br>${e.episode}</th>`).join('')+'</tr></thead><tbody>'+groups.map(g=>`<tr><th><i class="group-dot" style="background:${groupColors[g]}"></i>${escape(g)} (${DATA.group_fields[g]})</th>`+events.map(e=>{const n=e.groups[g]||0;return `<td data-rid="${e.id}" class="${n?'':'empty'} ${e===chosen?'selected-col':''}" style="${n?'background:'+groupColors[g]+';color:white;font-weight:600':''}" title="${escape(g)}: ${n}/${DATA.group_fields[g]} · ${escape(e.date||'Sin fecha')} · ${escape(e.interval)}">${n?(binary?'✓':n):'·'}</td>`}).join('')+'</tr>').join('')+'</tbody>';if(!groups.length||!events.length)$('matrix').innerHTML='<tbody><tr><td>No hay datos para esta selección.</td></tr></tbody>';$('matrix').querySelectorAll('[data-rid]').forEach(c=>c.onclick=()=>selectRecord(c.dataset.rid));}
let reviewPatient=null, sourceRows=new Set(), targetRows=new Set(), decisions=[], editing=null;
const labels={exclude_from_clinical:'Excluir clínicamente',merge:'Fusionar',keep_separate:'Mantener independiente',set_anchor_date:'Definir anclaje',correct_date:'Corregir fecha'};
function status(message,ok=false){$('reviewStatus').textContent=message;$('reviewStatus').className=ok?'review-ok':'review-error'}
function recordLabel(e){return `${e.id} · ${e.date||'Sin fecha'} · ${e.interval} · ${e.episode} · ${Object.keys(e.groups).length} grupos`}
function resetEditor(){sourceRows.clear();targetRows.clear();editing=null;$('reviewReason').value='';$('newDate').value='';$('clinicalPick').value='true';$('cancelEdit').hidden=true;$('addDecision').textContent='Agregar decisión';status('')}
function renderReview(){if(reviewPatient!==selected.id){reviewPatient=selected.id;resetEditor()}$('reviewPatient').textContent=selected.patient_id;const a=$('reviewAction').value;const merge=a==='merge', anchor=!['exclude_from_clinical','correct_date'].includes(a);$('targetWrap').hidden=!merge;$('anchorWrap').hidden=!anchor;$('clinicalWrap').hidden=!anchor;$('dateWrap').hidden=a!=='correct_date';
 for(const [key,set,other] of [['sourcePick',sourceRows,targetRows],['targetPick',targetRows,sourceRows]]){const el=$(key);el.replaceChildren(...selected.events.map(e=>{const l=document.createElement('label'),c=document.createElement('input');c.type='checkbox';c.checked=set.has(e.id);c.onchange=()=>{if(c.checked){set.add(e.id);other.delete(e.id)}else set.delete(e.id);renderReview()};l.append(c,document.createTextNode(recordLabel(e)));if(e===chosen)l.className='picked';return l}));}
 const prior=$('anchorPick').value;let candidates=selected.events.filter(e=>(merge?targetRows:sourceRows).has(e.id)&&e.date);$('anchorPick').replaceChildren(new Option('Seleccionar fila de anclaje',''),...candidates.map(e=>new Option(recordLabel(e),e.id)));if(candidates.some(e=>e.id===prior))$('anchorPick').value=prior;
 $('reviewCount').textContent=`${sourceRows.size} origen · ${merge?targetRows.size:0} destino · ${decisions.length} decisiones`;renderDecisions()}
function renderDecisions(){const el=$('decisions');el.replaceChildren();if(!decisions.length){el.textContent='No hay decisiones todavía.';return}decisions.forEach((d,i)=>{const row=document.createElement('div');row.className='review-item';const box=document.createElement('div');const title=document.createElement('strong');title.textContent=`${i+1}. ${d.patient_id} · ${labels[d.action]||d.action} · ${d.rows.join(', ')}${d.target_rows.length?' → '+d.target_rows.join(', '):''}`;const txt=document.createElement('p');txt.textContent=`${d.correct_date||d.anchor_row||''} · ${d.reason}`;box.append(title,txt);const edit=document.createElement('button');edit.textContent='Editar';edit.onclick=()=>{if(!$('patient').querySelector(`option[value="${d.patient}"]`)){$('cohort').value='all';options()}selectPatient(d.patient,null);editing=i;$('reviewAction').value=d.action;sourceRows=new Set(d.rows);targetRows=new Set(d.target_rows);$('newDate').value=d.correct_date||'';$('reviewReason').value=d.reason;$('clinicalPick').value=String(d.clinical??true);renderReview();$('anchorPick').value=d.anchor_row||'';$('cancelEdit').hidden=false;$('addDecision').textContent='Actualizar decisión';$('reviewSection').scrollIntoView({block:'start'})};const del=document.createElement('button');del.textContent='Eliminar';del.onclick=()=>{decisions.splice(i,1);resetEditor();renderReview()};row.append(box,edit,del);el.append(row)})}
function validateDecisions(ds){if(!Array.isArray(ds))throw Error('Lista de decisiones inválida');const seen=new Set(),dates=new Set();for(const d of ds){const p=DATA.patients.find(p=>p.id===d.patient);if(!p||p.patient_id!==d.patient_id||!labels[d.action]||!Array.isArray(d.rows)||!d.rows.length||!Array.isArray(d.target_rows)||typeof d.reason!=='string'||!d.reason.trim()||d.reason.length>1000)throw Error('Decisión incompleta');const rs=d.rows.concat(d.target_rows);if(new Set(rs).size!==rs.length||rs.some(r=>!p.events.some(e=>e.id===r)))throw Error('Filas inexistentes o repetidas');if(d.action==='correct_date'){if(!/^\d{4}-\d{2}-\d{2}$/.test(d.correct_date||'')||d.target_rows.length||d.anchor_row!==null||d.clinical!==null)throw Error('Corrección de fecha incompleta');if(d.rows.some(r=>!p.events.find(e=>e.id===r).date))throw Error('Fila sin fecha: revisar en origen');}else{if(d.correct_date!==null||(d.action==='merge')!==Boolean(d.target_rows.length))throw Error('Destino incorrecto');if(d.action==='exclude_from_clinical'){if(d.anchor_row!==null||d.clinical!==false)throw Error('Exclusión inválida')}else if(!(d.action==='merge'?d.target_rows:d.rows).includes(d.anchor_row)||!p.events.find(e=>e.id===d.anchor_row)?.date||typeof d.clinical!=='boolean')throw Error('Selecciona un anclaje fechado y estado clínico');}const set=d.action==='correct_date'?dates:seen;for(const r of rs){const k=d.patient+'/'+r;if(set.has(k))throw Error('Filas con decisiones superpuestas: combina en una sola decisión');set.add(k)}}}
function pick(rows){rows.forEach(e=>{sourceRows.add(e.id);targetRows.delete(e.id)});renderReview()}
$('reviewAction').onchange=()=>{if($('reviewAction').value!=='merge')targetRows.clear();renderReview()};$('pickChosen').onclick=()=>chosen?pick([chosen]):status('Selecciona un registro en el gráfico o tabla');$('pickInterval').onclick=()=>chosen?pick(selected.events.filter(e=>e.interval===chosen.interval)):status('Selecciona un registro primero');$('pickEpisode').onclick=()=>chosen?pick(selected.events.filter(e=>e.episode===chosen.episode)):status('Selecciona un registro primero');$('clearPick').onclick=()=>{resetEditor();renderReview()};$('cancelEdit').onclick=()=>{resetEditor();renderReview()};
$('addDecision').onclick=()=>{const a=$('reviewAction').value,d={patient:selected.id,patient_id:selected.patient_id,action:a,rows:[...sourceRows].sort(),target_rows:a==='merge'?[...targetRows].sort():[],anchor_row:['exclude_from_clinical','correct_date'].includes(a)?null:($('anchorPick').value||null),correct_date:a==='correct_date'?$('newDate').value:null,reason:$('reviewReason').value.trim(),clinical:a==='correct_date'?null:a==='exclude_from_clinical'?false:$('clinicalPick').value==='true'};try{const proposed=decisions.slice();if(editing===null)proposed.push(d);else proposed[editing]=d;validateDecisions(proposed);decisions=proposed;resetEditor();renderReview();status('Decisión guardada. Descarga el JSON al terminar.',true)}catch(e){status(e.message)}};
$('downloadReview').onclick=()=>{try{validateDecisions(decisions);const blob=new Blob([JSON.stringify({schema:DATA.review_schema,snapshot:DATA.snapshot,decisions},null,2)+'\n'],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='visit_review.local.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);status('JSON preparado para descargar.',true)}catch(e){status(e.message)}};
$('loadReview').onchange=async()=>{try{const f=$('loadReview').files[0];if(!f)return;const x=JSON.parse(await f.text());if(x.schema!==DATA.review_schema||x.snapshot!==DATA.snapshot)throw Error('JSON de otra versión de los datos');validateDecisions(x.decisions);if(decisions.length&&!confirm('Reemplazar las decisiones de esta sesión?'))return;decisions=x.decisions;resetEditor();renderReview();status('Decisiones importadas.',true)}catch(e){status(e.message)}finally{$('loadReview').value=''}};
DATA.intervals.forEach(i=>$('intervalFilter').add(new Option(i,i)));kpis($('totals'),[['Pacientes EDA',DATA.counts.patients],['Cohorte longitudinal',DATA.counts.longitudinal],['Registros fuente',DATA.counts.records],['Registros sin fecha',DATA.counts.undated]]);options();overview();detail();
$('cohort').onchange=()=>{options();overview();detail()};$('size').onchange=()=>{options();overview()};$('axis').onchange=()=>{overview();detail()};$('color').onchange=()=>{overview();detail()};$('intervalFilter').onchange=()=>{chosen=null;overview();detail()};$('patient').onchange=()=>selectPatient($('patient').value,null);$('prev').onclick=()=>{page--;overview()};$('next').onclick=()=>{page++;overview()};$('clear').onclick=()=>{$('intervalFilter').value='*';$('axis').value='calendar';$('color').value='interval';chosen=null;overview();detail()};['groupSearch','groupsMode','matrixMode'].forEach(id=>$(id).addEventListener(id==='groupSearch'?'input':'change',matrix));
</script></body></html>'''


def write_html(path, payload):
    # Prevent JSON script termination, including source labels containing markup.
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    html = HTML.replace('__DATA__', data).replace('__PLOTLY__', get_plotlyjs())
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
        sjd = pd.read_parquet(ANALYTIC_DIR / 'clinical_episode_spine_sjd.parquet', columns=['patient_id','clinical_anchor_date','is_clinical_baseline'])
        all_path = ANALYTIC_DIR / 'clinical_episode_spine_all.parquet'
        all_spine = pd.read_parquet(all_path, columns=['patient_id','clinical_anchor_date','is_clinical_baseline']) if all_path.is_file() else None
        roster = pd.read_csv(obj / 'data/raw/list_ids_longitudinal.csv', usecols=['patient_id'])
        registry_rows = []
        payload = build_payload(source, mapping, manifest, sjd, roster, _data_columns, has_information, all_spine, registry_rows)
        private_dir = ROOT / 'data_raw' / 'visit_review_private'
        paths = {'visits': ANALYTIC_DIR / 'visits_long.parquet',
                 'mapping': INTERMEDIATE_DIR / 'clinical_episode_row_map.parquet',
                 'manifest': ANALYTIC_DIR / 'clinical_episode_manifest.parquet',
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
        monitor.results.update(longitudinal_patients=payload['counts']['longitudinal'], undated_records=payload['counts']['undated'], form_groups=len(payload['groups']))
        with OutputBatch() as batch:
            batch.stage(report, 'reports', lambda p: write_html(p, payload))
            batch.publish()
        monitor.logger.info('Private offline HTML: %s', report)
        monitor.logger.info('Canonical datasets unchanged by this script.')


if __name__ == '__main__':
    main()
