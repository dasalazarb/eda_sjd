/* Score-focused review. Only explicit record selections create decisions. */
const scoreFormat=v=>v===null||v===undefined?'—':typeof v==='number'?String(Math.round(v*100)/100):String(v);
const scoreCell=v=>'<td class="'+(v===null||v===undefined?'score-missing':'score-present')+'">'+escape(scoreFormat(v))+'</td>';
const activeLabel=e=>e.active_group?'Active #'+e.active_group.id+' · '+e.active_group.action:'';
function chooseScoreEpisodes(ids){
 const p=selected,ev=p.events.filter(e=>ids.includes(e.episode));
 if(!ev.length)return;
 $('intervalFilter').value='*';
 sourceRows=new Set(ev.map(e=>e.id));targetRows.clear();
 const base=p.score_review.episodes.find(e=>e.baseline);
 chosen=ev.find(e=>e.episode===base?.id&&e.is_anchor_record)||ev.find(e=>e.episode===base?.id&&e.date===base?.anchor)||ev.find(e=>e.date)||ev[0];
 detail();
 if(chosen?.date)$('quickAnchor').value=chosen.id;
 quickMessage('Selected '+ev.length+' original records across '+ids.length+' episode(s). Inspect the timeline, choose the anchor and save only if clinically justified.',true);
}
function scoreReplacement(decision){
 if(decision.action==='correct_date')return decision;
 const ids=new Set(decision.rows.concat(decision.target_rows));
 const touched=selected.events.filter(e=>ids.has(e.id)&&e.active_group);
 if(!touched.length)return decision;
 if(decision.action!=='merge')throw Error('Previously activated groups are protected. Only an explicit complete-group merge can replace them.');
 const groupIds=new Set(touched.map(e=>e.active_group.id));
 if(touched.some(e=>e.active_group.action==='exclude_from_clinical'))throw Error('Previously excluded records are protected.');
 if(selected.events.some(e=>e.active_group&&groupIds.has(e.active_group.id)&&!ids.has(e.id)))throw Error('Select every record in the previously activated group.');
 if(!confirm('Replace '+groupIds.size+' complete previously activated group(s) with this new explicit merge? All other decisions and source corrections are preserved.'))throw Error('Replacement cancelled.');
 return {...decision,replace_existing:true};
}
function renderScoreReview(){
 const p=selected,s=p.score_review;if(!s)return;
 const base=s.episodes.find(e=>e.baseline);
 const max=Number($('scoreWindow').value);
 const candidates=s.candidates.filter(c=>Math.abs(c.delta)<=max);
 const eps=[...s.episodes].sort((a,b)=>(a.anchor||'9999').localeCompare(b.anchor||'9999'));
 const clinical=e=>e.clinical?'Clinical':'Nonclinical';
 $('scoreKpis').innerHTML=[
 ['Canonical baseline',base?.anchor||'None'],
 ['ESSDAI',scoreFormat(base?.essdai)],
 ['ESSPRI (complete)',scoreFormat(base?.esspri)],
 ['Classification',s.status],
 ['Complementary episodes in window',candidates.length]
 ].map(([a,b])=>'<div class="kpi"><b>'+escape(b)+'</b><span class="muted">'+escape(a)+'</span></div>').join('');
 const traces=[];
 for(const [field,color,axisName,label] of [['essdai','#2563eb','y','ESSDAI'],['esspri','#b45309','y2','ESSPRI']]){
  const pts=eps.filter(e=>e.anchor&&e[field]!==null);
  traces.push({type:'scatter',mode:'markers',name:label,x:pts.map(e=>e.anchor),y:pts.map(e=>e[field]),yaxis:axisName,
   customdata:pts.map(e=>e.id),text:pts.map(e=>escape(e.id+' · '+clinical(e)+' · '+e.status)),
   hovertemplate:'%{text}<br>%{x}<br>%{y}<extra>'+label+'</extra>',
   marker:{size:pts.map(e=>e.baseline?16:10),symbol:pts.map(e=>e.clinical?'circle':'diamond-open'),color,line:{width:2,color}}});
 }
 const shapes=[{type:'line',xref:'paper',yref:'y',x0:0,x1:1,y0:5,y1:5,line:{color:'#2563eb',dash:'dot'}},
 {type:'line',xref:'paper',yref:'y2',x0:0,x1:1,y0:5,y1:5,line:{color:'#b45309',dash:'dot'}}];
 if(base?.anchor)shapes.push({type:'line',xref:'x',yref:'paper',x0:base.anchor,x1:base.anchor,y0:0,y1:1,line:{color:'#475569',dash:'dash'}});
 const observed=eps.map(e=>e.essdai).filter(v=>v!==null);
 Plotly.react('scoreTimeline',traces,{height:330,margin:{l:65,r:25,t:20,b:50},legend:{orientation:'h'},hovermode:'closest',
  xaxis:{type:'date',anchor:'y2',title:'Canonical episode anchor (not measurement date)'},
  yaxis:{domain:[.56,1],title:'ESSDAI',range:[0,Math.max(10,...observed)*1.1]},
  yaxis2:{domain:[0,.44],title:'ESSPRI',range:[0,10.5]},shapes},cfg);
 const graph=$('scoreTimeline');if(graph.removeAllListeners)graph.removeAllListeners('plotly_click');
 graph.on('plotly_click',ev=>{const id=ev.points[0]?.customdata;if(id)chooseScoreEpisodes([id])});
 const rows=eps.map(e=>'<tr class="'+(e.baseline?'score-baseline':'')+'"><td><button type="button" data-episode="'+e.id+'">'+e.id+'</button></td><td>'+escape(e.anchor||'Undated')+'</td><td>'+escape(e.interval)+'</td><td>'+clinical(e)+(e.baseline?' · BASELINE':'')+'</td>'+scoreCell(e.essdai)+e.components.map(scoreCell).join('')+scoreCell(e.esspri)+'<td>'+escape(e.status)+'</td><td>'+e.records.length+'</td></tr>');
 $('scoreEpisodes').innerHTML='<thead><tr>'+['Episode','Anchor','Interval','Eligibility','ESSDAI','Dryness','Fatigue','Pain','ESSPRI','POP / missing','Records'].map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody>';
 $('scoreEpisodes').querySelectorAll('[data-episode]').forEach(b=>b.onclick=()=>chooseScoreEpisodes([b.dataset.episode]));
 const candidateRows=candidates.map(c=>{const e=eps.find(x=>x.id===c.id);
 const ev=p.events.filter(r=>r.episode===e.id||r.episode===base?.id);
 const protectedExclusion=ev.some(r=>r.active_group?.action==='exclude_from_clinical');
 const active=ev.some(r=>r.active_group);
 return '<tr><td>'+escape(e.id)+'</td><td>'+escape(e.anchor)+'</td><td>'+ (c.delta>0?'+':'')+c.delta+'</td><td>'+escape(e.interval)+'</td><td>'+clinical(e)+'</td>'+scoreCell(e.essdai)+scoreCell(e.esspri)+'<td>'+ (protectedExclusion?'Protected exclusion':active?'Previously reviewed':'Not previously adjudicated')+'</td><td><button type="button" data-pair="'+e.id+'" '+(protectedExclusion?'disabled':'')+'>Select both episodes</button></td></tr>'});
 $('scoreCandidates').innerHTML='<thead><tr>'+['Episode','Anchor','Signed days','Interval','Eligibility','ESSDAI','ESSPRI','Prior review','Action'].map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+(candidateRows.join('')||'<tr><td colspan="9">No complementary episode in this window.</td></tr>')+'</tbody>';
 $('scoreCandidates').querySelectorAll('[data-pair]').forEach(b=>b.onclick=()=>chooseScoreEpisodes([base.id,b.dataset.pair]));
 const raw=p.events.filter(e=>sourceRows.has(e.id)||$('scoreRawMode').value==='all'||e.scores.some(v=>v!==null));
 $('scoreRaw').innerHTML='<thead><tr>'+['Record','Source date','Episode','Protocol','Interval','ESSDAI legacy','ESSDAI-R','Dryness','Fatigue','Pain','Prior review'].map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+raw.map(e=>'<tr data-score-row="'+e.id+'" class="'+(sourceRows.has(e.id)?'sel':'')+'" style="cursor:pointer"><td>'+e.id+'</td><td>'+escape(e.date||'Undated')+'</td><td>'+e.episode+'</td><td>'+escape(e.protocol)+'</td><td>'+escape(e.interval)+'</td>'+e.scores.map(scoreCell).join('')+'<td title="'+escape(e.active_group?.reason||'')+'">'+escape(activeLabel(e))+'</td></tr>').join('')+'</tbody>';
 $('scoreRaw').querySelectorAll('[data-score-row]').forEach(r=>r.onclick=()=>selectRecord(r.dataset.scoreRow));
 const picked=p.events.filter(e=>sourceRows.has(e.id));
 $('scoreSelection').textContent=picked.length?'Selected '+picked.length+' raw rows: '+picked.map(e=>e.id+' ('+e.episode+')').join(', ')+' — values above are source evidence, not a simulated merged score.':'Select an episode, candidate pair or source record. No automatic merge is performed.';
}
$('scoreWindow').onchange=renderScoreReview;
$('scoreRawMode').onchange=renderScoreReview;
