/* Local timeline editor. The review export schema and original records are unchanged. */
function currentDecisions(){return decisions.filter(d=>d.patient===selected.id)}
function membershipDecision(id){return currentDecisions().find(d=>d.action!=='correct_date'&&d.rows.concat(d.target_rows).includes(id))}
function correctedDay(e){const d=currentDecisions().find(d=>d.action==='correct_date'&&d.rows.includes(e.id));return d?d.correct_date:e.date}
function preview(e){
 const d=membershipDecision(e.id);
 const anchor=d&&d.anchor_row?selected.events.find(x=>x.id===d.anchor_row):null;
 return {day:correctedDay(anchor||e),interval:anchor?anchor.interval:e.interval,
         excluded:d?.action==='exclude_from_clinical',group:anchor?.id||null,
         corrected:correctedDay(e)!==e.date};
}
function navPatient(step){
 const list=visible(),i=list.indexOf(selected),p=list[i+step];
 if(p)selectPatient(p.id,null);
}
function syncQuick(){
 const list=visible(),index=list.indexOf(selected);
 $('patientPrevious').disabled=index<=0;$('patientNext').disabled=index>=list.length-1;
 $('patientPosition').textContent='Patient '+(index+1)+' / '+list.length;
 const picked=selected.events.filter(e=>sourceRows.has(e.id));
 $('quickCount').textContent=picked.length+' selected';
 const old=$('quickAnchor').value;
 $('quickAnchor').replaceChildren(new Option('Choose anchor record',''),...picked.filter(e=>e.date).map(e=>new Option(recordLabel(e),e.id)));
 if(picked.some(e=>e.id===old&&e.date))$('quickAnchor').value=old;
 else if(chosen&&picked.includes(chosen)&&chosen.date)$('quickAnchor').value=chosen.id;
 else if(picked.some(e=>e.date))$('quickAnchor').value=picked.find(e=>e.date).id;
 $('quickGroup').disabled=picked.length<2;
 $('quickDiscard').disabled=!picked.length;
 $('quickSeparate').disabled=!picked.length;
 $('quickDateSave').disabled=picked.length!==1;
}
function quickMessage(message,ok=false){
 $('quickStatus').textContent=message;$('quickStatus').className=ok?'review-ok':'review-error';
}
function quickSave(action,ids,anchor=null,date=null){
 const rows=[...new Set(ids)].sort();
 if(!rows.length){quickMessage('Select at least one record.');return false}
 const reason=$('quickReason').value.trim()||({
  keep_separate:'Manual review: keep selected records as one independent visit.',
  merge:'Manual review: group selected records into one visit.',
  exclude_from_clinical:'Manual review: exclude selected records from clinical analysis.',
  correct_date:'Manual review: correct the selected original record date.'
 }[action]);
 // Use an explicit manual group with an anchor. Keep the established resolver schema.
 const d={patient:selected.id,patient_id:selected.patient_id,action,
  rows:action==='merge'?rows.filter(id=>id!==anchor):rows,
  target_rows:action==='merge'?[anchor]:[],anchor_row:anchor,
  correct_date:date,reason,clinical:action==='correct_date'?null:
  action==='exclude_from_clinical'?false:$('quickClinical').value==='true'};
 try{
  if(action==='merge'&&rows.length<2)throw Error('Select at least two records to group.');
  if(action==='correct_date'&&rows.length!==1)throw Error('Select exactly one record to correct its date.');
  const proposed=decisions.concat(scoreReplacement(d));
  validateDecisions(proposed);
  decisions=proposed;
  resetEditor();$('quickReason').value='';$('quickDate').value='';
  detail();quickMessage('Decision saved. Export the JSON before closing.',true);
  return true;
 }catch(e){quickMessage(e.message+' Edit or delete an overlapping saved decision first.');return false}
}
function selectTimelineRecord(id){
 chosen=selected.events.find(e=>e.id===id)||null;
 if(!chosen)return;
 if(sourceRows.has(id))sourceRows.delete(id);else sourceRows.add(id);
 targetRows.delete(id);
 quickMessage('');
 detail();
}
function drawTimeline(){
 syncQuick();
 const el=$('detail'),p=selected,all=filtered(p),events=all.filter(e=>preview(e).day);
 el.replaceChildren();
 if(!events.length){el.textContent='No dated records in this view. Use the record table for undated records.';return}
 const ns='http://www.w3.org/2000/svg';
 const node=(tag,attrs={},txt=null)=>{const n=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,String(v));if(txt!==null)n.textContent=txt;return n};
 const lanes=[...new Set(all.map(e=>e.interval).concat(events.map(e=>preview(e).interval)))];
 const width=Math.max(960,el.clientWidth||0),left=Math.min(335,Math.max(170,...lanes.map(s=>s.length*7+18))),right=width-40,top=36,step=56,height=top+lanes.length*step+65;
 const times=events.flatMap(e=>[Date.parse(preview(e).day),Date.parse(e.date)]).filter(Number.isFinite);
 if(p.baseline)times.push(Date.parse(p.baseline));
 const low=Math.min(...times),high=Math.max(...times),day=86400000,pad=Math.max(day*7,(high-low)*.05);
 const lo=low-pad,hi=high+pad,x=t=>left+(t-lo)/(hi-lo)*(right-left);
 const y=i=>top+i*step+step/2;
 const svg=node('svg',{viewBox:'0 0 '+width+' '+height,width:'100%',height,role:'img','aria-label':'Editable patient timeline',style:'min-width:960px;display:block;touch-action:none;user-select:none'});
 el.append(svg);
 svg.append(node('rect',{x:left,y:top,width:right-left,height:lanes.length*step,fill:'#f8fafc',stroke:'#dfe6ef'}));
 for(let i=0;i<lanes.length;i++){
  svg.append(node('line',{x1:left,y1:y(i),x2:right,y2:y(i),stroke:'#dfe6ef'}));
  const label=node('text',{x:left-10,y:y(i)+4,'text-anchor':'end','font-size':12,fill:'#334155'},lanes[i].length>43?lanes[i].slice(0,40)+'...':lanes[i]);
  label.append(node('title',{},lanes[i]));svg.append(label);
 }
 const axisY=top+lanes.length*step+12;
 for(let i=0;i<=5;i++){
  const t=lo+(hi-lo)*i/5,xx=x(t),stamp=new Date(t);
  svg.append(node('line',{x1:xx,y1:top,x2:xx,y2:axisY,stroke:'#dce4ee','stroke-dasharray':'3 4'}));
  const label=$('axis').value==='calendar'?stamp.toISOString().slice(0,10):String(Math.round((t-Date.parse(firstDate(p)||preview(events[0]).day))/day));
  svg.append(node('text',{x:xx,y:axisY+17,'font-size':11,fill:'#526174','text-anchor':'middle'},label));
 }
 svg.append(node('text',{x:(left+right)/2,y:axisY+39,'font-size':12,fill:'#526174','text-anchor':'middle'},$('axis').value==='calendar'?'Collection date (proposed position)':'Days from first original record'));
 if(p.baseline){const bx=x(Date.parse(p.baseline));svg.append(node('line',{x1:bx,x2:bx,y1:top,y2:axisY,stroke:'#475569','stroke-dasharray':'6 4','stroke-width':1.5}));svg.append(node('text',{x:bx,y:top-10,fill:'#475569','font-size':11,'text-anchor':'middle'},'Canonical baseline'))}
 const offsetsByPosition=offsets(events,e=>preview(e).interval+'|'+preview(e).day);
 const positions=new Map();
 for(const e of events){const v=preview(e);positions.set(e.id,{x:x(Date.parse(v.day)),y:y(lanes.indexOf(v.interval))+offsetsByPosition.get(e)*step*.95,v,e})}
 // Original positions are drawn faintly when a saved decision changes the displayed position.
 for(const pos of positions.values()){
  const {e,v}=pos;
  if(e.date&&(v.day!==e.date||v.interval!==e.interval)){
   const ox=x(Date.parse(e.date)),oy=y(lanes.indexOf(e.interval));
   svg.append(node('line',{x1:ox,y1:oy,x2:pos.x,y2:pos.y,stroke:'#94a3b8','stroke-dasharray':'4 3','pointer-events':'none'}));
   svg.append(node('circle',{cx:ox,cy:oy,r:4,fill:'none',stroke:'#94a3b8','pointer-events':'none'}));
  }
 }
 const markerLayer=node('g');svg.append(markerLayer);
 let drag=null,ghost=null;
 function pointXY(ev){const q=svg.createSVGPoint();q.x=ev.clientX;q.y=ev.clientY;return q.matrixTransform(svg.getScreenCTM().inverse())}
 function cleanup(){if(ghost){ghost.remove();ghost=null}drag=null}
 for(const pos of positions.values()){
  const {e,v}=pos,xx=pos.x,yy=pos.y,marked=sourceRows.has(e.id),g=node('g',{transform:'translate('+xx+' '+yy+')',tabindex:0,role:'button','aria-label':recordLabel(e),style:'cursor:grab'});
  g.append(node('circle',{r:14,fill:'transparent',stroke:marked?'#2563eb':v.group?'#15803d':'transparent','stroke-width':2.5}));
  const color=v.excluded||e.active_group?.action==='exclude_from_clinical'?'#94a3b8':v.group?'#15803d':ccolor(e);
  let mark;
  if(v.excluded||e.active_group?.action==='exclude_from_clinical'){mark=node('path',{d:'M-6 -6L6 6M6 -6L-6 6',stroke:color,'stroke-width':3,fill:'none'})}
  else if(e.kind==='Optional')mark=node('path',{d:'M0 -7L7 0L0 7L-7 0Z',fill:color,stroke:'#334155'});
  else if(e.kind==='15D')mark=node('path',{d:'M0 -8L8 6L-8 6Z',fill:color,stroke:'#334155'});
  else if(e.kind==='CCGO')mark=node('rect',{x:-6,y:-6,width:12,height:12,fill:color,stroke:'#334155'});
  else mark=node('circle',{r:7,fill:color,stroke:'#334155'});
  g.append(mark);if(e.scores){const evidence=[e.scores[0]!==null||e.scores[1]!==null,e.scores.slice(2).some(v=>v!==null)];evidence.forEach((yes,i)=>{if(yes)g.append(node('rect',{x:-8+i*9,y:10,width:7,height:5,rx:1,fill:i?'#b45309':'#2563eb','pointer-events':'none'}))})}g.append(node('text',{x:15,y:4,'font-size':10,fill:v.excluded?'#64748b':'#334155','pointer-events':'none'},e.id));
  g.append(node('title',{},recordLabel(e)+' | Original date: '+(e.date||'Undated')+' | Proposed date: '+v.day+(v.group?' | Group anchor: '+v.group:'')+(v.excluded?' | Excluded from clinical analysis':'')+' | Forms: '+Object.entries(e.groups).map(([k,n])=>k+' ('+n+')').join(', ')));
  markerLayer.append(g);
  g.addEventListener('keydown',ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();selectTimelineRecord(e.id)}});
  g.addEventListener('pointerdown',ev=>{
   if(ev.button!==0)return;ev.preventDefault();ev.stopPropagation();
   const q=pointXY(ev);drag={id:e.id,start:q,moved:false,pointer:ev.pointerId};
   svg.setPointerCapture(ev.pointerId);
  });
 }
 svg.addEventListener('pointermove',ev=>{
  if(!drag||drag.pointer!==ev.pointerId)return;
  const q=pointXY(ev);
  if(Math.hypot(q.x-drag.start.x,q.y-drag.start.y)>5)drag.moved=true;
  if(!drag.moved)return;
  if(!ghost){ghost=node('g',{'pointer-events':'none'});ghost.append(node('line',{stroke:'#2563eb','stroke-width':2,'stroke-dasharray':'4 3'}),node('circle',{r:10,fill:'#dbeafe',stroke:'#2563eb','stroke-width':2}));svg.append(ghost)}
  const a=positions.get(drag.id),line=ghost.firstChild,circle=ghost.lastChild;
  line.setAttribute('x1',a.x);line.setAttribute('y1',a.y);line.setAttribute('x2',q.x);line.setAttribute('y2',q.y);
  circle.setAttribute('cx',q.x);circle.setAttribute('cy',q.y);
 });
 svg.addEventListener('pointerup',ev=>{
  if(!drag||drag.pointer!==ev.pointerId)return;
  const q=pointXY(ev),id=drag.id,moved=drag.moved;cleanup();
  if(!moved){selectTimelineRecord(id);return}
  if(q.x<left||q.x>right||q.y<top-10||q.y>axisY){quickMessage('Drop inside the timeline. No decision was saved.');return}
  if($('dragMode').value==='date'){
   const proposed=new Date(Math.round((lo+(q.x-left)/(right-left)*(hi-lo))/day)*day).toISOString().slice(0,10);
   resetEditor();sourceRows.add(id);chosen=p.events.find(e=>e.id===id);$('quickDate').value=proposed;detail();
   quickMessage('Proposed date: '+proposed+'. Click Save date correction to confirm.',true);return;
  }
  const nearest=[...positions.values()].filter(a=>a.e.id!==id).map(a=>({a,d:Math.hypot(a.x-q.x,a.y-q.y)})).sort((a,b)=>a.d-b.d)[0];
  if(!nearest||nearest.d>24){quickMessage('Drop onto another record to group, or switch to Change date mode.');return}
  const target=nearest.a.e.id;
  if(membershipDecision(id)||membershipDecision(target)){quickMessage('A record already has a saved membership decision. Edit or delete that decision first.');return}
  // Drop is a proposal, not an automatic modification. The user explicitly confirms the group.
  resetEditor();sourceRows.add(id);sourceRows.add(target);chosen=p.events.find(e=>e.id===target);detail();$('quickAnchor').value=target;
  quickMessage('Group proposed. Click Group as one visit to confirm; the drop target is the anchor.',true);
 });
 svg.addEventListener('pointercancel',cleanup);
}
$('patientPrevious').onclick=()=>navPatient(-1);
$('patientNext').onclick=()=>navPatient(1);
$('quickClear').onclick=()=>{resetEditor();$('quickDate').value='';$('quickReason').value='';detail();quickMessage('Selection cleared.',true)};
$('quickGroup').onclick=()=>quickSave('merge',[...sourceRows],$('quickAnchor').value||null);
$('quickDiscard').onclick=()=>quickSave('exclude_from_clinical',[...sourceRows]);
$('quickSeparate').onclick=()=>quickSave('keep_separate',[...sourceRows],$('quickAnchor').value||null);
$('quickDateSave').onclick=()=>quickSave('correct_date',[...sourceRows],null,$('quickDate').value);
