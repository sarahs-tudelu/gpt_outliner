import {ensureSession} from './access.js';
import {chooseVision} from './vision-upload.js';
import {DrawingViewer, systemColor} from './drawing-viewer.mjs';
import {PageImage} from './page-image.mjs';

const APP_BASE=new URL('.',import.meta.url).pathname.replace(/\/$/,'');
const embedded=new URLSearchParams(location.search).get('embed')==='1';
if(embedded)document.body.classList.add('embedded');
const $ = id => document.getElementById(id);
const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const state = {pid:null, data:null, page:1, system:null, filter:'all', tab:'evidence', zoom:1, config:null, imageKey:null, measurement:null};
let pollBusy=false, toastTimer;

async function api(path, options={}) {
  const response=await fetch(APP_BASE+'/api'+path,options);
  const data=await response.json();
  if(!response.ok) throw new Error(typeof data.detail==='string'?data.detail:(data.error||'Request failed'));
  return data;
}
function toast(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,7000)}
function active(){return ['running','indexing'].includes(state.data?.project.status)}
function feet(mm){if(mm==null)return 'Unresolved';const sixteenths=Math.round(mm/25.4*16);const ft=Math.floor(sixteenths/192);const inches=Math.floor((sixteenths%192)/16);let n=sixteenths%16,d=16;while(n&&n%2===0){n/=2;d/=2}return `${ft}′ ${inches}${n?' '+n+'/'+d:''}″`}
function measurementName(m){return m.axis_role==='side_profile'?'Side profile span':m.kind}
function systemOccurrences(s){return s.occurrences||[...(s.observation_ids||[]),...(s.supporting_observation_ids||[])].map(id=>{const o=observation(id);return o?{observation_id:id,page:o.page,sheet_code:sourceName(o.page),title:o.view?.title||o.label,kind:o.view?.kind||'other',orientation:o.view?.orientation||'',bounds:o.bounds,supporting:!(s.observation_ids||[]).includes(id)}:null}).filter(Boolean)}
function modelNames(){const names=state.config?.names||{};return [names.takeoff,names.review].filter(Boolean).join(' + ')}
function currentSystem(){return state.data?.systems.find(s=>s.id===state.system)}
function observation(id){for(const e of state.data?.evidence||[]){const o=e.observations.find(o=>`p${e.page}:${o.local_id}`===id);if(o)return {...o,page:e.page,view:e.views.find(v=>v.local_id===o.view_id)}}return null}
function sourceName(number){const p=state.data?.pages.find(p=>p.number===number);return p?.sheet_code||`Page ${number}`}

async function loadProjects(selected){
 const projects=await api('/projects');
 $('project-picker').innerHTML='<option value="">Select a drawing set</option>'+projects.map(p=>`<option value="${escape(p.id)}">${escape(p.name)}</option>`).join('');
 if(selected||state.pid){$('project-picker').value=selected||state.pid;return}
 const saved=new URLSearchParams(location.search).get('project')||localStorage.getItem('canopy-project');
 if(projects.length)await selectProject(projects.some(p=>p.id===saved)?saved:projects[0].id);
}
async function selectProject(pid){
 if(!pid)return;
 state.pid=pid;state.page=1;state.system=null;state.measurement=null;state.imageKey=null;state.zoom=1;
 localStorage.setItem('canopy-project',pid);$('project-picker').value=pid;
 await refresh();
}
async function refresh(){
 if(!state.pid||pollBusy)return;pollBusy=true;const pid=state.pid;
 try{const data=await api(`/projects/${pid}`);if(pid!==state.pid)return;state.data=data;if(state.system&&(data.systems.length||data.project.status!=='running')&&!data.systems.some(s=>s.id===state.system)){state.system=data.project.system_aliases?.[state.system]||null;state.measurement=null}if(!state.system&&data.systems.length)state.system=data.systems[0].id;render()}
 catch(error){toast(error.message)}finally{pollBusy=false}
}
function render(){
 const {project,pages,evidence,systems,usage}=state.data;
 $('stat-pages').textContent=pages.length;$('stat-arch').textContent=`${pages.filter(p=>p.architectural===true).length} architectural · ${pages.filter(p=>p.architectural==null).length} unclassified`;
 $('stat-evidence').textContent=evidence.reduce((a,e)=>a+e.observations.length,0)||systems.reduce((n,s)=>n+(s.occurrences||[]).length,0);
 $('stat-systems').textContent=systems.length;
 $('stat-measured').textContent=`${systems.filter(s=>s.review_status==='ready').length} fully measured systems`;
 $('stat-review').textContent=systems.filter(s=>s.review_status==='needs_review').length;
 $('sheet-count').textContent=pages.length;$('system-count').textContent=systems.length;
 $('stage').textContent=project.stage;
 $('status-dot').classList.toggle('running',active());
 $('run').disabled=project.status==='indexing';$('run').textContent=active()?'Stop analysis':(['ready','interrupted'].includes(project.status)?'Analyze drawings →':'Run again →');
 $('export-toggle').disabled=false;
 $('export-menu').innerHTML=[['export.csv','Measurements · CSV'],['export.json','Complete ledger · JSON'],['annotated.pdf','Annotated drawings · PDF'],['source.pdf','Original source · PDF']].map(([url,label])=>`<a href="${APP_BASE}/api/projects/${state.pid}/${url}" download>${label}</a>`).join('');
 $('token-summary').textContent=usage.total_tokens?`${usage.total_tokens.toLocaleString()} tokens · ${usage.cached_tokens.toLocaleString()} cached input · ${usage.cache_hits} reused results`:'Cached results keep repeat runs lean.';
 const exceptions=allExceptions();$('exception-count').textContent=exceptions.length;
 renderSheets();renderSystems();renderDrawing();renderInspector();renderLedger();
}
function renderSheets(){
 const pages=state.data.pages.filter(p=>state.filter==='all'||(state.filter==='architectural'?p.architectural!==false:(p.observation_count||p.canopy_hits.length||p.vision_hits?.length)));
 $('sheet-list').innerHTML=pages.length?pages.map(p=>`<div><button class="sheet-item ${p.number===state.page?'selected':''}" data-page="${p.number}" title="${escape(p.selection_reason||p.text_source)}"><span class="sheet-icon ${p.observation_count?'has-evidence':''}">${String(p.number).padStart(2,'0')}</span><span class="sheet-meta"><strong>${escape(p.sheet_code||'Unclassified')}</strong><small>${escape(p.title||p.view_kinds.join(' / ')||((p.architectural===false)?'Non-architectural':'Awaiting visual review'))}</small></span><span class="sheet-state ${p.analysis_status==='failed'?'failed':''}">${p.analysis_status==='analyzing'?'◌':p.analysis_status==='complete'?'✓':p.analysis_status==='failed'?'!':p.duplicate_of?'≡':''}</span></button></div>`).join(''):'<div class="rail-empty">No sheets in this filter.</div>';
}
function renderSystems(){
 $('system-list').innerHTML=state.data.systems.length?state.data.systems.map(s=>`<button class="system-card ${s.id===state.system?'selected':''}" data-system="${escape(s.id)}" style="--system-color:${systemColor(s.id)}"><span class="system-number">${escape(s.id)}</span><span class="system-name">${escape(s.name)}<small>${escape(s.canopy_type.replaceAll('_',' '))} &middot; ${systemOccurrences(s).length} views / ${new Set(systemOccurrences(s).map(o=>o.page)).size} sheets</small></span><span class="review-dot ${s.review_status==='ready'?'ready':''}" title="${escape(s.review_status)}"></span></button>`).join(''):'<div class="rail-empty">Connected systems<br>will appear after analysis.</div>';
}
function overlayBadge(label,x,y,offsetX,offsetY,extra=''){
 const width=Math.max(48,label.length*6.3+18);
 return `<g class="overlay-badge ${extra}" data-screen-size data-x="${x}" data-y="${y}" data-offset-x="${offsetX}" data-offset-y="${offsetY}" data-width="${width}"><rect width="${width}" height="23" rx="5"/><text x="9" y="15.5">${escape(label)}</text></g>`;
}
function layoutOverlay(){
 if(!drawingViewer.page)return;
 const {scale}=drawingViewer.transform, placed=[];
 for(const badge of $('overlay').querySelectorAll('[data-screen-size]')){
  const x=Number(badge.dataset.x),y=Number(badge.dataset.y),width=Number(badge.dataset.width);
  let dx=Number(badge.dataset.offsetX),dy=Number(badge.dataset.offsetY);
  // Labels retain their screen size, and nearby labels get separate rows.
  for(let attempt=0;attempt<12;attempt++){
   const rect={x:x*scale+dx,y:y*scale+dy,width,height:23};
   if(!placed.some(p=>rect.x<p.x+p.width+4&&rect.x+width+4>p.x&&rect.y<p.y+p.height+4&&rect.y+27>p.y)){placed.push(rect);break;}
   dy-=27;
  }
  badge.setAttribute('transform',`translate(${x+dx/scale} ${y+dy/scale}) scale(${1/scale})`);
 }
 for(const endpoint of $('overlay').querySelectorAll('.measurement-endpoint'))endpoint.setAttribute('r',3/scale);
}
function renderDrawing(){
 const page=state.data.pages.find(p=>p.number===state.page);if(!page)return;
 $('empty-state').hidden=true;$('drawing').hidden=false;
 $('current-sheet').textContent=page.sheet_code||`PAGE ${page.number}`;
 $('current-view').textContent=`PDF ${page.number} / ${state.data.pages.length}`;
 $('coordinate-note').textContent=`${Math.round(page.width_pt/72)} × ${Math.round(page.height_pt/72)} in sheet · local view scales`;
 const key=`${state.pid}:${state.page}`;
 pageImage.show(key,`${APP_BASE}/api/projects/${state.pid}/pages/${state.page}/image`);
 $('overlay').setAttribute('viewBox',`0 0 ${page.width_pt} ${page.height_pt}`);
 const overlays=[];
 const systems=state.data.systems.slice().sort((a,b)=>Number(a.id===state.system)-Number(b.id===state.system));
 for(const s of systems){
  const shapes=[],labels=[],color=systemColor(s.id),selected=s.id===state.system;
  for(const outline of s.outlines||[]){if(outline.page!==state.page)continue;
   const points=outline.points.map(p=>({x:p.x*page.width_pt,y:p.y*page.height_pt}));
   const pts=points.map(p=>`${p.x},${p.y}`).join(' ');
   shapes.push(`<polygon class="outline-halo" points="${pts}"/><polygon class="canopy-outline" points="${pts}"><title>${escape(s.id+' · '+s.name)}</title></polygon>`);
   labels.push(overlayBadge(s.id,Math.min(...points.map(p=>p.x)),Math.min(...points.map(p=>p.y)),0,-31,'system-badge'));
  }
  for(const [index,m] of (s.measurements||[]).entries()){if(m.page!==state.page||!m.start||!m.end)continue;
   const a={x:m.start.x*page.width_pt,y:m.start.y*page.height_pt},b={x:m.end.x*page.width_pt,y:m.end.y*page.height_pt};
   const label=`${s.id} · ${measurementName(m)}${m.segment&&m.segment!=='main'?' / '+m.segment:''} ${feet(m.value_mm)}`;
   const vertical=Math.abs(b.y-a.y)>Math.abs(b.x-a.x);
   const attrs=`x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"`;
   shapes.push(`<g class="measurement-overlay ${m.status==='unresolved'?'unresolved':''}" data-measurement="${index}"><title>${escape(label)}</title><line class="measurement-hit" ${attrs}/><line class="measurement-halo" ${attrs}/><line class="measurement-line ${selected&&state.measurement===index?'measurement-active':''}" ${attrs}/>${[a,b].map(p=>`<circle class="measurement-endpoint" cx="${p.x}" cy="${p.y}" r="2"/>`).join('')}</g>`);
   labels.push(`<g data-measurement="${index}">${overlayBadge(label,(a.x+b.x)/2,(a.y+b.y)/2,vertical?12:-(label.length*6.3+18)/2,vertical?-11:-30,'measurement-badge')}</g>`);
  }
  if(shapes.length)overlays.push(`<g class="system-overlay ${selected?'selected':''}" data-system="${escape(s.id)}" style="--system-color:${color}" role="button" tabindex="0" aria-label="${escape(s.id+' '+s.name)}">${shapes.join('')}${labels.join('')}</g>`);
 }
 $('overlay').innerHTML=overlays.join('');$('overlay').hidden=!$('overlay-toggle').checked;
 drawingViewer.setPage(key,page.width_pt,page.height_pt);
 layoutOverlay();
 $('focus-system').disabled=!currentSystem()?.outlines?.some(o=>o.page===state.page);
}
function renderInspector(){
 const s=currentSystem();if(!s){$('inspector').innerHTML=`<div class="inspector-placeholder"><h3>${active()?'Connecting project views':'Select a canopy'}</h3><p>Each physical canopy keeps one project ID across all of its source sheets and elevation directions.</p></div>`;return;}
 const obs=(s.observation_ids||[]).map(observation).filter(Boolean);
 const occurrences=systemOccurrences(s);const links=[...new Set(obs.map(o=>o.page))];
 $('inspector').innerHTML=`<span class="inspector-eyebrow">PROJECT ID ${escape(s.id)} &middot; ${escape(s.orientation||'Unknown orientation')}</span><h3>${escape(s.name)}</h3><p>${escape(s.location)}</p><span class="status-pill ${s.review_status==='ready'?'ready':''}">${s.review_status==='ready'?'Fully measured':s.review_status==='analyzing'?'Measuring':'Needs review'}</span><div class="dimensions">${(s.product==='pergola'?['width','fascia','projection','height','spacing']:['width','fascia','projection']).map(kind=>{const m=s.dimensions?.[kind];return `<button class="dimension" data-dimension="${kind}"><span>${s.product==='pergola'&&kind==='fascia'?'Beam depth':kind[0].toUpperCase()+kind.slice(1)}</span><div><strong>${feet(m?.value_mm)}</strong><small>${m?`${escape(m.method)} · ${escape(m.sheet_code||'Page '+m.page)} · ${m.value_mm.toLocaleString()} mm`:kind==='spacing'?'Not given (optional)':'Source evidence required'}</small></div></button>`}).join('')}${s.product==='pergola'?`<div class="dimension"><span>Posts</span><div><strong>${s.post_count??'—'}</strong><small>${escape(s.posts?.basis||'Not counted')}</small></div></div>`:''}</div><div class="inspector-label">SAME CANOPY &middot; ALL SOURCE VIEWS</div><div class="occurrence-list">${occurrences.map(o=>`<button class="occurrence-link ${o.page===state.page?'current':''}" data-occurrence="${escape(o.observation_id)}" style="--system-color:${systemColor(s.id)}"><span class="occurrence-id">${escape(s.id)}</span><span><strong>${escape(o.sheet_code||sourceName(o.page))} &middot; ${escape(o.title)}</strong><small>PDF ${o.page} &middot; ${escape(o.kind)}${o.supporting?' &middot; supporting detail':''}</small></span><span>&#8599;</span></button>`).join('')}</div>${s.aliases?.length?`<p class="alias-note">Merged earlier records: ${s.aliases.map(escape).join(', ')} &rarr; ${escape(s.id)}</p>`:''}<p>${escape(s.match_basis)}</p>${s.measurements?.length?`<div class="inspector-label">ALL MEASUREMENT SEGMENTS</div><div class="source-links">${s.measurements.map((m,i)=>`<button class="source-link" data-measurement="${i}">${escape(measurementName(m))}${m.segment!=='main'?' · '+escape(m.segment):''} ↗</button>`).join('')}</div>`:''}${s.issues?.map(issue=>`<div class="issue">${escape(issue)}</div>`).join('')||''}<div id="measurement-detail"></div>`;
 if(state.measurement!=null)showMeasurement(state.measurement,false);
}
function showMeasurement(index,navigate=true){
 const m=currentSystem()?.measurements?.[index];if(!m)return;
 state.measurement=index;
 if(navigate&&m.page){state.page=m.page;renderSheets();renderDrawing();focusCanopy(m)}
 $('measurement-detail').innerHTML=`<div class="measurement-source"><strong>${escape(measurementName(m))} · ${escape(m.segment)} · ${feet(m.value_mm)}</strong><p>${escape(m.basis)}</p>${m.reviewed_by?`<p>Found by the backup review (${escape(m.reviewed_by)}) and checked against the PDF.</p>`:''}<p>${escape(m.view_title||'Unknown view')} · PDF page ${m.page||'?'}</p><p>Scale: ${escape(m.scale?.label||'Printed dimension / not calibrated')}</p>${m.scale?.verification?`<p>${escape(m.scale.verification)}</p>`:''}${m.start&&m.end?`<div class="mono">(${m.start.x.toFixed(4)}, ${m.start.y.toFixed(4)}) → (${m.end.x.toFixed(4)}, ${m.end.y.toFixed(4)})</div>`:m.citation?`<div class="mono">Cited text on PDF page ${m.citation.page}: ${escape(m.citation.text)}</div>`:''}${(m.issues||[]).map(i=>`<div class="issue">${escape(i)}</div>`).join('')}</div>`;
}
function allExceptions(){return [...(state.data?.project.warnings||[]),...(state.data?.systems||[]).flatMap(s=>(s.issues||[]).map(i=>`${s.id}: ${i}`)),...(state.data?.project.takeoff_warnings||[]),...(state.data?.project.takeoff_exclusions||[]).map(e=>`Not counted: ${e.description} (${e.reason})`),...(state.data?.project.exclusions||[]).map(e=>`Excluded ${e.observation_id}: ${e.reason}`)]}
function renderLedger(){
 if(state.tab==='view-map'){const rows=state.data.project.view_relationships||[];$('ledger-content').innerHTML=rows.length?`<table class="ledger-table"><thead><tr><th>ELEVATION</th><th>PLAN</th><th>FACADE / DIRECTION</th><th>MATCHING EVIDENCE</th></tr></thead><tbody>${rows.map(r=>`<tr><td><button class="source-link" data-page="${r.elevation_page}">${escape(sourceName(r.elevation_page))} &middot; ${escape(r.elevation_view_id)} &#8599;</button></td><td><button class="source-link" data-page="${r.plan_page}">${escape(sourceName(r.plan_page))} &middot; ${escape(r.plan_view_id)} &#8599;</button></td><td>${escape(r.facade_position)}<br>${escape(r.view_direction)}</td><td>${escape(r.basis)}</td></tr>`).join('')}</tbody></table>`:'<p class="ledger-empty">Project-wide elevation-to-plan mapping will appear after visual reconciliation.</p>';return;}
 if(state.tab==='activity'){
  $('ledger-content').innerHTML=state.data.events.slice().reverse().map(e=>`<div class="event-row"><time>${new Date(e.at).toLocaleTimeString()}</time><span>${escape(e.message)}</span></div>`).join('')||'<p class="ledger-empty">No activity yet.</p>';return;
 }
 if(state.tab==='exceptions'){
  $('ledger-content').innerHTML='<div class="exceptions-list">'+(allExceptions().map(e=>`<div class="issue">${escape(e)}</div>`).join('')||'<p class="ledger-empty">No recorded exceptions.</p>')+'</div>';return;
 }
 const rows=[];
 for(const e of state.data.evidence)for(const o of e.observations){const view=e.views.find(v=>v.local_id===o.view_id);const owners=state.data.systems.filter(s=>(s.observation_ids||[]).includes(`p${e.page}:${o.local_id}`)||(s.supporting_observation_ids||[]).includes(`p${e.page}:${o.local_id}`));rows.push(`<tr><td>${owners.map(s=>`<button class="source-link ledger-system" data-system="${escape(s.id)}" style="--system-color:${systemColor(s.id)}">${escape(s.id)}</button>`).join(' ')||'Unassigned'}</td><td><button class="source-link" data-page="${e.page}">${escape(sourceName(e.page))} ↗</button><br><small>PDF page ${e.page}</small></td><td>${escape(view?.kind||'other')}<br>${escape(view?.title||'')}</td><td>${escape(o.label)}<br><small>${escape(o.canopy_type.replaceAll('_',' '))}</small></td><td>${escape(o.anchors.join(' · '))}</td><td class="evidence-cell">${escape(o.evidence)}</td><td>${escape(o.confidence)}</td></tr>`)}
 if(!rows.length)for(const system of state.data.systems)for(const view of system.occurrences||[]){
  const citations=(system.measurements||[]).filter(m=>m.page===view.page).map(m=>`${m.kind}: ${m.printed_dimension||feet(m.value_mm)} ? ${m.basis||''}`);
  rows.push(`<tr><td><button class="source-link ledger-system" data-system="${escape(system.id)}" style="--system-color:${systemColor(system.id)}">${escape(system.id)}</button></td><td><button class="source-link" data-page="${view.page}">${escape(sourceName(view.page))} ?</button></td><td>${escape(view.kind)}<br>${escape(view.title||'')}</td><td>${escape(system.name)}</td><td>${escape(system.location)}</td><td class="evidence-cell">${escape(citations.join(' ? ')||system.match_basis||'Source view')}</td><td>${system.review_status==='ready'?'Source checked':'Needs review'}</td></tr>`);
 }
 $('ledger-content').innerHTML=rows.length?`<table class="ledger-table"><thead><tr><th>PROJECT SYSTEM</th><th>SOURCE</th><th>VIEW</th><th>OBSERVATION</th><th>LOCATION ANCHORS</th><th>EVIDENCE</th><th>CONFIDENCE</th></tr></thead><tbody>${rows.join('')}</tbody></table>`:`<p class="ledger-empty">${active()?'The drawing set is being read.':'No page observations for this run (the take-off records canopies, not page observations). Text evidence: '+state.data.pages.reduce((a,p)=>a+p.canopy_hits.length,0)+' hits.'} <button class="text-action" id="show-text">Read this sheet’s extracted text</button></p>`;
 const vision=state.data.project.vision;
 if(vision?.status==='complete'){
  const candidates=(vision.pages||[]).flatMap(p=>p.candidates.map(c=>`<tr><td><button class="source-link" data-page="${p.page}">${escape(sourceName(p.page))} ?</button></td><td>${escape(c.label)}</td><td>${Math.round(c.confidence*100)}%</td><td>${c.box.map(v=>v.toFixed(3)).join(', ')}</td></tr>`));
  $('ledger-content').innerHTML+=`<p class="ledger-empty">VECTRIM vision: ${vision.pages.length} sheets processed; ${candidates.length} candidate locations. Predictions are supporting evidence, not confirmed systems or measurements.</p>${candidates.length?`<table class="ledger-table"><thead><tr><th>SOURCE</th><th>VISION CLASS</th><th>MODEL SCORE</th><th>NORMALIZED SOURCE BOX</th></tr></thead><tbody>${candidates.join('')}</tbody></table>`:''}`;
 }
}
async function upload(file){
 if(!file)return;if(!file.name.toLowerCase().endsWith('.pdf'))return toast('Please choose a PDF drawing set.');
 const vision=await chooseVision(file,api);if(!vision){$('file-input').value='';return;}
 $('upload-overlay').hidden=false;
 try{const form=new FormData();form.append('file',file);for(const [key,value] of Object.entries(vision))form.append(key,String(value));const project=await api('/projects',{method:'POST',body:form});await loadProjects(project.id);await selectProject(project.id);toast(project.status==='indexing'?'Drawing saved. Takeoff starts automatically after indexing.':'Drawing saved. Takeoff started automatically.')}catch(error){toast(error.message)}finally{$('upload-overlay').hidden=true;$('file-input').value=''}
}
function focusCanopy(measurement=null){
 const outlines=currentSystem()?.outlines?.filter(o=>o.page===state.page&&(!measurement||o.observation_id===measurement.observation_id))||[];
 const points=outlines.flatMap(o=>o.points);
 // Conversation-mode printed and schedule values carry a cited text box instead of measured endpoints.
 if(measurement){if(measurement.start&&measurement.end)points.push(measurement.start,measurement.end);else if(measurement.citation?.box){const b=measurement.citation.box;points.push({x:b.x0,y:b.y0},{x:b.x1,y:b.y1})}}
 if(!points.length)return;
 drawingViewer.frame({x0:Math.min(...points.map(p=>p.x)),y0:Math.min(...points.map(p=>p.y)),x1:Math.max(...points.map(p=>p.x)),y1:Math.max(...points.map(p=>p.y))});
}
function selectSystem(id,navigate=true){
 state.system=id;state.measurement=null;
 const s=currentSystem();
 if(navigate&&s?.outlines?.length&&!s.outlines.some(o=>o.page===state.page))state.page=s.outlines[0].page;
 render();
}
$('upload-trigger').onclick=$('empty-upload').onclick=()=>$('file-input').click();
$('file-input').onchange=e=>upload(e.target.files[0]);
$('retry-page').onclick=()=>pageImage.retry();
$('project-picker').onchange=e=>selectProject(e.target.value);
$('export-toggle').onclick=()=>$('export-menu').hidden=!$('export-menu').hidden;
$('zoom-in').onclick=()=>drawingViewer.zoomBy(1.25);$('zoom-out').onclick=()=>drawingViewer.zoomBy(.8);$('zoom-fit').onclick=()=>drawingViewer.fit();
$('focus-system').onclick=()=>focusCanopy();
$('overlay-toggle').onchange=()=>$('overlay').hidden=!$('overlay-toggle').checked;
$('run').onclick=async()=>{if(!state.pid)return;$('run').disabled=true;try{if(active())await api(`/projects/${state.pid}/cancel`,{method:'POST'});else await api(`/projects/${state.pid}/analyze`,{method:'POST'});await refresh()}catch(error){toast(error.message);$('run').disabled=false}};
$('check-connection').onclick=async()=>{const b=$('check-connection');b.disabled=true;b.textContent='Checking…';try{const result=await api('/connection-check',{method:'POST'});$('connection').textContent=result.ok?`Connected · ${modelNames()}`:'Model access incomplete';toast(result.ok?'Connection verified. The configured models are available.':'Credential works, but one or more configured models are unavailable.')}catch(error){$('connection').textContent='Connection needs attention';toast(error.message)}finally{b.disabled=false;b.textContent='Test connection'}};
document.addEventListener('click',async e=>{
 const filter=e.target.closest('[data-filter]');if(filter){state.filter=filter.dataset.filter;document.querySelectorAll('[data-filter]').forEach(b=>b.classList.toggle('active',b===filter));if(state.data)renderSheets()}
 const tab=e.target.closest('[data-tab]');if(tab){state.tab=tab.dataset.tab;document.querySelectorAll('[data-tab]').forEach(b=>b.classList.toggle('active',b===tab));if(state.data)renderLedger()}
 const page=e.target.closest('[data-page]');if(page){state.page=Number(page.dataset.page);renderSheets();renderDrawing()}
 const system=e.target.closest('[data-system]');if(system&&!system.closest('#drawing'))selectSystem(system.dataset.system);
 const occurrence=e.target.closest('[data-occurrence]');if(occurrence){const oid=occurrence.dataset.occurrence,o=observation(oid)||systemOccurrences(currentSystem()||{}).find(v=>v.observation_id===oid);if(o){state.page=o.page;state.measurement=null;render();const outline=currentSystem()?.outlines?.find(v=>v.observation_id===oid);if(outline){const pts=outline.points;drawingViewer.frame({x0:Math.min(...pts.map(p=>p.x)),y0:Math.min(...pts.map(p=>p.y)),x1:Math.max(...pts.map(p=>p.x)),y1:Math.max(...pts.map(p=>p.y))})}else drawingViewer.frame(o.bounds)}}
 const dim=e.target.closest('[data-dimension]');if(dim){const s=currentSystem(),m=s?.dimensions?.[dim.dataset.dimension];if(m){const index=s.measurements.findIndex(v=>v.kind===m.kind&&v.observation_id===m.observation_id&&v.segment===m.segment);showMeasurement(index)}else toast('This dimension needs more evidence. See the system’s review notes.')}
 const measure=e.target.closest('[data-measurement]');if(measure&&!measure.closest('#drawing'))showMeasurement(Number(measure.dataset.measurement));
 if(e.target.id==='show-text'){try{const text=await api(`/projects/${state.pid}/pages/${state.page}/text`);$('ledger-content').innerHTML=`<pre class="raw-text">${escape(text.text||'No native text available. Vision analysis will inspect this page.')}</pre>`}catch(error){toast(error.message)}}
 if(!e.target.closest('.export-wrap'))$('export-menu').hidden=true;
});
const viewport=$('canvas-viewport');
const pageImage=new PageImage($('page-image'),status=>{
 $('page-image').style.visibility=status==='ready'?'visible':'hidden';
 $('page-load-status').hidden=status==='ready';
 $('page-load-message').textContent=status==='loading'?'Loading source page…':'The source page could not load. You can retry it.';
 $('retry-page').hidden=status!=='error';
});
const drawingViewer=new DrawingViewer(viewport,$('drawing'),{
 onChange:({zoom})=>{state.zoom=zoom;$('zoom-level').textContent=`${Math.round(zoom*100)}%`;$('zoom-out').disabled=zoom<=.25001;$('zoom-in').disabled=zoom>=15.999;layoutOverlay()},
 onPick:({system,measurement})=>{selectSystem(system,false);if(measurement!=null){showMeasurement(Number(measurement),false);renderDrawing()}},
});
$('overlay').addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){const system=event.target.closest('[data-system]');if(system){event.preventDefault();selectSystem(system.dataset.system,false)}}});
for(const type of ['dragenter','dragover'])viewport.addEventListener(type,e=>{e.preventDefault();viewport.classList.add('dragging')});
for(const type of ['dragleave','drop'])viewport.addEventListener(type,e=>{e.preventDefault();viewport.classList.remove('dragging')});
viewport.addEventListener('drop',e=>upload(e.dataTransfer.files[0]));
async function init(){try{await ensureSession(api);state.config=await api('/config');$('connection').textContent=`Key source · ${state.config.credential_source}`;const names=state.config.names||{};$('pipeline-description').innerHTML=`${escape(names.takeoff)} / take-off${names.review?` <span class="arrow">→</span> ${escape(names.review)} / backup review`:''}`;await loadProjects();if(embedded&&state.pid)window.parent.postMessage({type:'canopy-atlas:ready',projectId:state.pid},location.origin)}catch(error){toast(error.message)}}
setInterval(()=>{if(state.pid&&active())refresh()},2500);
init();

window.addEventListener('message',event=>{if(!embedded||event.source!==window.parent||event.origin!==location.origin||event.data?.type!=='canopy-atlas:focus'||event.data.projectId!==state.pid)return;const message=event.data;if(state.data?.systems.some(s=>s.id===message.systemId))state.system=message.systemId;if(state.data?.pages.some(p=>p.number===message.pageNumber))state.page=message.pageNumber;render();focusCanopy();});
